"""The PG-LSTM model-error model ``pg_lstm``.

It joins the schedule and well-feature reading of :mod:`apex.simulation.model_error` with
the network of :mod:`apex.algorithms.model_error.lstm`; the effective simulator
(:class:`~apex.simulation.model_error.ModelErrorSimulator`) adds its residuals to a run.

Ported from PET-fork
-----------------------
PET module : Examples/.../Brugge/ml_model_error.py (``ModelErrorProd``:
             ``set_obs_ranges``, ``initialize_lstm_models``, ``predict_residuals_lstm``)
             and simulator/eclipse.py (``add_me_residual``, ``assign_nn_params``), the
             checkout's working copy
PET commit : 1348861b08314b8b3f3e1ccf886c7c095273e202 (not public)
Reference  : Luo, X. (2026). Dealing with model errors in ensemble-based history
             matching through a LSTM-based network. SPE Europe Subsurface Conference,
             SPE-231898-MS, https://doi.org/10.2118/231898-MS.
Differences: ``shut_wells`` chooses between Luo (2026)'s zero residual for a shut well
             (``"zero"``, the default) and PET-fork's behaviour, which never zeroes it
             because its ``forward`` tests the truth of a non-empty list (``"ignore"``;
             recorded in docs/mec.md). ``causal_mask``, ``save_inputs`` and ``report_dates``
             are APEX's options, not PET-fork's: off by default,
             and runs without them are unchanged.
"""

import datetime as dt
import itertools
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from apex.algorithms.model_error.lstm import Cell, WellNetwork, well_residuals
from apex.core.case_state import CaseStateReaderFactory, CornerGeometryReader, WellsReader
from apex.core.errors import ConfigError, SimulationError
from apex.core.options import InputFile, Text, TextList
from apex.core.plugins import model_error_models
from apex.core.simulation import BlockStates, StepStates, WellVectorStates
from apex.domain.observations import DataKey, ObservationSet
from apex.domain.wells import STATIC, WellSchedule
from apex.simulation.model_error import (
    INPUT_PREFIX,
    RESIDUAL_PREFIX,
    CaseFiles,
    ReaderDatedStates,
    feature_names,
    well_features,
    well_schedules,
)

__all__ = ["PGLSTMModel"]

ShutWells = Literal["zero", "ignore"]
#: The networks' inputs.
Inputs = Literal["physics", "noise", "shuffled", "time", "own"]
#: The data types a producer's and an injector's network corrects by default.
PRODUCER_DATA = ("WOPR", "WBHP", "WWCT")
INJECTOR_DATA = ("WBHP",)


@model_error_models.register("pg_lstm")
class PGLSTMModel:
    """Physics-guided LSTM well residual models, one per well.

    Parameters
    ----------
    schedule_file
        The history schedule: one COMPDAT, WCONHIST and WCONINJH block per report step. Left
        out on a simulator whose wells come from its own input (``WellLayout``: GEOS, ADR
        0078 revision 3), which then needs ``report_dates``.
    report_steps
        1-based report steps of the network's report times (the observation times).
    producers, injectors
        Well names.
    producer_data, injector_data
        Their data types, e.g. ``["WOPR", "WBHP", "WWCT"]`` and ``["WBHP"]``.
    hidden_size
        LSTM hidden size.
    inputs
        The networks' inputs (the MEC revision's controls, comments C2
        and C4): ``"physics"`` (default) the Peaceman features at the perforated blocks;
        ``"noise"`` seeded Gaussian values of the physics inputs' size, identical for every
        member (so ``r`` depends on ``theta`` alone, with as many parameters), a static
        slot (``DX``... ``PORO``) one value per well and slot, a dynamic slot one per report
        time, each slot's mean and std from ``inputs_statistics_file``; ``"shuffled"`` the
        physics inputs with the report times in a fixed seeded permutation per well;
        ``"time"`` a ramp in every slot with that slot's physics mean and std over the report
        times (the physics inputs' size and scale, one effective input); ``"own"`` the well's
        own simulated outputs (its ``producer_data`` or ``injector_data`` from the summary;
        a deck's run only), standardized by the prior's and scaled to the well's median
        physics-slot std. ``"noise"``, ``"time"`` and ``"own"`` read
        ``inputs_statistics_file``; the physics inputs stay raw, as the method's.
    inputs_seed
        The seed of ``"noise"`` and ``"shuffled"`` (default 0).
    inputs_statistics_file
        The statistics of a run of the prior with ``save_inputs``, an ``.npz`` of
        ``<well>:mean`` and ``<well>:std`` (each the physics inputs' size) and, for
        ``"own"``, ``<well>:own_mean`` and ``<well>:own_std`` (each the well's outputs'), as
        ``apex.services.model_error_inputs.write_input_statistics`` writes them.
    cell
        The recurrent layer: ``"lstm"`` (default, the PG-LSTM) or ``"gru"`` (a GRU of the same
        hidden size and the same output layers; ``3H(I + H) + 6H + L(OH + O)`` parameters
        per well), a baseline of the MEC revision (comment C6).
    state_variable
        The state variable holding the parameters of every well's network, producers then
        injectors, each in torch's layout.
    shut_wells
        ``"zero"`` (Luo 2026): no residual while a well is shut (WBHP excepted);
        ``"ignore"``: residuals at every report time, as the original implementation
        computed them.
    initial_schedule_file
        Schedule text read before ``schedule_file``: the deck's own SCHEDULE keywords
        before its included history (e.g. a first COMPDAT), if any.
    phases
        The deck's phases, one or more of oil, water and gas: they set the dynamic features,
        each phase's density and saturation (:func:`~apex.simulation.model_error.feature_names`;
        without oil, its density and saturation are 0).
    report_dates
        The ISO date of each report step, in order. Needed by
        ``causal_mask`` and ``save_inputs``, which must place a datum at its report step
        before any run; every case's own report dates are checked against them.
    causal_mask
        Declare the network's structure to the run's localization (``MaskingModel``):
        a well's LSTM acts on its own outputs at every report time,
        report time ``t``'s output layer (each output's row and bias) on that output at
        ``t`` only. Needs ``adaptive_prior``; ``nn_params`` in its ``unlocalized`` list
        gives the mask alone.
    save_inputs
        Also answer the inputs, ``MEC:X<j>:<well>`` at each report date (feature ``j`` of
        the well's inputs), saved with the residuals: a run of the prior gives a per-step
        prior's sequential pass its inputs.

    Raises
    ------
    ValueError
        If the schedule does not describe every well at every report step.
    """

    def __init__(
        self,
        schedule_file: InputFile | None = None,
        report_steps: Sequence[int] = (),
        producers: TextList = (),
        injectors: TextList = (),
        producer_data: TextList = PRODUCER_DATA,
        injector_data: TextList = INJECTOR_DATA,
        hidden_size: int = 20,
        cell: Cell = "lstm",
        inputs: Inputs = "physics",
        inputs_seed: int = 0,
        inputs_statistics_file: InputFile | None = None,
        state_variable: Text = "nn_params",
        shut_wells: ShutWells = "zero",
        phases: TextList = ("oil", "water"),
        initial_schedule_file: InputFile | None = None,
        report_dates: TextList = (),
        causal_mask: bool = False,
        save_inputs: bool = False,
    ) -> None:
        if not producers and not injectors:
            raise ValueError("pg_lstm needs at least one producer or injector")
        if shut_wells not in ("zero", "ignore"):
            raise ValueError(f"shut_wells must be 'zero' or 'ignore', got {shut_wells!r}")
        steps = [int(s) for s in report_steps]
        if not steps or min(steps) < 1 or steps != sorted(set(steps)):
            raise ValueError(f"report_steps must be increasing positive steps, got {steps}")
        self.state_variable = str(state_variable)
        # The simulator's case-state reader, set by the services; None reads
        # the Eclipse-format files.
        self.case_state_reader: CaseStateReaderFactory | None = None
        self.report_steps = tuple(steps)
        self.shut_wells: ShutWells = shut_wells
        if inputs not in ("physics", "noise", "shuffled", "time", "own"):
            raise ValueError(
                f"inputs must be 'physics', 'noise', 'shuffled', 'time' or 'own', got {inputs!r}"
            )
        if (inputs in SCALED_INPUTS) != (inputs_statistics_file is not None):
            raise ValueError(
                "pg_lstm: inputs = 'noise', 'time' and 'own' need inputs_statistics_file, and "
                "only they take one"
            )
        self.inputs: Inputs = inputs
        self.inputs_seed = int(inputs_seed)
        self._statistics: dict[str, NDArray[np.float64]] = {}
        if inputs_statistics_file is not None:
            with np.load(Path(inputs_statistics_file), allow_pickle=False) as stored:
                self._statistics = {k: np.asarray(stored[k], dtype=np.float64) for k in stored}
        self.phases = tuple(str(p).lower() for p in phases)
        feature_names(self.phases)  # validates the phases
        self.well_specs = [(w, "producer", tuple(producer_data)) for w in producers] + [
            (w, "injector", tuple(injector_data)) for w in injectors
        ]
        self.hidden_size = int(hidden_size)
        if cell not in ("lstm", "gru"):
            raise ValueError(f"cell must be 'lstm' or 'gru', got {cell!r}")
        self.cell: Cell = cell
        self.scales: dict[str, float] | None = None
        self.report_dates = _report_dates(report_dates, len(steps))
        self.wells: list[WellSchedule] = []
        self.networks: list[WellNetwork] = []
        self._slices: list[slice] = []
        if schedule_file is not None:
            files = [Path(schedule_file)]
            if initial_schedule_file is not None:
                files.insert(0, Path(initial_schedule_file))
            self.use_well_layout(well_schedules(files, steps, self.well_specs))
        elif initial_schedule_file is not None:
            raise ValueError("pg_lstm: initial_schedule_file needs schedule_file")
        elif not self.report_dates:
            raise ValueError(
                "pg_lstm without schedule_file takes its wells from the simulator's input "
                "(GEOS) and needs report_dates, the ISO date of each report step"
            )
        self.causal_mask = bool(causal_mask)
        self.save_inputs = bool(save_inputs)
        for name, wanted in (("causal_mask", self.causal_mask), ("save_inputs", self.save_inputs)):
            if wanted and not self.report_dates:
                raise ValueError(
                    f"pg_lstm: {name} needs report_dates, the ISO date of each of the "
                    f"{len(steps)} report steps"
                )

    @property
    def needs_well_layout(self) -> bool:
        """Whether the wells' blocks are still to come from the simulator (no schedule)."""
        return not self.wells

    def use_well_layout(self, wells: Sequence[WellSchedule]) -> None:
        """Set the wells' blocks and status by report step, and size the networks.

        From the deck's schedule (``schedule_file``), or from the simulator's input
        (``WellLayout``), called by the services before the model's
        parameters are sized.

        Raises
        ------
        ValueError
            If the wells are not those the options name, in their order.
        """
        names = [name for name, _, _ in self.well_specs]
        if [w.name for w in wells] != names:
            raise ValueError(
                f"pg_lstm: the layout's wells {[w.name for w in wells]} are not {names}"
            )
        self.wells = list(wells)
        for w in wells:
            if self.inputs not in SCALED_INPUTS:
                continue
            wanted = {"mean": w.n_features(self.phases), "std": w.n_features(self.phases)}
            if self.inputs == "own":
                wanted |= {"own_mean": len(w.outputs), "own_std": len(w.outputs)}
            for part, size in wanted.items():
                stat = self._statistics.get(f"{w.name}:{part}")
                if stat is None or stat.shape != (size,):
                    raise ValueError(
                        f"pg_lstm: inputs_statistics_file needs {w.name}:{part} of {size} "
                        "values (written by apex.services.model_error_inputs)"
                    )
        self.networks = [
            WellNetwork(
                len(w.outputs) if self.inputs == "own" else w.n_features(self.phases),
                self.hidden_size,
                len(w.outputs),
                len(self.report_steps),
                self.cell,
            )
            for w in self.wells
        ]
        offsets = np.cumsum([0] + [n.n_params for n in self.networks])
        self._slices = [slice(int(a), int(b)) for a, b in itertools.pairwise(offsets)]

    @property
    def masks_parameters(self) -> bool:
        """Whether the run's localization takes :meth:`parameter_mask` (``causal_mask``)."""
        return self.causal_mask

    def parameter_mask(self, keys: Sequence[DataKey]) -> NDArray[np.bool_]:
        """Return which data each parameter can affect, ``(n_params, len(keys))``.

        The network's structure, exact: a well's parameters act on
        its own outputs only; its recurrent layer (LSTM or GRU, shared over the report
        times) on each of them at every report time; report time ``t``'s output layer, its
        row ``k`` of ``fc_t.weight`` and ``fc_t.bias[k]``, on output ``k`` at ``t`` only. A
        key the model does not correct (another well's, a field datum) is no parameter's.

        Raises
        ------
        ValueError
            If a corrected key's date is not one of ``report_dates``.
        """
        if not self.report_dates:
            raise ValueError("pg_lstm: the parameter mask needs report_dates")
        position = {date: t for t, date in enumerate(self.report_dates)}
        mask = np.zeros((self.n_params, len(keys)), dtype=bool)
        for well, network, part in zip(self.wells, self.networks, self._slices, strict=True):
            h, o = network.hidden_size, network.output_size
            recurrent = network.recurrent_params  # shared over the report times
            for i, key in enumerate(keys):
                output, _, name = key.datatype.partition(":")
                if key.index is not None or name != well.name or output not in well.outputs:
                    continue
                t = position.get(key.time[:10])
                if t is None:
                    raise ValueError(
                        f"pg_lstm: {key} is not at one of the report dates {self.report_dates}"
                    )
                k = well.outputs.index(output)
                mask[part.start : part.start + recurrent, i] = True
                head = part.start + recurrent + t * (o * h + o)
                mask[head + k * h : head + (k + 1) * h, i] = True  # row k of fc_t.weight
                mask[head + o * h + k, i] = True  # fc_t.bias[k]
        return mask

    @property
    def summary_vectors(self) -> list[tuple[str, str]]:
        """Return the ``(keyword, well)`` vectors the deck's summary must hold for the inputs.

        Every well's ``WBHP``, for its feature ``PRESS_DIFF`` (the well's bottom-hole
        pressure minus each perforated block's pressure), whether or not it is observed.
        """
        return [("WBHP", well.name) for well in self.wells]

    @property
    def n_params(self) -> int:
        """Parameters of every network: the recurrent layers' and ``sum L(OH + O)``."""
        return sum(n.n_params for n in self.networks)

    def fit(self, observations: ObservationSet) -> None:
        """Set each output's scale ``u = 0.9999 max_t d_obs`` (PET-fork's upper bound).

        Over every observation of that well and type, held-out (cross-validation or test)
        data included, as PET-fork's: the scale only bounds the residual's range.

        Raises
        ------
        ValueError
            If an output has no observation.
        """
        scales: dict[str, float] = {}
        for well in self.wells:
            for output in well.outputs:
                datatype = f"{output}:{well.name}"
                values = [
                    v
                    for k, v in zip(observations.keys, observations.values, strict=True)
                    if k.datatype == datatype
                ]
                if not values:
                    raise ValueError(f"pg_lstm: no observation of {datatype}")
                scales[datatype] = 0.9999 * float(max(values))
                if scales[datatype] <= 0:
                    # u (2 s - 1) with u <= 0 would give no residual, or one of the wrong
                    # sign (Luo 2026's |d_max| agrees with max d only for d >= 0).
                    raise ValueError(
                        f"pg_lstm: {datatype}'s observations are never positive, so its "
                        "residual scale 0.9999 max(d_obs) is not positive; leave it out"
                    )
        self.scales = scales

    def residual_keys(self, keys: Sequence[DataKey]) -> list[DataKey]:
        """Return the residual key ``MEC:<type>`` of each key a well's output covers.

        With ``save_inputs``, also each report date's inputs, ``MEC:X<j>:<well>``.
        """
        modelled = {f"{o}:{w.name}" for w in self.wells for o in w.outputs}
        found = [
            DataKey(k.time, RESIDUAL_PREFIX + k.datatype)
            for k in keys
            if k.index is None and k.datatype in modelled
        ]
        if self.save_inputs:
            found += [
                DataKey(date, f"{RESIDUAL_PREFIX}{INPUT_PREFIX}{j}:{well.name}")
                for well, network in zip(self.wells, self.networks, strict=True)
                for date in self.report_dates
                for j in range(network.input_size)
            ]
        return found

    def features(self, files: BlockStates) -> list[NDArray[np.float64]]:
        """Return each well's input sequence ``(n_steps, n_inputs)`` from a member's states.

        As ``inputs`` says (the class docstring): the physics features, or a control.

        Raises
        ------
        SimulationError
            If the states lack a feature, or ``"own"`` meets states without summary
            vectors.
        """
        steps = len(self.report_steps)
        if self.inputs == "time":
            # A ramp in every slot with that slot's physics mean and std (the PI's "scale to
            # physics": the physics inputs are raw, so a [0, 1] ramp would be orders of
            # magnitude smaller). The ramp is standardized by its own mean and std over the
            # L report times (ddof 0, as the statistics), so each slot's mean and std over
            # the times are exactly its physics ones (the review: sqrt(3), the continuous uniform's
            # factor, gives 5 % too much at L = 20).
            ramp = np.arange(steps, dtype=np.float64)
            ramp = (ramp - ramp.mean()) / (ramp.std() if steps > 1 else 1.0)
            return [
                self._statistics[f"{w.name}:mean"]
                + self._statistics[f"{w.name}:std"] * ramp[:, None]
                for w in self.wells
            ]
        if self.inputs == "noise":
            return [self._noise(w) for w in self.wells]
        if self.inputs == "own":
            if not isinstance(files, WellVectorStates):
                raise SimulationError(
                    f"pg_lstm: inputs = 'own' reads a deck run's summary; {files.label} has "
                    "no summary vectors"
                )
            # Standardized per well and output by the prior's simulated outputs, then scaled
            # to the well's median physics-slot std (the PI's "scale to physics": WWCT in
            # [0, 1] beside WOPR in the hundreds would otherwise be drowned out).
            own = []
            for w in self.wells:
                raw = np.array(
                    [
                        [files.well_vector(o, w.name, s) for o in w.outputs]
                        for s in self.report_steps
                    ]
                )
                spread = self._statistics[f"{w.name}:own_std"]
                centred = raw - self._statistics[f"{w.name}:own_mean"]
                # An output constant over the prior (a BHP-controlled producer's WBHP) has no
                # spread to scale by: its input is 0, as a dead physics slot's (the review).
                z = np.where(spread > 0, centred / np.where(spread > 0, spread, 1.0), 0.0)
                own.append(z * _median_scale(self._statistics[f"{w.name}:std"]))
            return own
        physics = well_features(files, self.wells, self.report_steps, self.phases)
        if self.inputs == "shuffled":
            return [
                x[np.random.default_rng([self.inputs_seed, _key(w.name)]).permutation(steps)]
                for w, x in zip(self.wells, physics, strict=True)
            ]
        return physics

    def _noise(self, well: WellSchedule) -> NDArray[np.float64]:
        """Return a well's noise inputs ``(n_steps, n_inputs)``, the same every call.

        A static slot (a feature of ``STATIC`` at a block) gets one draw, constant in time; a
        dynamic slot one draw per report time; each ``mean + std * z`` of its slot.
        """
        steps, width = len(self.report_steps), well.n_features(self.phases)
        # Slot j is feature j // blocks at block j % blocks (well_features' C-order reshape).
        static = np.arange(width) // len(well.blocks) < len(STATIC)
        assert len(feature_names(self.phases)) * len(well.blocks) == width
        rng = np.random.default_rng([self.inputs_seed, _key(well.name)])
        z = np.where(static, rng.standard_normal(width), rng.standard_normal((steps, width)))
        return self._statistics[f"{well.name}:mean"] + self._statistics[f"{well.name}:std"] * z

    def output_scale(self, well: WellSchedule) -> NDArray[np.float64]:
        """Return a well's residual scale ``u`` per output, ``(O,)`` (after :meth:`fit`)."""
        if self.scales is None:
            raise ValueError("pg_lstm: fit() must see the observations first")
        return np.array([self.scales[f"{o}:{well.name}"] for o in well.outputs])

    def open_mask(self, well: WellSchedule) -> NDArray[np.bool_]:
        """Return where a well's residual counts, ``(n_steps, O)``: the shut-well rule.

        With ``shut_wells = "zero"`` a rate is zeroed while the well is shut (WBHP is
        measured even then); with ``"ignore"`` every residual counts.
        """
        open_mask = np.ones((len(self.report_steps), len(well.outputs)), dtype=bool)
        if self.shut_wells == "zero":
            for k, output in enumerate(well.outputs):
                if output != "WBHP":  # BHP is measured even while the well is shut
                    open_mask[:, k] = well.open
        return open_mask

    def well_residuals(
        self, sequences: Sequence[NDArray[np.float64]], theta: NDArray[np.float64]
    ) -> dict[str, NDArray[np.float64]]:
        """Each output's residuals over the report times, ``{"WOPR:BR-P-5": (n_steps,)}``."""
        if self.scales is None:
            raise ValueError("pg_lstm: fit() must see the observations first")
        theta = np.asarray(theta, dtype=np.float64)
        if theta.shape != (self.n_params,):
            raise ValueError(
                f"pg_lstm: {self.state_variable} must have {self.n_params} values, "
                f"got {theta.shape}"
            )
        result = {}
        for well, network, part, x in zip(
            self.wells, self.networks, self._slices, sequences, strict=True
        ):
            scale = self.output_scale(well)
            open_mask = self.open_mask(well)
            r = well_residuals(network, x[:, :, None], theta[part, None], scale, open_mask)[:, :, 0]
            for k, output in enumerate(well.outputs):
                result[f"{output}:{well.name}"] = r[:, k]
        return result

    def residuals(
        self, case: Path, theta: NDArray[np.float64], keys: Sequence[DataKey]
    ) -> NDArray[np.float64]:
        """Return r at ``keys`` for one simulated member (0 for keys no network covers).

        A ``MEC:<type>`` key gives the residual of ``<type>`` itself.

        Raises
        ------
        SimulationError
            If the case's files lack a feature, or a covered key is not at a report time.
        """
        return self.state_residuals(self.case_states(case), theta, keys)

    def use_case_state_reader(self, reader: CaseStateReaderFactory) -> None:
        """Read each case through the simulator's case-state reader.

        Called by the services with the reader they chose for the simulator.
        """
        self.case_state_reader = reader

    def case_states(self, case: Path) -> BlockStates:
        """Return a simulated case's block states: its INIT, restart and summary files.

        Raises
        ------
        ConfigError
            If the simulator's reader is not of a corner-point grid with a deck's unit
            system and phases, which the model's features need.
        """
        if self.case_state_reader is None:
            return CaseFiles(case)
        reader = self.case_state_reader(case)
        if isinstance(reader, CornerGeometryReader):
            return CaseFiles(case, reader)
        if isinstance(reader, WellsReader) and self.report_dates:
            # Another simulator's states, found by the report dates
            # and converted to the metric deck units the networks are fitted in.
            step_dates = dict(zip(self.report_steps, self.report_dates, strict=True))
            return StepStates(ReaderDatedStates(reader, metric=True), step_dates, case.name)
        raise ConfigError(
            f"pg_lstm reads a deck run's INIT, restarts and summary, or a reader with wells "
            f"and report_dates; the {type(reader).__name__} reader of {case.name} is neither"
        )

    def state_residuals(
        self, states: BlockStates, theta: NDArray[np.float64], keys: Sequence[DataKey]
    ) -> NDArray[np.float64]:
        """Return :meth:`residuals` from a member's block states.

        The same features, from a simulated case's files or a surrogate's predicted states.

        Raises
        ------
        SimulationError
            If the states lack a feature, or a covered key is not at a report time.
        """
        sequences = self.features(states)
        series = self.well_residuals(sequences, theta)
        dates = [dt.date.fromisoformat(d) for d in states.report_dates(self.report_steps)]
        if self.report_dates and [d.isoformat() for d in dates] != list(self.report_dates):
            # The mask and the saved inputs place data by these dates: a case reporting
            # others would put each datum at another report time's parameters.
            raise SimulationError(
                f"pg_lstm: {states.label} reports {[d.isoformat() for d in dates]} at the "
                f"report steps {list(self.report_steps)}, not report_dates "
                f"{list(self.report_dates)}"
            )
        if len(set(dates)) != len(dates):
            # Keys are dates: two report steps on one day could not be told apart.
            raise SimulationError(
                f"pg_lstm: report steps {list(self.report_steps)} fall on {len(set(dates))} "
                "distinct days; data keys need one report step per day"
            )
        times = {date: t for t, date in enumerate(dates)}
        inputs = {w.name: x for w, x in zip(self.wells, sequences, strict=True)}
        values = np.zeros(len(keys))
        for i, key in enumerate(keys):
            datatype = key.datatype.removeprefix(RESIDUAL_PREFIX)
            feature = _input_feature(key) if self.save_inputs else None
            if feature is not None:
                j, name = feature
                if name in inputs:
                    try:
                        t = times[dt.date.fromisoformat(key.time)]
                    except (ValueError, KeyError):
                        raise SimulationError(
                            f"pg_lstm: {key} is not at one of the network's report times"
                        ) from None
                    values[i] = inputs[name][t, j]
                continue
            if key.index is not None or datatype not in series:
                continue
            try:
                t = times[dt.date.fromisoformat(key.time)]
            except (ValueError, KeyError):
                raise SimulationError(
                    f"pg_lstm: {key} is not at one of the network's report times"
                ) from None
            values[i] = series[datatype][t]
        return values


def _report_dates(dates: Sequence[str], n_steps: int) -> tuple[str, ...]:
    """Return ``report_dates`` as ISO dates, one per report step, increasing (or none).

    Raises
    ------
    ValueError
        If they are not ``n_steps`` increasing ISO dates.
    """
    if not dates:
        return ()
    try:
        parsed = [dt.date.fromisoformat(str(d)) for d in dates]
    except ValueError:
        raise ValueError(f"pg_lstm: report_dates must be ISO dates, got {list(dates)}") from None
    if len(parsed) != n_steps or any(b <= a for a, b in itertools.pairwise(parsed)):
        raise ValueError(
            f"pg_lstm: report_dates must be {n_steps} increasing dates, one per report step, "
            f"got {list(dates)}"
        )
    return tuple(d.isoformat() for d in parsed)


def _input_feature(key: DataKey) -> tuple[int, str] | None:
    """Return ``(j, well)`` of a saved-input key ``MEC:X<j>:<well>``, else ``None``."""
    if key.index is not None or not key.datatype.startswith(RESIDUAL_PREFIX + INPUT_PREFIX):
        return None
    name, _, well = key.datatype.removeprefix(RESIDUAL_PREFIX + INPUT_PREFIX).partition(":")
    return (int(name), well) if name.isdigit() and well else None


#: The inputs that read inputs_statistics_file.
SCALED_INPUTS = ("noise", "time", "own")


def _median_scale(std: NDArray[np.float64]) -> float:
    """Return a well's median physics-slot std over its live slots (1 where none is)."""
    live = std[std > 0]
    return float(np.median(live)) if live.size else 1.0


def _key(name: str) -> int:
    """Return a well's stream key: from its name, so other wells do not change its draws."""
    import zlib

    return zlib.crc32(name.encode())


def physics_input_statistics(run_dir: Path, iteration: int = 0) -> dict[str, NDArray[np.float64]]:
    """Return ``pg_lstm``'s physics-slot statistics from a run's saved inputs.

    The run is one with ``save_inputs`` (a run of the prior, e.g. ``--max-steps 0``): its
    checkpoint ``iter_<iteration>.npz`` holds each well's inputs ``MEC:X<j>:<well>`` at
    every report date and member. For each well and slot ``j``: the mean and std over the
    report dates and members where the slot is perforated (non-zero), as ``<well>:mean``
    and ``<well>:std``, each ``(n_inputs,)``.

    Raises
    ------
    ConfigError
        If the checkpoint is missing or holds no saved inputs.
    """
    path = run_dir / "checkpoints" / f"iter_{iteration}.npz"
    if not path.is_file():
        raise ConfigError(f"no checkpoint {path}")
    with np.load(path, allow_pickle=False) as stored:
        if "auxiliary_keys" not in stored:
            raise ConfigError(f"{path} holds no model-error outputs")
        keys = [str(k) for k in stored["auxiliary_keys"]]
        values = np.asarray(stored["auxiliary_predicted"], dtype=np.float64)
    prefix = f"{RESIDUAL_PREFIX}{INPUT_PREFIX}"
    slots: dict[str, dict[int, list[int]]] = {}
    for row, key in enumerate(keys):
        datatype = key.partition("@")[0]
        if not datatype.startswith(prefix):
            continue
        slot, _, well = datatype[len(prefix) :].partition(":")
        slots.setdefault(well, {}).setdefault(int(slot), []).append(row)
    if not slots:
        raise ConfigError(f"{path} holds no saved inputs: run the prior with save_inputs")
    arrays: dict[str, NDArray[np.float64]] = {}
    for well, by_slot in sorted(slots.items()):
        width = max(by_slot) + 1
        if sorted(by_slot) != list(range(width)):
            raise ConfigError(f"{path}: {well}'s saved inputs miss slots")
        rows = [values[by_slot[j]] for j in range(width)]  # each (n_dates, n_members)
        # Over the perforated entries only: well_features writes 0 where a block is not
        # perforated (or inactive), which would pull a slot's mean down and its std up (the
        # review). A slot never perforated keeps mean 0 and std 0, as its physics inputs.
        live = [r[r != 0.0] for r in rows]
        arrays[f"{well}:mean"] = np.array([v.mean() if v.size else 0.0 for v in live])
        arrays[f"{well}:std"] = np.array([v.std() if v.size else 0.0 for v in live])
    return arrays
