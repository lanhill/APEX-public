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
             and runs without them are unchanged. ``architecture`` other than
             ``"per_well"`` (revision 13: networks shared over wells and report times, or
             latents without a network) is APEX's too.
"""

import datetime as dt
import fnmatch
import itertools
import logging
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from apex.algorithms.model_error.aggregate import (
    N_AGGREGATES,
    N_INPUTS,
    STATIC_AGGREGATES,
    aggregate_features,
    time_features,
)
from apex.algorithms.model_error.bounded import (
    OTHER,
    classify_producer,
    injector_bhp,
    producer_outputs,
)
from apex.algorithms.model_error.lstm import Cell, WellNetwork, latent_residuals, well_residuals
from apex.core.case_state import CaseStateReaderFactory, CornerGeometryReader, WellsReader
from apex.core.errors import ConfigError, SimulationError
from apex.core.options import InputFile, Text, TextList
from apex.core.plugins import model_error_models
from apex.core.simulation import BlockStates, StepStates, WellVectorStates
from apex.domain.observations import DataKey, ObservationSet
from apex.domain.wells import STATIC, WellSchedule
from apex.simulation.deck import case_folder, history_settings
from apex.simulation.model_error import (
    INPUT_PREFIX,
    RESIDUAL_PREFIX,
    CaseFiles,
    ProducerControls,
    ReaderDatedStates,
    feature_names,
    producer_controls,
    well_features,
    well_schedules,
)

__all__ = ["PGLSTMModel"]

logger = logging.getLogger(__name__)

ShutWells = Literal["zero", "ignore"]
#: How the networks' outputs correct the simulated data.
Correction = Literal["additive", "control_aware"]
#: The data types ``correction = "control_aware"`` corrects, per kind of well.
CONTROL_AWARE_DATA = {"producer": ("WOPR", "WBHP", "WWCT"), "injector": ("WBHP",)}
#: The deck simulators whose history controls ``"control_aware"`` reads from the deck.
CONTROL_AWARE_SIMULATORS = ("opm_flow", "eclipse")
#: The largest ``bound_scale_*``: a shift's factor ``e^{c z}`` stays within ``e^{+-20}``.
MAX_BOUND_SCALE = 20.0
#: The pressure unit of each unit system's summary (checked against each case's INIT).
PRESSURE_UNITS = {"metric": "bar", "field": "psia"}
#: The networks' inputs.
Inputs = Literal[
    "physics",
    "standardized",
    "noise",
    "shuffled",
    "time",
    "own",
    "aggregate",
    "aggregate_noise",
    "aggregate_shuffled",
]
#: The shared networks' inputs (revision 13): well-level aggregates, time and an open flag.
AGGREGATE_INPUTS = ("aggregate", "aggregate_noise", "aggregate_shuffled")
#: How the residuals are formed (revision 13): ``"per_well"`` networks (the method's),
#: ``"shared"`` networks (one per kind of well), or latents without a network.
Architecture = Literal["per_well", "shared", "independent", "constant"]
#: The architectures without a network: ``theta`` holds the latents themselves.
LATENT_ARCHITECTURES = ("independent", "constant")
#: The default hidden size per architecture (``hidden_size`` unset).
DEFAULT_HIDDEN_SIZE = {"per_well": 20, "shared": 6}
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
        LSTM hidden size (default 20, or 6 with ``architecture = "shared"``).
    architecture
        ``"per_well"`` (default, the method's): one network per well with one output layer
        per report time. ``"shared"`` (revision 13): one network per kind of well (producers,
        injectors), shared over that kind's wells and over the report times, with one output
        layer per data type; it takes ``inputs`` ``"aggregate"``, ``"aggregate_noise"`` or
        ``"aggregate_shuffled"`` only. ``"independent"``: no network, ``theta`` one latent
        per corrected datum (wells in order, then report time, then output),
        ``z = 2 sigma(theta) - 1``; its state variable must be in the localization's
        ``frozen`` list. ``"constant"``: no network, one latent per well and output, the same
        at every report time, updated. The latent architectures take no inputs (no
        ``inputs``, ``inputs_statistics_file`` or ``save_inputs``; ``hidden_size`` and
        ``cell`` are ignored).
    inputs
        The networks' inputs (the MEC revision's controls, comments C2
        and C4): ``"physics"`` (default) the Peaceman features at the perforated blocks;
        ``"standardized"`` the same features standardized per slot, ``(x - mean) / std``
        with the slot's mean and std from ``inputs_statistics_file``, 0 where the well's
        layout leaves the block unperforated (or it is inactive) and in a slot constant over
        the prior (std within ``CONSTANT_RTOL`` of its mean), so the network's input layer
        sees values of order 1 rather than raw units; not with gas in ``phases``;
        ``"noise"`` seeded Gaussian values of the physics inputs' size, identical for every
        member (so ``r`` depends on ``theta`` alone, with as many parameters), a static
        slot (``DX``... ``PORO``) one value per well and slot, a dynamic slot one per report
        time, each slot's mean and std from ``inputs_statistics_file``; ``"shuffled"`` the
        physics inputs with the report times in a fixed seeded permutation per well;
        ``"time"`` a ramp in every slot with that slot's physics mean and std over the report
        times (the physics inputs' size and scale, one effective input); ``"own"`` the well's
        own simulated outputs (its ``producer_data`` or ``injector_data`` from the summary;
        a deck's run only), standardized by the prior's and scaled to the well's median
        physics-slot std. ``"standardized"``, ``"noise"``, ``"time"`` and ``"own"`` read
        ``inputs_statistics_file``; ``"physics"`` stays raw, as the method's. With
        ``architecture = "shared"`` (revision 13): ``"aggregate"`` the 7 well-level physics
        aggregates of :mod:`apex.algorithms.model_error.aggregate` standardized per kind of
        well (``inputs_statistics_file``'s ``aggregate:<kind>:mean`` and ``:std``), 0 where
        the well has no open block, then the time features and the open flag;
        ``"aggregate_noise"`` the aggregates replaced by seeded standard normal values,
        identical for every member (the static slots 5 and 6 one draw per well, the others
        one per well and report time), 0 where the well has no open block;
        ``"aggregate_shuffled"`` each well's aggregates taken from its donor in
        ``aggregate_donors`` (the same member's). Oil-water decks only.
    inputs_seed
        The seed of ``"noise"``, ``"shuffled"`` and ``"aggregate_noise"`` (default 0).
    inputs_statistics_file
        The statistics of a run of the prior with ``save_inputs``, an ``.npz`` of
        ``<well>:mean`` and ``<well>:std`` (each the physics inputs' size) and, for
        ``"own"``, ``<well>:own_mean`` and ``<well>:own_std`` (each the well's outputs'), as
        ``apex.services.model_error_inputs.write_input_statistics`` writes them; for the
        aggregate inputs ``aggregate:<kind>:mean`` and ``aggregate:<kind>:std`` (7 values
        each, ``write_aggregate_input_statistics``).
    time_origin
        The ISO date the aggregate inputs' time features count years from (the deck's
        ``START``); needed by, and only taken with, the aggregate inputs.
    aggregate_donors
        ``"aggregate_shuffled"``: each well's donor, one name per well in ``producers`` then
        ``injectors`` order; a well of the same kind, never the well itself, each used once
        within its kind (a derangement). Needed by, and only taken with, that input.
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
    correction
        ``"additive"`` (default, the method's): ``y = g + u (2 s - 1)``. ``"control_aware"``
        (:mod:`apex.algorithms.model_error.bounded`): bounded
        corrections by each producer's active control, read from the simulated BHP against
        the floor; a history producer's liquid-rate target and BHP floor come from the
        schedule (``WCONHIST`` under ``WHISTCTL LRAT``, the default 1 atm limit), the deck's
        unit system and ``WHISTCTL`` from its template; the stored residual is ``y - g``.
        A shut producer's rates are left as simulated whatever ``shut_wells`` says (its
        BHP, measured, is corrected). Needs ``schedule_file``, a deck simulator (``opm_flow``,
        ``eclipse``) whose summary holds every producer's ``WOPR``, ``WWCT`` and ``WBHP``,
        producers' data among those and injectors' ``WBHP`` only. A member cannot switch
        control: where ``g`` and the truth differ in their active control, that model
        error is not corrected.
    bound_scale_wopr, bound_scale_wwct, bound_scale_wbhp
        ``"control_aware"``: the bound ``c`` of each type's shift ``r' = c (2 s - 1)``: on
        the logit scale of the liquid rate's share of its target (``WOPR`` at the floor) and
        of the water cut (``ln 2`` each, odds at most doubled or halved), on the log scale of
        the BHP above its floor (``0.05``, about +-5 %; an injector's above 0).
    bound_scale_wbhp_injector
        ``"control_aware"``: the injectors' WBHP bound (revision 13); unset (default),
        ``bound_scale_wbhp`` bounds both kinds, set, ``bound_scale_wbhp`` the producers' only.
    floor_tolerance
        ``"control_aware"``: a producer is at its floor ``F`` when ``|g_bhp - F| <=
        floor_tolerance F`` (default ``1e-3``).
    target_tolerance
        ``"control_aware"``: a producer above its floor is on its target ``T`` when its
        simulated liquid rate is within ``target_tolerance T`` of it (default ``1e-3``);
        one in neither state has its rates left as simulated (counted in the log).
    reach_sigmas
        ``"control_aware"``: an observation outside its bounds (which no corrected value can
        reach) by more than this many of its standard deviations is refused; one within
        them (noise, e.g. a BHP a little below the floor) is counted in a warning (default 3).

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
        hidden_size: int | None = None,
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
        correction: Correction = "additive",
        bound_scale_wopr: float = math.log(2.0),
        bound_scale_wwct: float = math.log(2.0),
        bound_scale_wbhp: float = 0.05,
        floor_tolerance: float = 1e-3,
        target_tolerance: float = 1e-3,
        reach_sigmas: float = 3.0,
        architecture: Architecture = "per_well",
        time_origin: Text | None = None,
        aggregate_donors: TextList = (),
        bound_scale_wbhp_injector: float | None = None,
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
        if inputs not in (
            "physics", "standardized", "noise", "shuffled", "time", "own", *AGGREGATE_INPUTS
        ):  # fmt: skip
            raise ValueError(
                "inputs must be 'physics', 'standardized', 'noise', 'shuffled', 'time', "
                f"'own', 'aggregate', 'aggregate_noise' or 'aggregate_shuffled', got {inputs!r}"
            )
        if architecture not in ("per_well", "shared", *LATENT_ARCHITECTURES):
            raise ValueError(
                "architecture must be 'per_well', 'shared', 'independent' or 'constant', "
                f"got {architecture!r}"
            )
        self.architecture: Architecture = architecture
        _check_architecture(
            architecture, inputs, inputs_statistics_file, save_inputs, phases, time_origin,
            report_dates, aggregate_donors, list(producers), list(injectors),
        )  # fmt: skip
        if architecture in LATENT_ARCHITECTURES:
            logger.info(
                "pg_lstm: architecture = %r has no network; hidden_size and cell are ignored",
                architecture,
            )
        if architecture not in LATENT_ARCHITECTURES and (inputs in SCALED_INPUTS) != (
            inputs_statistics_file is not None
        ):
            raise ValueError(
                "pg_lstm: inputs = 'standardized', 'noise', 'time', 'own' and the aggregate "
                "inputs need inputs_statistics_file, and only they take one"
            )
        if inputs == "standardized" and "gas" in [str(p).lower() for p in phases]:
            # physics_input_statistics drops every 0 as padding, but a gas feature is truly
            # 0 at a perforated block before gas arrives, and would then be standardized
            # to -mean/std over the gas-present entries alone.
            raise ValueError(
                "pg_lstm: inputs = 'standardized' does not take phases with gas yet: the "
                "input statistics leave out the true zeros of gas features"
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
        self.hidden_size = int(
            DEFAULT_HIDDEN_SIZE.get(architecture, 1) if hidden_size is None else hidden_size
        )
        self.time_origin = None if time_origin is None else str(time_origin)
        self.aggregate_donors = tuple(str(d) for d in aggregate_donors)
        self.bound_scale_wbhp_injector = (
            None if bound_scale_wbhp_injector is None else float(bound_scale_wbhp_injector)
        )
        if cell not in ("lstm", "gru"):
            raise ValueError(f"cell must be 'lstm' or 'gru', got {cell!r}")
        self.cell: Cell = cell
        self.scales: dict[str, float] | None = None
        self.report_dates = _report_dates(report_dates, len(steps))
        self._time: NDArray[np.float64] | None = None
        if self.inputs in AGGREGATE_INPUTS:
            assert self.time_origin is not None  # _check_architecture
            try:
                self._time = time_features(self.report_dates, self.time_origin)
            except ValueError as error:
                raise ValueError(f"pg_lstm: {error}") from None
        self.wells: list[WellSchedule] = []
        self.networks: list[WellNetwork] = []
        self._slices: list[slice] = []
        self._n_params = 0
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
        self._schedule_files: list[Path] = []
        if schedule_file is not None:
            self._schedule_files = [Path(schedule_file)]
            if initial_schedule_file is not None:
                self._schedule_files.insert(0, Path(initial_schedule_file))
        self.correction: Correction = correction
        self.bound_scales = {
            "WOPR": float(bound_scale_wopr),
            "WWCT": float(bound_scale_wwct),
            "WBHP": float(bound_scale_wbhp),
        }
        self.floor_tolerance = float(floor_tolerance)
        self.target_tolerance = float(target_tolerance)
        self.reach_sigmas = float(reach_sigmas)
        if self.bound_scale_wbhp_injector is not None and correction != "control_aware":
            raise ValueError(
                "pg_lstm: bound_scale_wbhp_injector bounds control_aware's injector BHP shift; "
                f"it has no effect with correction = {correction!r}"
            )
        if self.bound_scale_wbhp_injector is not None and not (
            math.isfinite(self.bound_scale_wbhp_injector)
            and 0 < self.bound_scale_wbhp_injector <= MAX_BOUND_SCALE
        ):
            raise ValueError(
                f"pg_lstm: bound_scale_wbhp_injector must be in (0, {MAX_BOUND_SCALE:g}], got "
                f"{self.bound_scale_wbhp_injector}"
            )
        self.controls: dict[str, ProducerControls] | None = None
        self.unit_system = "metric"  # the deck's, set with the controls
        self._check_correction()
        for name, wanted in (("causal_mask", self.causal_mask), ("save_inputs", self.save_inputs)):
            if wanted and not self.report_dates:
                raise ValueError(
                    f"pg_lstm: {name} needs report_dates, the ISO date of each of the "
                    f"{len(steps)} report steps"
                )

    def _check_correction(self) -> None:
        """Refuse ``correction`` values and combinations it does not support (revision 12)."""
        if self.correction not in ("additive", "control_aware"):
            raise ValueError(
                f"correction must be 'additive' or 'control_aware', got {self.correction!r}"
            )
        if self.correction == "additive":
            return
        if not self._schedule_files:
            raise ValueError(
                "pg_lstm: correction = 'control_aware' reads the history controls from the "
                "deck's schedule: give schedule_file"
            )
        for name, kind, outputs in self.well_specs:
            extra = [o for o in outputs if o not in CONTROL_AWARE_DATA[kind]]
            if extra:
                raise ValueError(
                    f"pg_lstm: correction = 'control_aware' corrects a {kind}'s "
                    f"{', '.join(CONTROL_AWARE_DATA[kind])} only, not {name}'s {extra}"
                )
            if kind == "producer" and "WWCT" in outputs and "WOPR" not in outputs:
                # The oil rate follows the corrected water cut (the liquid rate is the
                # target): an uncorrected WOPR would break that identity.
                raise ValueError(
                    f"pg_lstm: correction = 'control_aware' corrects {name}'s WOPR with its "
                    "WWCT: give producer_data both, or neither"
                )
        for datatype, scale in self.bound_scales.items():
            # c <= MAX_BOUND_SCALE keeps e^{c z} far from overflow (e^20 ~ 5e8).
            if not (math.isfinite(scale) and 0 < scale <= MAX_BOUND_SCALE):
                raise ValueError(
                    f"pg_lstm: bound_scale_{datatype.lower()} must be in (0, "
                    f"{MAX_BOUND_SCALE:g}], got {scale}"
                )
        for name, tolerance in (
            ("floor_tolerance", self.floor_tolerance),
            ("target_tolerance", self.target_tolerance),
        ):
            if not (0 < tolerance < 1):
                raise ValueError(f"pg_lstm: {name} must be in (0, 1), got {tolerance}")
        if not (math.isfinite(self.reach_sigmas) and self.reach_sigmas >= 0):
            raise ValueError(f"pg_lstm: reach_sigmas must be >= 0, got {self.reach_sigmas}")

    @property
    def requires_frozen_parameters(self) -> bool:
        """Whether the run's localization must freeze ``theta`` (``"independent"``, rev. 13)."""
        return self.architecture == "independent"

    @property
    def control_aware(self) -> bool:
        """Whether the correction is ``"control_aware"``."""
        return self.correction == "control_aware"

    @property
    def needs_case_summary(self) -> bool:
        """Whether the residuals read the run's summary vectors (a deck run's, not a proxy's)."""
        return self.control_aware

    def check_simulator(self, name: str, options: dict[str, object]) -> None:
        """Read the deck's history controls for ``"control_aware"`` (revision 12).

        Nothing for the additive correction. Otherwise the deck's unit system and
        ``WHISTCTL`` from its template (:func:`~apex.simulation.deck.history_settings`),
        then each producer's target and floor (:meth:`use_history_settings`).

        Raises
        ------
        ValueError
            If the simulator is not a deck simulator, the template's unit system or
            ``WHISTCTL`` cannot be read from its text, or the controls are refused.
        """
        if not self.control_aware:
            return
        if name not in CONTROL_AWARE_SIMULATORS:
            raise ValueError(
                f"correction = 'control_aware' reads a deck's history controls; the {name!r} "
                f"simulator is not one of {', '.join(CONTROL_AWARE_SIMULATORS)}"
            )
        template = options.get("deck_template_file")
        if not isinstance(template, str):
            raise ValueError(
                "correction = 'control_aware' reads the deck's unit system and WHISTCTL from "
                "its deck_template_file"
            )
        settings = history_settings(Path(template), case_folder(options))
        if settings.unit_system is None or settings.templated:
            raise ValueError(
                "correction = 'control_aware': the deck's unit system or WHISTCTL is "
                "templated or defaulted (inside a Mako block, an expression or 1*), so it "
                "cannot be read"
            )
        producers = [n for n, kind, _ in self.well_specs if kind == "producer"]
        for well in settings.controlled_wells:
            matched = [p for p in producers if p == well or fnmatch.fnmatchcase(p, well)]
            if matched or well.startswith("*") or "$" in well:
                raise ValueError(
                    f"correction = 'control_aware': the deck has a WCONPROD or WELTARG record "
                    f"for {well!r} ({', '.join(matched) or 'a well list or templated'}), "
                    "which could change a history producer's target or BHP limit; only "
                    "WCONHIST history controls "
                    "with the default limit are read"
                )
        if settings.unread:
            # Brugge's deck includes its files by templated paths: what is there is read
            # through schedule_file (and initial_schedule_file) only.
            logger.warning(
                "pg_lstm control_aware: %d part(s) of the deck's text were not read (e.g. %s); "
                "a WCONPROD, WELTARG or WHISTCTL there is not seen, only schedule_file's",
                len(settings.unread),
                settings.unread[0],
            )
        if settings.after_history:
            raise ValueError(
                "correction = 'control_aware': the deck sets WHISTCTL after a WCONHIST "
                "record, whose control mode before it is its own; set WHISTCTL before the "
                "history"
            )
        if len(set(settings.history_control)) > 1:
            raise ValueError(
                "correction = 'control_aware': the deck sets WHISTCTL to different modes "
                f"{list(settings.history_control)}; one mode is supported"
            )
        self.use_history_settings(settings.unit_system, settings.history_control)

    def use_history_settings(self, unit_system: str, history_control: Sequence[str]) -> None:
        """Read each producer's liquid-rate target and BHP floor from the schedule.

        Parameters
        ----------
        unit_system
            The deck's, ``"metric"`` or ``"field"``.
        history_control
            The deck's ``WHISTCTL`` modes, in order.

        Raises
        ------
        ValueError
            As :func:`~apex.simulation.model_error.producer_controls`.
        """
        producers = [name for name, kind, _ in self.well_specs if kind == "producer"]
        self.unit_system = unit_system
        self.controls = {
            c.name: c
            for c in producer_controls(
                self._schedule_files,
                self.report_steps,
                producers,
                unit_system=unit_system,
                history_control=history_control,
            )
        }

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
        if self.architecture != "per_well":
            self._use_layout_revision_13()
            return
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
        self._n_params = int(offsets[-1])

    def _use_layout_revision_13(self) -> None:
        """Size the shared networks or the latents (revision 13), after the layout.

        ``"shared"``: one network per kind of well that has wells, the producers' first, each
        well's slice its kind's. ``"independent"``: ``L O_w`` latents per well, in report
        time then output order; ``"constant"``: ``O_w`` per well.

        Raises
        ------
        ValueError
            If ``inputs_statistics_file`` lacks a kind's aggregate statistics.
        """
        steps = len(self.report_steps)
        if self.architecture in LATENT_ARCHITECTURES:
            self.networks = []
            sizes = [
                len(w.outputs) * (steps if self.architecture == "independent" else 1)
                for w in self.wells
            ]
            offsets = np.cumsum([0, *sizes])
            self._slices = [slice(int(a), int(b)) for a, b in itertools.pairwise(offsets)]
            self._n_params = int(offsets[-1])
            return
        kinds: dict[str, tuple[WellNetwork, slice]] = {}
        start = 0
        for kind in ("producer", "injector"):
            members = [w for w in self.wells if w.kind == kind]
            if not members:
                continue  # a kind without wells has no network
            for part in ("mean", "std"):
                stat = self._statistics.get(f"aggregate:{kind}:{part}")
                if stat is None or stat.shape != (N_AGGREGATES,):
                    raise ValueError(
                        f"pg_lstm: inputs_statistics_file needs aggregate:{kind}:{part} of "
                        f"{N_AGGREGATES} values (apex.services.model_error_inputs."
                        "write_aggregate_input_statistics)"
                    )
            network = WellNetwork(
                N_INPUTS, self.hidden_size, len(members[0].outputs), steps, self.cell,
                shared_head=True,
            )  # fmt: skip
            kinds[kind] = (network, slice(start, start + network.n_params))
            start += network.n_params
        self.networks = [kinds[w.kind][0] for w in self.wells]
        self._slices = [kinds[w.kind][1] for w in self.wells]
        self._n_params = start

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
        mask = np.zeros((self.network_params, len(keys)), dtype=bool)
        if self.architecture in LATENT_ARCHITECTURES:
            self._latent_mask(mask, keys, position)
            return mask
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
                mask[part.start : part.start + recurrent, i] = True
                # Report time t's output layer, or the one every time shares (revision 13).
                head = part.start + recurrent + (0 if network.shared_head else t) * (o * h + o)
                heads = [well.outputs.index(output)]
                if self.control_aware and output == "WOPR" and "WWCT" in well.outputs:
                    # Revision 12: the oil rate follows the corrected water cut.
                    heads.append(well.outputs.index("WWCT"))
                for k in heads:
                    mask[head + k * h : head + (k + 1) * h, i] = True  # row k of fc_t.weight
                    mask[head + o * h + k, i] = True  # fc_t.bias[k]
        return mask

    def _latent_mask(
        self, mask: NDArray[np.bool_], keys: Sequence[DataKey], position: dict[str, int]
    ) -> None:
        """Fill the exact mask of the latent architectures (revision 13), in place.

        ``"independent"``: latent ``(w, t, k)`` acts on output ``k`` of well ``w`` at ``t``
        only; ``"constant"``: latent ``(w, k)`` on output ``k`` of ``w`` at every time. Under
        ``"control_aware"`` the water cut's latent also acts on the oil rate (revision 12).

        Raises
        ------
        ValueError
            If a corrected key's date is not one of ``report_dates``.
        """
        for well, part in zip(self.wells, self._slices, strict=True):
            o = len(well.outputs)
            for i, key in enumerate(keys):
                output, _, name = key.datatype.partition(":")
                if key.index is not None or name != well.name or output not in well.outputs:
                    continue
                t = position.get(key.time[:10])
                if t is None:
                    raise ValueError(
                        f"pg_lstm: {key} is not at one of the report dates {self.report_dates}"
                    )
                heads = [well.outputs.index(output)]
                if self.control_aware and output == "WOPR" and "WWCT" in well.outputs:
                    heads.append(well.outputs.index("WWCT"))
                for k in heads:
                    offset = t * o + k if self.architecture == "independent" else k
                    mask[part.start + offset, i] = True

    @property
    def summary_vectors(self) -> list[tuple[str, str]]:
        """Return the ``(keyword, well)`` vectors the deck's summary must hold for the inputs.

        Every well's ``WBHP``, for its feature ``PRESS_DIFF`` (the well's bottom-hole
        pressure minus each perforated block's pressure), whether or not it is observed;
        with ``"control_aware"`` also every producer's ``WOPR`` and ``WWCT`` (revision 12).
        """
        vectors = [("WBHP", well.name) for well in self.wells]
        if self.control_aware:
            vectors += [
                (keyword, well.name)
                for keyword in ("WOPR", "WWCT")
                for well in self.wells
                if well.kind == "producer"
            ]
        return vectors

    @property
    def n_params(self) -> int:
        """The state variable's size: :attr:`network_params` here; a subclass may differ."""
        return self.network_params

    @property
    def network_params(self) -> int:
        """The networks' (or latents') own parameters: :meth:`well_residuals`' ``theta``.

        Every network's (each shared one once), or the latents (revision 13). A subclass
        may map a state of another size (:attr:`n_params`) to these.
        """
        return self._n_params

    @property
    def network_slices(self) -> list[slice]:
        """Each well's parameters in ``theta``, in :attr:`wells`' order (shared ones repeated)."""
        return list(self._slices)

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
                if self.control_aware:
                    continue  # revision 12: u is not used (reachability is checked below)
                if scales[datatype] <= 0:
                    # u (2 s - 1) with u <= 0 would give no residual, or one of the wrong
                    # sign (Luo 2026's |d_max| agrees with max d only for d >= 0).
                    raise ValueError(
                        f"pg_lstm: {datatype}'s observations are never positive, so its "
                        "residual scale 0.9999 max(d_obs) is not positive; leave it out"
                    )
        if self.control_aware:
            self._check_reachable(observations)
        # Revision 13: the scales and the reachability check read every observation, held-out
        # (cv, test) data included. With the additive correction u scales every residual, so
        # a held-out observation larger than the history's changes the forecasts and the
        # update; with control_aware u is unused and the check can only refuse a run.
        logger.info(
            "pg_lstm fit: %d observation(s) read, held-out (cv, test) data included, for the "
            "residual scales%s",
            observations.n_data,
            " and the reachability check" if self.control_aware else "",
        )
        self.scales = scales

    def _check_reachable(self, observations: ObservationSet) -> None:
        """Refuse an observation no control-aware correction can reach (revision 12).

        The corrected water cut lies in ``[0, 1]``; a producer's oil rate in ``[0, T]`` with
        ``T`` its liquid target at the datum's report time (with ``report_dates``; else the
        well's largest target), its BHP at or above its floor; an injector's BHP at or
        above 0. Observed data carry noise, so an observation outside its bounds by at most
        ``reach_sigmas`` of its standard deviations is only counted in a warning (on the
        Brugge benchmark's noisy data 25 of 1400 lie outside, the farthest by 2.8).

        Raises
        ------
        ValueError
            If the history controls were not read (:meth:`check_simulator`), or naming the
            first observation outside its bounds.
        """
        if self.controls is None:
            raise ValueError(
                "correction = 'control_aware' needs the deck's history controls before the "
                "observations (check_simulator or use_history_settings)"
            )
        position = {date: t for t, date in enumerate(self.report_dates)}
        kinds = {w.name: w.kind for w in self.wells}
        outside = 0
        for key, value, variance in zip(
            observations.keys, observations.values, observations.variances, strict=True
        ):
            output, _, well = key.datatype.partition(":")
            if key.index is not None or well not in kinds:
                continue
            if kinds[well] == "injector":
                low, high = (0.0, math.inf) if output == "WBHP" else (-math.inf, math.inf)
            elif output == "WWCT":
                low, high = 0.0, 1.0
            elif output == "WOPR":
                targets = self.controls[well].liquid_target
                t = position.get(key.time[:10])
                low, high = 0.0, float(targets[t] if t is not None else targets.max())
            elif output == "WBHP":
                low, high = float(self.controls[well].bhp_floor.min()), math.inf
            else:
                continue
            beyond = max(low - float(value), float(value) - high, 0.0)
            if beyond == 0.0:
                continue
            if beyond > self.reach_sigmas * math.sqrt(float(variance)):
                raise ValueError(
                    f"correction = 'control_aware': the observation {key.datatype} at "
                    f"{key.time} is {float(value):g}, outside [{low:g}, {high:g}] by more "
                    f"than reach_sigmas = {self.reach_sigmas:g} of its standard deviations: "
                    "no corrected value can reach it"
                )
            outside += 1
        if outside:
            logger.warning(
                "pg_lstm control_aware: %d observation(s) lie outside their bounds within "
                "%g standard deviations (noise); no corrected value reaches them exactly",
                outside,
                self.reach_sigmas,
            )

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
        if self.architecture in LATENT_ARCHITECTURES:
            # No network, no inputs: nothing is read from the member's states.
            return [np.zeros((steps, 0)) for _ in self.wells]
        if self.inputs in AGGREGATE_INPUTS:
            return self._aggregate_inputs(files)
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
        if self.inputs == "standardized":
            return [self._standardized(w, x) for w, x in zip(self.wells, physics, strict=True)]
        if self.inputs == "shuffled":
            return [
                x[np.random.default_rng([self.inputs_seed, _key(w.name)]).permutation(steps)]
                for w, x in zip(self.wells, physics, strict=True)
            ]
        return physics

    def _aggregate_inputs(self, files: BlockStates) -> list[NDArray[np.float64]]:
        """Return each well's shared-network inputs ``(n_steps, 10)`` (revision 13).

        Slots 0-6 the aggregates (:mod:`apex.algorithms.model_error.aggregate`) standardized
        by the well's kind's pooled statistics (a slot constant over them is 0), replaced by
        seeded noise (``"aggregate_noise"``) or by the donor's (``"aggregate_shuffled"``),
        and 0 where the well's own ``B`` is empty; slots 7-8 the time features; slot 9 the
        open flag, 1 where the well is open and ``B`` is not empty.
        """
        return self.aggregate_inputs(
            well_features(files, self.wells, self.report_steps, self.phases)
        )

    def aggregate_inputs(self, physics: Sequence[NDArray[np.float64]]) -> list[NDArray[np.float64]]:
        """Return :meth:`_aggregate_inputs` from each well's per-block physics inputs.

        ``physics`` is :func:`~apex.simulation.model_error.well_features`' (one
        ``(n_steps, F B)`` array per well, in :attr:`wells`' order): what a run of the prior
        with ``inputs = "physics"`` and ``save_inputs`` stores, so a prior ensemble's inputs
        can be rebuilt without simulating it.
        """
        steps = len(self.report_steps)
        assert self._time is not None
        names = feature_names(self.phases)
        standardized: dict[str, NDArray[np.float64]] = {}
        live: dict[str, NDArray[np.bool_]] = {}
        if self.inputs == "aggregate_noise":
            # Only the layout's B (perforated, not padding) is needed: padding is of the
            # member's states (an inactive cell), so the states are read as for the others.
            for well, x in zip(self.wells, physics, strict=True):
                try:
                    _, live[well.name] = aggregate_features(x, well.perforated, names)
                except ValueError as error:
                    raise SimulationError(f"pg_lstm: {well.name}: {error}") from None
                standardized[well.name] = self._aggregate_noise(well)
        else:
            for well, x in zip(self.wells, physics, strict=True):
                try:
                    raw, live[well.name] = aggregate_features(x, well.perforated, names)
                except ValueError as error:
                    raise SimulationError(f"pg_lstm: {well.name}: {error}") from None
                mean = self._statistics[f"aggregate:{well.kind}:mean"]
                std = self._statistics[f"aggregate:{well.kind}:std"]
                constant = std <= CONSTANT_RTOL * np.maximum(np.abs(mean), 1.0)
                z = np.where(constant, 0.0, (raw - mean) / np.where(constant, 1.0, std))
                standardized[well.name] = np.where(live[well.name][:, None], z, 0.0)
        donors = dict(zip([w.name for w in self.wells], self.aggregate_donors, strict=False))
        result = []
        for well in self.wells:
            source = donors[well.name] if self.inputs == "aggregate_shuffled" else well.name
            own = live[well.name]
            x = np.zeros((steps, N_INPUTS))
            x[:, :N_AGGREGATES] = np.where(own[:, None], standardized[source], 0.0)
            x[:, N_AGGREGATES : N_AGGREGATES + 2] = self._time
            x[:, N_AGGREGATES + 2] = (np.asarray(well.open, dtype=bool) & own).astype(float)
            result.append(x)
        return result

    def _aggregate_noise(self, well: WellSchedule) -> NDArray[np.float64]:
        """Return a well's noise aggregates ``(n_steps, 7)``, the same every call and member.

        The stream ``default_rng([inputs_seed, crc32(name)])`` draws 7 standard normals, the
        static slots' (5 and 6, constant in time), then ``n_steps x 7`` in C order, the
        dynamic slots' (0-4) per report time, as :meth:`_noise` does.
        """
        steps = len(self.report_steps)
        static = np.isin(np.arange(N_AGGREGATES), STATIC_AGGREGATES)
        rng = np.random.default_rng([self.inputs_seed, _key(well.name)])
        once, every = rng.standard_normal(N_AGGREGATES), rng.standard_normal((steps, N_AGGREGATES))
        return np.where(static, once, every)

    def bound_scale(self, well: WellSchedule, output: str) -> float:
        """Return the control-aware shift's scale ``c`` of a well's output (revision 12).

        The shift is ``c z``, ``z`` the network's ``2 s - 1``; an injector's WBHP has its own
        (``bound_scale_wbhp_injector``, revision 13).
        """
        return self._bound_scale(well, output)

    def _bound_scale(self, well: WellSchedule, output: str) -> float:
        """Return the bound ``c`` of a well's output (an injector's WBHP its own, revision 13)."""
        if (
            output == "WBHP"
            and well.kind == "injector"
            and self.bound_scale_wbhp_injector is not None
        ):
            return self.bound_scale_wbhp_injector
        return self.bound_scales[output]

    def _standardized(
        self, well: WellSchedule, physics: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Return a well's physics inputs standardized per slot, ``(n_steps, n_inputs)``.

        ``(x - mean) / std`` with the slot's statistics (:func:`physics_input_statistics`).

        - **Padding stays 0**: where :func:`well_features` wrote no feature (the block not
          perforated at that time, from the layout, or inactive, where every feature of the
          block is 0: an active cell's ``DX`` is not), rather than ``-mean / std`` (with a
          median slot mean of about 56 and std of about 0.03 on Brugge, thousands). A
          perforated entry whose value is 0 (e.g. ``SGAS``) is standardized like any other.
        - **A slot constant over the prior is 0**, a dead slot: its std is not exactly 0 in
          general (``np.std`` of identical values is the mean's rounding error, about
          1e-14 of it, which would turn the slot into a constant +-1), so a std within
          ``CONSTANT_RTOL`` of the slot's magnitude counts as none.
        - **Not clipped**: a member far outside the prior's range gets a large ``|z|``.
        """
        mean = self._statistics[f"{well.name}:mean"]
        std = self._statistics[f"{well.name}:std"]
        steps, blocks = physics.shape[0], len(well.blocks)
        # Slot j is feature j // blocks at block j % blocks (well_features' C-order reshape).
        by_block = physics.reshape(steps, -1, blocks)
        padded = ~np.asarray(well.perforated, dtype=bool) | np.all(by_block == 0.0, axis=1)
        padded_slots = np.broadcast_to(padded[:, None, :], by_block.shape).reshape(steps, -1)
        constant = std <= CONSTANT_RTOL * np.maximum(np.abs(mean), 1.0)
        live = ~padded_slots & ~constant
        return np.where(live, (physics - mean) / np.where(constant, 1.0, std), 0.0)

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
        if theta.shape != (self.network_params,):
            raise ValueError(
                f"pg_lstm: {self.state_variable} must have {self.network_params} values, "
                f"got {theta.shape}"
            )
        result = {}
        if self.architecture in LATENT_ARCHITECTURES:
            return self._latent_residuals(theta)
        for well, network, part, x in zip(
            self.wells, self.networks, self._slices, sequences, strict=True
        ):
            if self.control_aware:
                # Revision 12: the network's z = 2 s - 1 (unit scale, every time), as the
                # shift r' = c z of each type; the bounds and the shut rule come after.
                unit = np.ones(len(well.outputs))
                every = np.ones((len(self.report_steps), len(well.outputs)), dtype=bool)
                z = well_residuals(network, x[:, :, None], theta[part, None], unit, every)
                for k, output in enumerate(well.outputs):
                    result[f"{output}:{well.name}"] = self._bound_scale(well, output) * z[:, k, 0]
                continue
            scale = self.output_scale(well)
            open_mask = self.open_mask(well)
            r = well_residuals(network, x[:, :, None], theta[part, None], scale, open_mask)[:, :, 0]
            for k, output in enumerate(well.outputs):
                result[f"{output}:{well.name}"] = r[:, k]
        return result

    def _latent_residuals(self, theta: NDArray[np.float64]) -> dict[str, NDArray[np.float64]]:
        """Each output's residuals from the latents themselves (revision 13), no network."""
        steps = len(self.report_steps)
        result = {}
        for well, part in zip(self.wells, self._slices, strict=True):
            o = len(well.outputs)
            if self.architecture == "independent":
                latents = theta[part].reshape(steps, o)  # report time, then output
            else:
                latents = np.broadcast_to(theta[part], (steps, o))
            if self.control_aware:
                unit = np.ones(o)
                every = np.ones((steps, o), dtype=bool)
                z = latent_residuals(latents[:, :, None], unit, every)[:, :, 0]
                for k, output in enumerate(well.outputs):
                    result[f"{output}:{well.name}"] = self._bound_scale(well, output) * z[:, k]
                continue
            r = latent_residuals(latents[:, :, None], self.output_scale(well), self.open_mask(well))
            for k, output in enumerate(well.outputs):
                result[f"{output}:{well.name}"] = r[:, k, 0]
        return result

    def control_aware_residuals(
        self, states: BlockStates, shifts: dict[str, NDArray[np.float64]]
    ) -> dict[str, NDArray[np.float64]]:
        """Return each output's ``y - g`` from the shifts ``r'`` (revision 12).

        ``g`` is each well's simulated outputs at the report steps from the run's summary
        (every producer's ``WOPR``, ``WWCT`` and ``WBHP``, modelled or not); ``y`` the
        control-aware correction (:mod:`apex.algorithms.model_error.bounded`).

        Raises
        ------
        SimulationError
            If the states have no summary vectors (a surrogate's), or lack a vector.
        ConfigError
            If the case's pressure unit is not the deck's unit system's.
        """
        if not isinstance(states, WellVectorStates):
            raise SimulationError(
                f"pg_lstm: correction = 'control_aware' reads a deck run's summary; "
                f"{states.label} has no summary vectors"
            )
        assert self.controls is not None  # read when built (check_simulator)
        unit = getattr(getattr(states, "files", None), "unit", None)
        if isinstance(states, CaseFiles) and callable(unit):
            found, expected = unit("PRESSURE"), PRESSURE_UNITS[self.unit_system]
            if found is not None and found != expected:
                raise ConfigError(
                    f"pg_lstm: {states.label} reports pressures in {found}, but the deck's "
                    f"{self.unit_system} units (the BHP floor) are in {expected}"
                )
        steps = self.report_steps
        result: dict[str, NDArray[np.float64]] = {}
        neither = 0
        for well in self.wells:

            def simulated(keyword: str, name: str = well.name) -> NDArray[np.float64]:
                return np.array([states.well_vector(keyword, name, s) for s in steps])

            def shift(output: str, name: str = well.name) -> NDArray[np.float64]:
                found = shifts.get(f"{output}:{name}")
                return np.zeros(len(steps)) if found is None else found

            if well.kind == "injector":
                g = simulated("WBHP")
                result[f"WBHP:{well.name}"] = injector_bhp(g, shift("WBHP")) - g
                continue
            control = self.controls[well.name]
            g_opr, g_wct, g_bhp = simulated("WOPR"), simulated("WWCT"), simulated("WBHP")
            state = classify_producer(
                g_opr,
                g_wct,
                g_bhp,
                control.liquid_target,
                control.bhp_floor,
                np.asarray(well.open, dtype=bool),
                floor_tolerance=self.floor_tolerance,
                target_tolerance=self.target_tolerance,
            )
            neither += int(np.count_nonzero(state == OTHER))
            y = producer_outputs(
                state,
                g_opr,
                g_wct,
                g_bhp,
                control.liquid_target,
                control.bhp_floor,
                shift("WOPR"),
                shift("WWCT"),
                shift("WBHP"),
            )
            simulated_values = (g_opr, g_wct, g_bhp)
            for output, y_k, g_k in zip(("WOPR", "WWCT", "WBHP"), y, simulated_values, strict=True):
                if output in well.outputs:
                    result[f"{output}:{well.name}"] = y_k - g_k
        if neither:
            # One line per member and forecast, not per well.
            logger.info(
                "pg_lstm control_aware: %s has %d producer row(s) neither at the BHP floor nor "
                "on the liquid target; their rates are left as simulated",
                states.label,
                neither,
            )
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
        if self.control_aware:
            series = self.control_aware_residuals(states, series)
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


def _check_architecture(
    architecture: str,
    inputs: str,
    statistics: object,
    save_inputs: bool,
    phases: Sequence[str],
    time_origin: object,
    report_dates: Sequence[str],
    donors: Sequence[str],
    producers: Sequence[str],
    injectors: Sequence[str],
) -> None:
    """Refuse what an architecture or the aggregate inputs cannot take (revision 13).

    Raises
    ------
    ValueError
        Naming the combination refused.
    """
    if architecture in LATENT_ARCHITECTURES:
        if inputs != "physics" or statistics is not None or save_inputs:
            raise ValueError(
                f"pg_lstm: architecture = {architecture!r} has no network and takes no inputs: "
                "leave out inputs, inputs_statistics_file and save_inputs"
            )
    elif architecture == "shared" and inputs not in AGGREGATE_INPUTS:
        raise ValueError(
            "pg_lstm: architecture = 'shared' takes inputs = 'aggregate', 'aggregate_noise' or "
            f"'aggregate_shuffled' (one network over wells needs well-level inputs), not {inputs!r}"
        )
    elif architecture == "per_well" and inputs in AGGREGATE_INPUTS:
        raise ValueError(f"pg_lstm: inputs = {inputs!r} needs architecture = 'shared'")
    if inputs in AGGREGATE_INPUTS:
        if time_origin is None:
            raise ValueError(f"pg_lstm: inputs = {inputs!r} needs time_origin, an ISO date")
        if not report_dates:
            raise ValueError(f"pg_lstm: inputs = {inputs!r} needs report_dates")
        if sorted(str(p).lower() for p in phases) != ["oil", "water"]:
            raise ValueError(
                f"pg_lstm: inputs = {inputs!r} aggregates an oil-water deck's water saturation "
                f"and densities: phases must be oil and water, got {list(phases)}"
            )
    elif time_origin is not None:
        raise ValueError("pg_lstm: time_origin is taken only with the aggregate inputs")
    if (inputs == "aggregate_shuffled") != bool(donors):
        raise ValueError(
            "pg_lstm: aggregate_donors is needed by, and taken only with, "
            "inputs = 'aggregate_shuffled'"
        )
    if donors:
        _check_donors([str(d) for d in donors], [str(w) for w in producers],
                      [str(w) for w in injectors])  # fmt: skip


def _check_donors(donors: list[str], producers: list[str], injectors: list[str]) -> None:
    """Refuse a donor list that is not a derangement within each kind (revision 13).

    Raises
    ------
    ValueError
        If the list's length is not the wells', a donor is the well itself or of the other
        kind, or a donor is used twice.
    """
    wells = producers + injectors
    if len(donors) != len(wells):
        raise ValueError(
            f"pg_lstm: aggregate_donors needs one donor per well ({len(wells)}, producers then "
            f"injectors), got {len(donors)}"
        )
    for kind, names, given in (
        ("producer", producers, donors[: len(producers)]),
        ("injector", injectors, donors[len(producers) :]),
    ):
        for well, donor in zip(names, given, strict=True):
            if donor == well:
                raise ValueError(f"pg_lstm: aggregate_donors gives {well} itself as its donor")
            if donor not in names:
                raise ValueError(
                    f"pg_lstm: aggregate_donors gives {well} the donor {donor!r}, which is not "
                    f"a {kind}"
                )
        repeated = sorted({d for d in given if given.count(d) > 1})
        if repeated:
            raise ValueError(f"pg_lstm: aggregate_donors uses {repeated} more than once")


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
SCALED_INPUTS = ("standardized", "noise", "time", "own", *AGGREGATE_INPUTS)
#: ``"standardized"``: a slot whose std is at most this fraction of ``max(|mean|, 1)`` is
#: constant over the prior (the std of identical values is the mean's rounding error).
CONSTANT_RTOL = 1e-10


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


def aggregate_input_statistics(
    run_dir: Path,
    wells: Sequence[WellSchedule],
    report_dates: Sequence[str],
    iteration: int = 0,
    until: str | None = None,
) -> dict[str, NDArray[np.float64]]:
    """Return the shared networks' aggregate statistics from a run's saved inputs.

    The run is one with ``save_inputs`` and the raw ``"physics"``
    inputs (a run of the prior): its checkpoint ``iter_<iteration>.npz`` holds each well's
    per-block inputs ``MEC:X<j>:<well>`` at every report date and member. For each kind of
    well, the 7 aggregates (:func:`~apex.algorithms.model_error.aggregate.aggregate_features`,
    an oil-water layout) are pooled over its wells, the report dates up to ``until``
    (inclusive; every date without it) and the members, where the well's ``B`` is not
    empty; their mean and std (ddof 0) are ``aggregate:<kind>:mean`` and
    ``aggregate:<kind>:std``, each ``(7,)``.

    Parameters
    ----------
    run_dir
        The run's directory.
    wells
        The run's well layout (its model's ``wells``), giving each well's kind, blocks and
        perforations at the report dates.
    report_dates
        The ISO date of each report step of the layout.
    iteration
        The checkpoint read.
    until
        The last ISO date pooled (a history cutoff), or ``None``.

    Raises
    ------
    ConfigError
        If the checkpoint is missing or lacks a well's saved inputs at a report date, or a
        kind has no entry to pool.
    """
    path = run_dir / "checkpoints" / f"iter_{iteration}.npz"
    if not path.is_file():
        raise ConfigError(f"no checkpoint {path}")
    with np.load(path, allow_pickle=False) as stored:
        if "auxiliary_keys" not in stored:
            raise ConfigError(f"{path} holds no model-error outputs")
        keys = [str(k) for k in stored["auxiliary_keys"]]
        values = np.asarray(stored["auxiliary_predicted"], dtype=np.float64)
    rows = {key: i for i, key in enumerate(keys)}
    last = None if until is None else dt.date.fromisoformat(str(until))
    names = feature_names(("oil", "water"))
    pooled: dict[str, list[NDArray[np.float64]]] = {}
    for well in wells:
        width = len(names) * len(well.blocks)
        steps = [
            t
            for t, d in enumerate(report_dates)
            if last is None or dt.date.fromisoformat(str(d)) <= last
        ]
        physics = np.empty((len(steps), width, values.shape[-1]))
        for row, t in enumerate(steps):
            for j in range(width):
                key = f"{RESIDUAL_PREFIX}{INPUT_PREFIX}{j}:{well.name}@{report_dates[t]}"
                if key not in rows:
                    raise ConfigError(
                        f"{path} has no saved input {key}: run the prior with save_inputs and "
                        "inputs = 'physics' on the same layout"
                    )
                physics[row, j] = values[rows[key]]
        if not np.all(np.isfinite(physics)):
            raise ConfigError(f"{path}: {well.name}'s saved inputs are not all finite")
        try:
            raw, live = aggregate_features(physics, well.perforated[steps], names)
        except ValueError as error:
            raise ConfigError(f"{path}: {well.name}: {error}") from None
        # Entries where B is not empty: (n_live, 7) over dates x members.
        pooled.setdefault(well.kind, []).append(np.moveaxis(raw, 1, -1)[live])
    arrays: dict[str, NDArray[np.float64]] = {}
    for kind, parts in pooled.items():
        entries = np.concatenate(parts)
        if entries.shape[0] == 0:
            raise ConfigError(f"{path}: no {kind} has an open block at the pooled dates")
        arrays[f"aggregate:{kind}:mean"] = entries.mean(axis=0)
        arrays[f"aggregate:{kind}:std"] = entries.std(axis=0)
    return arrays
