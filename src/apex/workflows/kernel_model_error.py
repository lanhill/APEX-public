"""The kernel model-error model ``kernel_rbf``.

A Gaussian-RBF residual model (:mod:`apex.algorithms.model_error.kernel`) per well (``inputs
= "well_blocks"`` or ``"well_block_means"``, the block features ``pg_lstm`` reads) or per
data type (``inputs = "state"``, the simulator's per-datum inputs), added to a simulator's
output by the effective simulator (:class:`~apex.simulation.model_error.ModelErrorSimulator`)
as ``g + r``. Its parameters ``eta`` (weights and scales) are the state variable
``kernel_params``, initialized after the iteration-0 forecast (``InitializedModel``).

References
----------
Luo, X. (2019). Ensemble-based kernel learning for a class of data assimilation problems
with imperfect forward simulators. PLOS ONE 14(7): e0219247.
https://doi.org/10.1371/journal.pone.0219247
Luo, X., Lorentzen, R. J., Bhakta, T. (2021). Accounting for model errors of rock physics
models in 4D seismic history matching problems: A perspective of machine learning. J. Pet.
Sci. Eng. 196, 107961. https://doi.org/10.1016/j.petrol.2020.107961

Departures from the papers: block inputs without the observed datum by default,
one model per well, an output scale per well and type (``pg_lstm``'s), the report time as
an input, and the options listed in the class docstring.
"""

import datetime as dt
import itertools
import json
import logging
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from apex.algorithms.model_error.control_aware import (
    ControlAwareTransform,
    bounded_shift,
    check_options,
    unbounded_value,
)
from apex.algorithms.model_error.kernel import (
    GroupInitialization,
    GroupInputs,
    InitOptions,
    ParameterLayout,
    group_residuals,
    initialize_group,
    median_locality,
    null_initialization,
)
from apex.core.case_state import CaseStateReaderFactory, CornerGeometryReader, WellsReader
from apex.core.errors import ConfigError, SimulationError
from apex.core.options import InputFile, Text, TextList
from apex.core.plugins import model_error_models
from apex.core.simulation import BlockStates, ModelInitialization, StepStates, WellVectorStates
from apex.domain.observations import DataKey, ObservationSet
from apex.domain.wells import STATIC, WellSchedule, feature_names
from apex.simulation.model_error import (
    INPUT_PREFIX,
    RESIDUAL_PREFIX,
    CaseFiles,
    ReaderDatedStates,
    well_features,
    well_schedules,
)
from apex.workflows.control_aware import DeckControlAware

__all__ = ["KernelRBFModel"]

logger = logging.getLogger(__name__)

Inputs = Literal["well_blocks", "well_block_means", "state"]
ShutWells = Literal["zero", "ignore"]
OutputScale = Literal["observed", "none"]
BlockWeights = Literal["kh", "equal"]
Placement = Literal["lhs", "linspace"]
#: How the kernel sums correct the simulated data.
Correction = Literal["additive", "control_aware"]

PRODUCER_DATA = ("WOPR", "WBHP", "WWCT")
INJECTOR_DATA = ("WBHP",)
#: Datatype prefix of the simulated-value inputs the iteration-0 forecast answers.
SIMULATED_PREFIX = "G:"
#: Codes of the input modes in the initialization arrays.
MODES: tuple[Inputs, ...] = ("well_blocks", "well_block_means", "state")
_STATIC_INDEX = {name: i for i, name in enumerate(STATIC)}


@dataclass(frozen=True)
class _Group:
    """One kernel model: a well's or a data type's."""

    name: str
    outputs: tuple[str, ...]
    layout: ParameterLayout
    start: int
    well: WellSchedule | None = None

    @property
    def rows(self) -> slice:
        return slice(self.start, self.start + self.layout.n_params)


@model_error_models.register("kernel_rbf")
class KernelRBFModel:
    """Gaussian-RBF kernel residual models: one per well, or one per data type.

    The residual of datum ``(w, k, tau)`` is ``u_{w,k} sum_i c_{i,k} K(x - x_i^cp; beta_i)``
    with ``K`` the papers' anisotropic Gaussian with its ``1/(2m)`` factor; ``eta``'s layout
    per model is ``[c (O x Ncp) | beta (m_alloc x Ncp)]``, the models in order (wells:
    producers then injectors; types: ``datatypes``'s order).

    Parameters
    ----------
    inputs
        ``"well_blocks"`` (default): ``pg_lstm``'s feature vector of the well at the datum's
        report time (every feature at every block the well perforates at any report time,
        0 where not perforated then); ``"well_block_means"`` (also the locality fallback):
        the features averaged over the blocks open at that time, weighted by
        ``block_weights``; ``"state"``: the simulator's per-datum input rows
        (``ModelErrorInputs``; analytic simulators), one model per type of ``datatypes``.
    n_centres
        ``Ncp`` per model.
    observed, simulated
        Append the observed datum (the papers' form) and the simulated value as inputs (off
        by default). Their centre coordinates are the mean over the ``neighbours`` nearest
        ensemble-mean data (paper 2's kNN), per output. ``observed`` is refused when the run
        holds data out (``[validation]``): the held-out data would be inputs of their own
        forecasts.
    time_input
        Append the normalized report index ``(tau + 1) / n_steps`` (well modes).
    lags
        Append the features of the ``lags`` previous report times (0 before the first).
    schedule_file, initial_schedule_file, report_steps, producers, injectors, producer_data,
    injector_data, phases
        The wells, as ``pg_lstm``'s (well modes).
    report_dates
        The ISO date of each report step (well modes; required): data are placed at their
        report time by these, and every run's own dates are checked against them.
    datatypes
        The data types modelled with ``inputs = "state"``.
    input_size
        The width of the simulator's input rows (``inputs = "state"``).
    centres
        ``"lhs"`` (default) or ``"linspace"`` (evenly spaced, one base input; paper 1's),
        over the pooled standardized range widened by 10 %; or ``centres_file``.
    centres_file
        An ``.npz`` of each model's raw base coordinates (``(Ncp, n_base)``, keyed by the
        well's name or the data type), in place of a placement.
    neighbours
        ``K`` of the data coordinates' kNN (paper 2's 10; paper 1's 20).
    centre_rule
        ``"knn"`` (default) or ``"above_and_smallest"`` (one base input: the ``neighbours``
        nearest above and the ``neighbours`` smallest below, as an original implementation
        chose them).
    anchor
        ``"member"`` (default, paper 2's form: an anchor from member ``j``'s own data,
        ``alpha = anchor_b``) or ``"random"`` (paper 1's form: an anchor from any member,
        ``alpha = max(exp(xi) K^T K, 1e-3)``).
    anchor_b
        ``b`` (paper 2's 0.01), positive.
    init_layout
        ``"interleaved"`` (default): the anchor's kernel pairs the scales with the centres
        as :func:`~apex.algorithms.model_error.kernel.interleaved` does, as an original
        implementation did; ``"consistent"``: the pairing the forecast uses.
    initial
        ``"anchor"`` (default) fits ``c0`` by the anchors; ``"prior"`` keeps the configured
        prior's draw of ``c`` (the analytic test).
    fix_beta
        Keep the scales at one shared draw, out of the state (only ``c`` is estimated).
    scales
        ``"per_axis"`` (default, the papers') or ``"per_centre"`` (one per centre).
    standardize
        Standardize each input by the ensemble-mean inputs' mean and standard deviation.
    output_scale
        ``"observed"`` (default): ``u = 0.9999 max d_obs`` per well and type (or type),
        ``pg_lstm``'s; ``"none"``: ``u = 1`` (the papers').
    locality_threshold, fallback
        When a well's median ``max_i K / mean_i K`` at the initialization is below the
        threshold (2), every well falls back to ``"well_block_means"`` (with ``fallback``;
        the allocated parameters keep their size, the unused scale rows stay 0).
    block_weights
        ``"kh"`` (default): ``sqrt(PERMX PERMY) DZ`` per block, the connection factor's
        ``k h`` (its log term left out); ``"equal"``.
    shut_wells
        ``"zero"`` (default) or ``"ignore"``, as ``pg_lstm``'s.
    mask
        Declare each model's data to the localization (``MaskingModel``): a well's
        parameters act on its own data, output ``k``'s weights on output ``k`` only.
    correction
        ``"additive"`` (default): ``r = u k``. ``"control_aware"``:
        the kernel sum ``k`` becomes the bounded shift ``r' = c tanh(k)`` of its type, and
        ``y`` is ``pg_lstm``'s control-aware correction of the run's ``g``
        (:class:`~apex.algorithms.model_error.control_aware.ControlAwareTransform`: the
        deck's history controls, the producers' states, shut wells, the reachability
        check, the oil rate following the water cut in the mask). Well inputs only, with
        ``output_scale = "none"`` and without ``observed``; on a deck simulator's runs.
    bound_scale_wopr, bound_scale_wwct, bound_scale_wbhp, bound_scale_wbhp_injector
        ``"control_aware"``: each type's bound ``c``, as ``pg_lstm``'s, with its defaults.
    floor_tolerance, target_tolerance, reach_sigmas
        ``"control_aware"``: as ``pg_lstm``'s, with its defaults.
    start_clip
        ``"control_aware"``: ``rho`` in ``(0, 1)``; the start fits each anchor's ``k =
        artanh(r' / c)`` with ``|r' / c|`` clipped to ``rho`` (0.99: ``|k| <= 2.65``), where
        ``r'`` reproduces the member's observation from its own ``g``.
    state_variable
        The state variable holding ``eta``.

    A model (or an output) with no datum the run assimilates (a well held out by
    ``[validation]``, a well shut at every assimilated time) starts at ``eta0 = 0`` (no
    residual) and stays there; composition says so before the run.
    """

    #: The residuals are tied to the history's report times (the time input, the dates):
    #: no forecasts past it.
    forecasts = False

    def __init__(
        self,
        inputs: Inputs = "well_blocks",
        n_centres: int = 200,
        observed: bool = False,
        simulated: bool = False,
        time_input: bool = True,
        lags: int = 0,
        schedule_file: InputFile | None = None,
        report_steps: Sequence[int] = (),
        producers: TextList = (),
        injectors: TextList = (),
        producer_data: TextList = PRODUCER_DATA,
        injector_data: TextList = INJECTOR_DATA,
        phases: TextList = ("oil", "water"),
        initial_schedule_file: InputFile | None = None,
        report_dates: TextList = (),
        datatypes: TextList = (),
        input_size: int = 0,
        centres: Placement = "lhs",
        centres_file: InputFile | None = None,
        neighbours: int = 10,
        centre_rule: Literal["knn", "above_and_smallest"] = "knn",
        anchor: Literal["member", "random"] = "member",
        anchor_b: float = 0.01,
        init_layout: Literal["interleaved", "consistent"] = "interleaved",
        initial: Literal["anchor", "prior"] = "anchor",
        fix_beta: bool = False,
        scales: Literal["per_axis", "per_centre"] = "per_axis",
        standardize: bool = True,
        output_scale: OutputScale = "observed",
        locality_threshold: float = 2.0,
        fallback: bool = True,
        block_weights: BlockWeights = "kh",
        shut_wells: ShutWells = "zero",
        mask: bool = True,
        state_variable: Text = "kernel_params",
        correction: Correction = "additive",
        bound_scale_wopr: float = math.log(2.0),
        bound_scale_wwct: float = math.log(2.0),
        bound_scale_wbhp: float = 0.05,
        bound_scale_wbhp_injector: float | None = None,
        floor_tolerance: float = 1e-3,
        target_tolerance: float = 1e-3,
        reach_sigmas: float = 3.0,
        start_clip: float = 0.99,
    ) -> None:
        _choice("inputs", inputs, MODES)
        _choice("shut_wells", shut_wells, ("zero", "ignore"))
        _choice("output_scale", output_scale, ("observed", "none"))
        _choice("block_weights", block_weights, ("kh", "equal"))
        _choice("centres", centres, ("lhs", "linspace"))
        _choice("centre_rule", centre_rule, ("knn", "above_and_smallest"))
        _choice("anchor", anchor, ("member", "random"))
        _choice("init_layout", init_layout, ("interleaved", "consistent"))
        _choice("initial", initial, ("anchor", "prior"))
        _choice("scales", scales, ("per_axis", "per_centre"))
        _choice("correction", correction, ("additive", "control_aware"))
        self.correction: Correction = correction
        self._deck_control: DeckControlAware | None = None
        self.start_clip = float(start_clip)
        if correction == "additive":
            if bound_scale_wbhp_injector is not None:
                raise ValueError(
                    "kernel_rbf: bound_scale_wbhp_injector bounds control_aware's injector BHP "
                    "shift; it has no effect with correction = 'additive'"
                )
        else:
            if inputs == "state":
                raise ValueError(
                    "kernel_rbf: correction = 'control_aware' corrects well data: give "
                    "inputs = 'well_blocks' or 'well_block_means'"
                )
            if output_scale != "none":
                raise ValueError(
                    "kernel_rbf: correction = 'control_aware' bounds each shift by its "
                    "bound_scale_*, not by u: set output_scale = 'none'"
                )
            if observed:
                raise ValueError(
                    "kernel_rbf: correction = 'control_aware' evaluates the kernel at every "
                    "report time (the oil rate follows the water cut's shift), where no "
                    "observation may be: observed = true is refused"
                )
            if not 0 < self.start_clip < 1:
                raise ValueError(f"kernel_rbf: start_clip must be in (0, 1), got {start_clip}")
        if int(n_centres) < 1 or int(lags) < 0 or int(neighbours) < 1:
            raise ValueError("kernel_rbf: n_centres and neighbours must be >= 1, lags >= 0")
        if not anchor_b > 0 or locality_threshold < 0:
            # b > 0: an anchor whose kernel vector underflows to 0 would give 0/0.
            raise ValueError("kernel_rbf: anchor_b must be > 0 and locality_threshold >= 0")
        self.state_variable = str(state_variable)
        self.inputs: Inputs = inputs
        self.mode: Inputs = inputs  # the mode in use (the locality fallback may change it)
        self.n_centres = int(n_centres)
        self.observed, self.simulated = bool(observed), bool(simulated)
        self.time_input = bool(time_input) and inputs != "state"
        self.lags = int(lags)
        self.options = InitOptions(
            n_centres=self.n_centres,
            scales=scales,
            fix_beta=bool(fix_beta),
            anchor=anchor,
            anchor_b=float(anchor_b),
            init_layout=init_layout,
            placement=centres,
            centre_rule=centre_rule,
            neighbours=int(neighbours),
            standardize=bool(standardize),
            initial=initial,
        )
        self.output_scale: OutputScale = output_scale
        self.locality_threshold = float(locality_threshold)
        self.fallback = bool(fallback)
        self.block_weights: BlockWeights = block_weights
        self.shut_wells: ShutWells = shut_wells
        self.mask = bool(mask)
        self.case_state_reader: CaseStateReaderFactory | None = None
        self.initialization_file: Path | None = None
        self._given_centres: dict[str, NDArray[np.float64]] = {}
        if centres_file is not None:
            with np.load(Path(centres_file), allow_pickle=False) as stored:
                self._given_centres = {k: np.asarray(stored[k], np.float64) for k in stored}
        self.phases = tuple(str(p).lower() for p in phases)
        feature_names(self.phases)  # validates the phases
        self.n_features = len(feature_names(self.phases))
        self._scales: dict[tuple[str, str], float] = {}
        self._observed: dict[DataKey, float] = {}
        self._init: list[GroupInitialization] | None = None
        self.groups: list[_Group] = []
        if inputs == "state":
            if not datatypes or int(input_size) < 1:
                raise ValueError("kernel_rbf: inputs = 'state' needs datatypes and input_size")
            if self.lags:
                raise ValueError("kernel_rbf: lags apply to the well inputs only")
            self.input_size = int(input_size)
            self.report_steps: tuple[int, ...] = ()
            self.report_dates: tuple[str, ...] = ()
            self.wells: list[WellSchedule] = []
            self.well_specs: list[tuple[str, str, tuple[str, ...]]] = []
            self._size_groups([(str(t), (str(t),), None) for t in datatypes])
            return
        if not producers and not injectors:
            raise ValueError("kernel_rbf: the well inputs need at least one producer or injector")
        steps = [int(s) for s in report_steps]
        if not steps or min(steps) < 1 or steps != sorted(set(steps)):
            raise ValueError(f"report_steps must be increasing positive steps, got {steps}")
        self.report_steps = tuple(steps)
        self.report_dates = _report_dates(report_dates, len(steps))
        if not self.report_dates:
            raise ValueError("kernel_rbf: the well inputs need report_dates, one per report step")
        if schedule_file is None:
            raise ValueError("kernel_rbf: the well inputs need schedule_file")
        self.input_size = 0
        self.well_specs = [(w, "producer", tuple(producer_data)) for w in producers] + [
            (w, "injector", tuple(injector_data)) for w in injectors
        ]
        files = [Path(schedule_file)]
        if initial_schedule_file is not None:
            files.insert(0, Path(initial_schedule_file))
        self.wells = well_schedules(files, steps, self.well_specs)
        self._size_groups(
            [(w.name, w.outputs, w) for w in self.wells],
        )
        if correction == "control_aware":
            scales_c = {
                "WOPR": float(bound_scale_wopr),
                "WWCT": float(bound_scale_wwct),
                "WBHP": float(bound_scale_wbhp),
            }
            check_options(
                "kernel_rbf", self.well_specs, scales_c, floor_tolerance, target_tolerance,
                reach_sigmas,
            )  # fmt: skip
            if bound_scale_wbhp_injector is not None:
                check_options("kernel_rbf", [], {"WBHP_injector": float(bound_scale_wbhp_injector)},
                              floor_tolerance, target_tolerance, reach_sigmas)  # fmt: skip
            transform = ControlAwareTransform(
                "kernel_rbf",
                self.wells,
                scales_c,
                bound_scale_wbhp_injector,
                floor_tolerance,
                target_tolerance,
                reach_sigmas,
                self.report_dates,
            )
            self._deck_control = DeckControlAware(transform, self.report_steps, files)

    # ------------------------------------------------------------------ layout

    @property
    def n_data_coordinates(self) -> int:
        """``q``: the observed and simulated inputs."""
        return int(self.observed) + int(self.simulated)

    def _base_width(self, mode: Inputs, well: WellSchedule | None) -> int:
        """Return the base (non-data) input width of a model in ``mode``."""
        if mode == "state":
            return self.input_size
        assert well is not None
        per_time = self.n_features * (len(well.blocks) if mode == "well_blocks" else 1)
        return per_time * (1 + self.lags) + int(self.time_input)

    def _size_groups(
        self, specs: Sequence[tuple[str, tuple[str, ...], WellSchedule | None]]
    ) -> None:
        start = 0
        groups = []
        for name, outputs, well in specs:
            width = self._base_width(self.inputs, well) + self.n_data_coordinates
            layout = ParameterLayout(
                self.n_centres, len(outputs), width, self.options.scales, self.options.fix_beta
            )
            groups.append(_Group(name, tuple(outputs), layout, start, well))
            start += layout.n_params
        self.groups = groups

    @property
    def n_params(self) -> int:
        """Rows of ``eta``: every model's ``O Ncp`` weights and its scales."""
        return sum(g.layout.n_params for g in self.groups)

    @property
    def needs_well_layout(self) -> bool:
        """The wells come from ``schedule_file`` (never from the simulator's layout)."""
        return False

    @property
    def summary_vectors(self) -> list[tuple[str, str]]:
        """Every well's ``WBHP`` (``PRESS_DIFF``), and its outputs with ``simulated``.

        With ``"control_aware"`` also every producer's ``WOPR`` and ``WWCT``, the base ``g``.
        """
        vectors = [("WBHP", w.name) for w in self.wells]
        if self.simulated:
            vectors += [(o, w.name) for w in self.wells for o in w.outputs if o != "WBHP"]
        if self._deck_control is not None:
            vectors += [v for v in self._deck_control.summary_vectors if v not in vectors]
        return vectors

    # ------------------------------------------------------------------ control-aware

    @property
    def control_aware(self) -> bool:
        """Whether the correction is ``"control_aware"``."""
        return self._deck_control is not None

    @property
    def needs_case_summary(self) -> bool:
        """Whether the residuals read the run's summary vectors (a deck run's, not a proxy's)."""
        return self.control_aware

    def _deck(self) -> DeckControlAware:
        assert self._deck_control is not None  # control_aware
        return self._deck_control

    def check_simulator(self, name: str, options: dict[str, object]) -> None:
        """Read the deck's history controls for ``"control_aware"`` (nothing otherwise).

        Raises
        ------
        ValueError
            As :meth:`~apex.workflows.control_aware.DeckControlAware.check_simulator`.
        """
        if self._deck_control is not None:
            self._deck_control.check_simulator(name, options)

    def use_history_settings(self, unit_system: str, history_control: Sequence[str]) -> None:
        """Read each producer's target and floor from the schedule (``"control_aware"``)."""
        self._deck().use_history_settings(unit_system, history_control)

    def use_case_state_reader(self, reader: CaseStateReaderFactory) -> None:
        """Read each case through the simulator's case-state reader."""
        self.case_state_reader = reader

    # ------------------------------------------------------------------ observations

    def _group_of(self, key: DataKey) -> tuple[int, int] | None:
        """Return ``(group, output)`` of a data key the models cover, else ``None``."""
        datatype = key.datatype.removeprefix(RESIDUAL_PREFIX)
        if self.inputs == "state":
            for g, group in enumerate(self.groups):
                if datatype == group.name:
                    return g, 0
            return None
        if key.index is not None:
            return None
        output, _, name = datatype.partition(":")
        for g, group in enumerate(self.groups):
            if group.name == name and output in group.outputs:
                return g, group.outputs.index(output)
        return None

    def fit(self, observations: ObservationSet) -> None:
        """Keep the observations and set each output's scale (``output_scale``).

        Raises
        ------
        ValueError
            If an output has no observation, or its scale is not positive.
        """
        self._observed = {
            k: float(v) for k, v in zip(observations.keys, observations.values, strict=True)
        }
        # Over every observation, held-out data included, as pg_lstm's u: the scale only
        # bounds the residual's range. One pass over the keys.
        by_output: dict[tuple[int, int], list[float]] = {}
        for key, value in self._observed.items():
            found = self._group_of(key)
            if found is not None:
                by_output.setdefault(found, []).append(value)
        scales: dict[tuple[str, str], float] = {}
        for g, group in enumerate(self.groups):
            for k, output in enumerate(group.outputs):
                values = by_output.get((g, k), [])
                if not values:
                    raise ValueError(f"kernel_rbf: no observation of {output} ({group.name})")
                scale = 1.0 if self.output_scale == "none" else 0.9999 * max(values)
                if scale <= 0:
                    raise ValueError(
                        f"kernel_rbf: {output} ({group.name})'s observations are never positive, "
                        "so its scale 0.9999 max(d_obs) is not; set output_scale = 'none'"
                    )
                scales[(group.name, output)] = scale
        self._scales = scales
        if self._deck_control is not None:
            self._deck_control.transform.check_reachable(observations)

    def residual_keys(self, keys: Sequence[DataKey]) -> list[DataKey]:
        """Return the residual key ``MEC:<type>`` of each key a model covers."""
        return [
            DataKey(k.time, RESIDUAL_PREFIX + k.datatype, k.index)
            for k in keys
            if self._group_of(k) is not None and not k.datatype.startswith(RESIDUAL_PREFIX)
        ]

    # ------------------------------------------------------------------ masks

    @property
    def masks_parameters(self) -> bool:
        """Whether the run's localization takes :meth:`parameter_mask` (``mask``)."""
        return self.mask

    def parameter_mask(self, keys: Sequence[DataKey]) -> NDArray[np.bool_]:
        """Return which data each parameter can affect, ``(n_params, len(keys))``.

        A model's parameters act on its own data only; output ``k``'s weights on output
        ``k``'s data only (with ``"control_aware"`` a producer's ``WOPR`` also on its
        ``WWCT``'s weights), the scales on every output of the model. Exact up to zeros
        (shut-in times, dropped axes, outputs a producer's state leaves as simulated), which
        the mask may keep true.
        """
        mask = np.zeros((self.n_params, len(keys)), dtype=bool)
        for i, key in enumerate(keys):
            found = self._group_of(key)
            if found is None:
                continue
            g, k = found
            group = self.groups[g]
            n_cp = group.layout.n_centres
            heads = [k]
            if self._deck_control is not None and group.well is not None:
                # Revision 3: the oil rate follows the corrected water cut, so a WOPR
                # datum is also the water cut's weights' (ControlAwareTransform.drivers).
                heads = [
                    group.outputs.index(o)
                    for o in self._deck_control.transform.drivers(group.well, group.outputs[k])
                ]
            for head in heads:
                mask[group.start + head * n_cp : group.start + (head + 1) * n_cp, i] = True
            mask[group.start + group.layout.n_weights : group.rows.stop, i] = True
        return mask

    # ------------------------------------------------------------------ initialization

    @property
    def initializes(self) -> bool:
        """Always: the centres, standardization and ``eta0`` come from iteration 0."""
        return True

    def initialization_keys(self, keys: Sequence[DataKey]) -> list[DataKey]:
        """Return the inputs the iteration-0 forecast answers.

        Well modes: each well's raw block features ``MEC:X<j>:<well>`` at every report date
        (and with ``simulated`` its outputs ``MEC:G:<type>:<well>``; with ``"control_aware"``
        the base ``g`` of every well, ``MEC:G:<type>:<well>``); ``"state"``: each
        covered datum's input row ``MEC:X<j>:<type>`` at the datum's time and index.
        """
        found: list[DataKey] = []
        if self.inputs == "state":
            for key in keys:
                hit = self._group_of(key)
                if hit is None or key.datatype.startswith(RESIDUAL_PREFIX):
                    continue
                found += [
                    DataKey(
                        key.time, f"{RESIDUAL_PREFIX}{INPUT_PREFIX}{j}:{key.datatype}", key.index
                    )
                    for j in range(self.input_size)
                ]
            return found
        for well in self.wells:
            width = self.n_features * len(well.blocks)
            for date in self.report_dates:
                found += [
                    DataKey(date, f"{RESIDUAL_PREFIX}{INPUT_PREFIX}{j}:{well.name}")
                    for j in range(width)
                ]
                if self.simulated and not self.control_aware:
                    found += [
                        DataKey(date, f"{RESIDUAL_PREFIX}{SIMULATED_PREFIX}{o}:{well.name}")
                        for o in well.outputs
                    ]
                if self.control_aware:
                    # The base g of the transforms (a superset of simulated's outputs).
                    found += [
                        DataKey(date, f"{RESIDUAL_PREFIX}{SIMULATED_PREFIX}{t}:{name}")
                        for t, name in self._deck().transform.base_keys
                        if name == well.name
                    ]
        return found

    def _time(self, key: DataKey) -> int:
        try:
            return self.report_dates.index(key.time[:10])
        except ValueError:
            raise SimulationError(
                f"kernel_rbf: {key} is not at one of the report dates {list(self.report_dates)}"
            ) from None

    def _shut(self, group: _Group, output: str, t: int) -> bool:
        """Whether the residual is 0 there: a shut well's rate (``shut_wells = "zero"``)."""
        return (
            group.well is not None
            and self.shut_wells == "zero"
            and output != "WBHP"
            and not bool(group.well.open[t])
        )

    def _block_inputs(
        self, well: WellSchedule, features: NDArray[np.float64], mode: Inputs
    ) -> NDArray[np.float64]:
        """Return the per-time base inputs ``(n_steps, width)`` from the block features.

        ``features`` is ``pg_lstm``'s ``(n_steps, n_features * n_blocks)``, feature-major.
        """
        n_steps = len(self.report_steps)
        if mode == "well_blocks":
            base = features
        else:
            blocks = features.reshape(n_steps, self.n_features, len(well.blocks))
            if self.block_weights == "kh":
                dz = blocks[:, _STATIC_INDEX["DZ"]]
                kx, ky = blocks[:, _STATIC_INDEX["PERMX"]], blocks[:, _STATIC_INDEX["PERMY"]]
                weights = np.sqrt(np.clip(kx * ky, 0.0, None)) * dz
            else:
                weights = np.ones((n_steps, len(well.blocks)))
            weights = np.where(well.perforated, weights, 0.0)
            total = weights.sum(axis=1, keepdims=True)
            # A time whose open blocks all have zero kh (or none open) averages equally.
            equal = np.where(well.perforated, 1.0, 0.0)
            weights = np.where(total > 0, weights, equal)
            total = weights.sum(axis=1, keepdims=True)
            base = np.einsum("tfb,tb->tf", blocks, weights / np.where(total > 0, total, 1.0))
        parts = [base]
        for lag in range(1, self.lags + 1):
            shifted = np.zeros_like(base)
            shifted[lag:] = base[:-lag]
            parts.append(shifted)
        if self.time_input:
            parts.append((np.arange(n_steps, dtype=np.float64)[:, None] + 1) / n_steps)
        return np.concatenate(parts, axis=1)

    def _datum_inputs(
        self,
        g: int,
        datums: Sequence[DataKey],
        base: NDArray[np.float64],
        simulated: Sequence[float] | NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Return the raw inputs ``(n, m_in)`` of ``datums`` from their base rows ``(n, b)``."""
        extra = []
        if self.simulated:
            extra.append(np.asarray(simulated, dtype=np.float64)[:, None])
        if self.observed:
            try:
                extra.append(np.array([[self._observed[_data_key(k)]] for k in datums]))
            except KeyError as error:
                raise SimulationError(
                    f"kernel_rbf: observed = true needs an observation at {error}"
                ) from None
        return np.concatenate([base, *extra], axis=1) if extra else base

    def initialize(
        self,
        observations: ObservationSet,
        assimilated: Sequence[DataKey],
        simulated: NDArray[np.float64],
        inputs: NDArray[np.float64],
        prior: NDArray[np.float64],
        rng: np.random.Generator,
        member_ids: Sequence[int] = (),
    ) -> ModelInitialization:
        """Initialize every model from the iteration-0 forecast.

        Each model's data are the assimilated keys it covers; anchors are those the shut-well
        rule keeps. A model with none starts at ``eta0 = 0``, an output with no anchor at
        ``c0 = 0`` (recorded, and logged as a warning). With well inputs, the locality check
        runs once, and a failing well makes every well fall back to ``"well_block_means"``
        (``fallback``).

        Raises
        ------
        ValueError
            If an input is not finite (naming the member and the input).
        """
        ids = list(member_ids) or list(range(simulated.shape[1]))
        n_ok = simulated.shape[1]
        rows = {k: i for i, k in enumerate(observations.keys)}
        held = set(assimilated)
        context = _Context(self, observations, simulated, inputs)
        start: tuple[dict[DataKey, NDArray[np.float64]], dict[DataKey, NDArray[np.bool_]]] = (
            {},
            {},
        )
        if self.control_aware:
            covered = [k for k in observations.keys if k in held and self._group_of(k)]
            start = self._start_targets(context, covered)
        modes: list[Inputs] = [self.inputs]
        if self.inputs == "well_blocks" and self.fallback:
            modes.append("well_block_means")
        record: dict[str, object] = {"inputs": self.inputs}
        for attempt, mode in enumerate(modes):
            groups_init: list[GroupInitialization] = []
            locality: dict[str, float] = {}
            for g, group in enumerate(self.groups):
                datums = [
                    k for k in observations.keys
                    if k in held and (found := self._group_of(k)) is not None and found[0] == g
                ]  # fmt: skip
                if not datums:
                    groups_init.append(null_initialization(group.layout, n_ok))
                    continue
                outputs = np.array([self._group_of(k)[1] for k in datums], dtype=np.int64)  # type: ignore[index]
                x = context.inputs(g, datums, mode)  # (n_d, m_in, N)
                bad = np.argwhere(~np.isfinite(x))
                if bad.size:
                    d, axis, j = (int(v) for v in bad[0])
                    raise ValueError(
                        f"kernel_rbf: {group.name}'s input {self._axis_name(group, mode, axis)} "
                        f"at {datums[d]} is not finite in member {ids[j]} (of {len(bad)} values)"
                    )
                eligible: NDArray[np.bool_]
                if self.control_aware:
                    # Revision 3: each member's k reproducing its observation from its own
                    # g, per (datum, member); no target where none reaches it or none acts.
                    targets = np.array([start[0][k] for k in datums])
                    eligible = np.isfinite(targets)
                    targets = np.where(eligible, targets, 0.0)
                else:
                    g_rows = simulated[[rows[k] for k in datums]]
                    scale = np.array(
                        [self._scales[(group.name, group.outputs[k])] for k in outputs]
                    )
                    observed = np.array([self._observed[k] for k in datums])
                    targets = (observed[:, None] - g_rows) / scale[:, None]
                    eligible = np.array(
                        [
                            not self._shut(group, group.outputs[o], self._time(k))
                            if group.well is not None else True
                            for k, o in zip(datums, outputs, strict=True)
                        ]
                    )  # fmt: skip
                init = initialize_group(
                    GroupInputs(
                        inputs=x,
                        outputs=outputs,
                        targets=targets,
                        eligible=eligible,
                        layout=group.layout,
                        n_data_coordinates=self.n_data_coordinates,
                        centres=self._given_centres.get(group.name),
                        prior=np.ascontiguousarray(prior[group.rows]),
                    ),
                    self.options,
                    rng,
                )
                groups_init.append(init)
                locality[group.name] = median_locality(init.locality)
            failing = sorted(n for n, v in locality.items() if not v >= self.locality_threshold)
            record["inactive"] = sorted(
                group.name for group, init in zip(self.groups, groups_init, strict=True)
                if init.axes.size == 0
            )  # fmt: skip
            record["unanchored"] = {
                group.name: [group.outputs[k] for k in init.unanchored]
                for group, init in zip(self.groups, groups_init, strict=True)
                if init.unanchored and init.axes.size
            }
            record[f"locality_{mode}"] = locality
            if mode != "state":
                record[f"locality_failing_{mode}"] = failing
            if mode == "state" or not failing or attempt == len(modes) - 1:
                break
        self.mode = mode
        record["mode"] = mode
        record["fallback"] = mode != self.inputs
        self._init = groups_init
        parameters = np.zeros((self.n_params, n_ok))
        for group, init in zip(self.groups, groups_init, strict=True):
            parameters[group.rows] = init.eta
        for message in self.inactive_messages(record):
            logger.warning(message, extra={"event": "kernel_rbf_inactive"})
        if self.control_aware and self.options.initial == "anchor":
            record["start_clip"] = self._clip_record(groups_init, start)
        record["axes_kept"] = {
            group.name: int(init.axes.size)
            for group, init in zip(self.groups, groups_init, strict=True)
        }
        return ModelInitialization(np.ascontiguousarray(parameters), self._arrays(), record)

    def _start_targets(
        self, context: "_Context", covered: Sequence[DataKey]
    ) -> tuple[dict[DataKey, NDArray[np.float64]], dict[DataKey, NDArray[np.bool_]]]:
        """Return each covered datum's start ``k`` per member, and where it was clipped.

        The shift ``r'`` with which the control-aware correction of the
        member's own ``g`` gives the observation
        (:meth:`~apex.algorithms.model_error.control_aware.ControlAwareTransform.shifts_reproducing`),
        then ``k = artanh(r' / c)`` with ``|r' / c|`` clipped to ``start_clip``. Both are
        ``(N,)`` per datum; ``k`` is NaN where no shift reaches the observation or none acts
        (a shut producer's rates, the oil rate on its target, the BHP at the floor).

        The oil rate's target at the floor is its share of the liquid room at the water cut
        the member's start reaches: where the water cut's own target was clipped, that is
        not the observed one, so the oil rate's is taken at the clipped water cut's value
        (a second inversion, with the observed water cuts replaced by those reached).
        """
        transform = self._deck().transform
        n_steps = len(self.report_dates)
        observed: dict[str, NDArray[np.float64]] = {}
        by_type: dict[str, list[tuple[DataKey, int]]] = {}
        for key in covered:
            series = observed.setdefault(key.datatype, np.full(n_steps, np.nan))
            series[self._time(key)] = self._observed[key]
            by_type.setdefault(key.datatype, []).append((key, self._time(key)))
        wells = {w.name: w for w in self.wells}
        n_ok = context.values.shape[1]
        values = {key: np.full(n_ok, np.nan) for key in covered}
        clipped = {key: np.zeros(n_ok, dtype=bool) for key in covered}
        for j in range(n_ok):
            g = context.base(j)
            shifts = transform.shifts_reproducing(g, observed)
            starts: dict[str, tuple[NDArray[np.float64], NDArray[np.bool_]]] = {}
            for datatype in observed:
                output, _, name = datatype.partition(":")
                scale = transform.bound_scale(wells[name], output)
                starts[datatype] = unbounded_value(shifts[datatype], scale, self.start_clip)
            reached = self._reached_water_cuts(transform, g, observed, starts, wells, label=j)
            if reached is not None:
                again = transform.shifts_reproducing(g, reached)
                for datatype in observed:
                    output, _, name = datatype.partition(":")
                    if output == "WOPR":
                        scale = transform.bound_scale(wells[name], output)
                        starts[datatype] = unbounded_value(again[datatype], scale, self.start_clip)
            for datatype, (k, cut) in starts.items():
                for key, t in by_type[datatype]:
                    values[key][j], clipped[key][j] = k[t], cut[t]
        return values, clipped

    def _reached_water_cuts(
        self,
        transform: ControlAwareTransform,
        g: Mapping[str, NDArray[np.float64]],
        observed: Mapping[str, NDArray[np.float64]],
        starts: Mapping[str, tuple[NDArray[np.float64], NDArray[np.bool_]]],
        wells: Mapping[str, WellSchedule],
        label: int,
    ) -> dict[str, NDArray[np.float64]] | None:
        """Return ``observed`` with each clipped water-cut target replaced by the value reached.

        ``None`` where no water-cut target was clipped (the first inversion stands). The
        value reached is the forward correction of ``g`` by the clipped shift
        ``c tanh(k)`` (:meth:`ControlAwareTransform.residuals`).
        """
        wct_shifts: dict[str, NDArray[np.float64]] = {}
        any_cut = False
        for datatype, (k, cut) in starts.items():
            output, _, name = datatype.partition(":")
            if output != "WWCT":
                continue
            any_cut = any_cut or bool(np.any(cut))
            wct_shifts[datatype] = np.where(
                np.isfinite(k), bounded_shift(k, transform.bound_scale(wells[name], output)), 0.0
            )
        if not any_cut:
            return None
        residuals = transform.residuals(g, wct_shifts, f"member {label}")
        reached = dict(observed)
        for datatype, shift in wct_shifts.items():
            y = observed[datatype]
            reached[datatype] = np.where(
                np.isfinite(y) & (shift != 0.0), g[datatype] + residuals[datatype], y
            )
        return reached

    def _clip_record(
        self,
        groups_init: Sequence[GroupInitialization],
        start: tuple[Mapping[DataKey, NDArray[np.float64]], Mapping[DataKey, NDArray[np.bool_]]],
    ) -> dict[str, dict[str, int]]:
        """Return per data type how many anchors (and targets) the start clipped (rev. 3).

        ``anchors``: the (output, member) anchors drawn; ``anchors_clipped``: those whose
        target was clipped to ``start_clip``; ``members_unanchored``: members of an anchored
        output with no target of their own (their ``c0 = 0``; a wholly unanchored output is
        in the record's ``unanchored``); ``targets`` and ``targets_clipped``: every
        (datum, member) pair with a target. Logged, and kept in the initialization record.
        """
        values, clipped = start
        counts: dict[str, dict[str, int]] = {}
        fields = ("anchors", "anchors_clipped", "members_unanchored", "targets", "targets_clipped")
        # The covered keys in the observations' order: each group's datums, as initialize's.
        covered = list(values)
        for g, (group, init) in enumerate(zip(self.groups, groups_init, strict=True)):
            datums = [k for k in covered if (found := self._group_of(k)) and found[0] == g]
            for key in datums:
                entry = counts.setdefault(key.datatype.partition(":")[0], dict.fromkeys(fields, 0))
                entry["targets"] += int(np.count_nonzero(np.isfinite(values[key])))
                entry["targets_clipped"] += int(np.count_nonzero(clipped[key]))
            if not datums or init.anchors.size == 0:
                continue
            for k_out, output in enumerate(group.outputs):
                entry = counts.setdefault(output, dict.fromkeys(fields, 0))
                if k_out in init.unanchored:
                    continue  # counted by the record's "unanchored"
                for datum, source in init.anchors[k_out]:
                    if datum < 0:
                        entry["members_unanchored"] += 1
                        continue
                    entry["anchors"] += 1
                    entry["anchors_clipped"] += int(clipped[datums[datum]][source])
        for output, entry in sorted(counts.items()):
            logger.info(
                "kernel_rbf control_aware start: %s: %d of %d anchors clipped to start_clip = %g, "
                "%d members without an anchor (c0 = 0) (%d of %d targets)",
                output,
                entry["anchors_clipped"],
                entry["anchors"],
                self.start_clip,
                entry["members_unanchored"],
                entry["targets_clipped"],
                entry["targets"],
                extra={"event": "kernel_rbf_start_clip"},
            )
        return counts

    @staticmethod
    def inactive_messages(record: Mapping[str, object]) -> list[str]:
        """Return the warnings of an initialization record's inactive models and outputs."""
        messages = [
            f"kernel_rbf: {name} has no datum the run assimilates; its parameters stay 0 "
            "(no residual)"
            for name in record.get("inactive", ())  # type: ignore[attr-defined]
        ]
        unanchored: Mapping[str, Sequence[str]] = record.get("unanchored", {})  # type: ignore[assignment]
        messages += [
            f"kernel_rbf: {name}'s {', '.join(outputs)} have no assimilated datum to anchor on "
            "(held out, or the well shut; with control_aware also where no shift reaches its "
            "observations, or none acts there); their weights stay 0 (no residual)"
            for name, outputs in unanchored.items()
        ]
        return messages

    def _axis_name(self, group: _Group, mode: Inputs, axis: int) -> str:
        """Return a readable name of a model's raw input axis (for messages)."""
        if mode == "state":
            return (
                f"x{axis}"
                if axis < self.input_size
                else ("simulated", "observed")[
                    axis - self.input_size - (0 if self.simulated else 1)
                ]
            )
        assert group.well is not None
        names = feature_names(self.phases)
        blocks = len(group.well.blocks) if mode == "well_blocks" else 1
        per_time = len(names) * blocks
        lag, j = divmod(axis, per_time)
        if lag <= self.lags:
            feature, b = divmod(j, blocks)
            where = f" at block {group.well.blocks[b]}" if mode == "well_blocks" else ""
            return f"{names[feature]}{where}" + (f" (lag {lag})" if lag else "")
        rest = axis - per_time * (1 + self.lags)
        extra = [n for n, on in (("time", self.time_input), ("simulated", self.simulated),
                                 ("observed", self.observed)) if on]  # fmt: skip
        return extra[rest] if rest < len(extra) else f"axis {axis}"

    def check_split(self, assimilated: Sequence[DataKey], held_out: bool) -> list[str]:
        """Check the model against the run's data roles before any run (composition).

        Returns the warnings of the models and outputs that will have no residual: no
        assimilated datum (held out by ``[validation]``), or no datum to anchor on (a well
        shut at every assimilated time under ``shut_wells = "zero"``).

        Raises
        ------
        ValueError
            With ``observed = true`` and held-out data: their observed values would be
            inputs of their own forecasts, which score them.
        """
        if self.observed and held_out:
            raise ValueError(
                "kernel_rbf: observed = true makes each datum's observation an input of its own "
                "forecast, so the [validation] data held out would score forecasts made from "
                "them; set observed = false or hold out no data"
            )
        counts: dict[tuple[int, int], int] = {}
        for key in assimilated:
            found = self._group_of(key)
            if found is None:
                continue
            group = self.groups[found[0]]
            output = group.outputs[found[1]]
            eligible = group.well is None or not self._shut(group, output, self._time(key))
            counts[found] = counts.get(found, 0) + int(eligible)
        inactive = [
            group.name
            for g, group in enumerate(self.groups)
            if not any((g, k) in counts for k in range(len(group.outputs)))
        ]
        unanchored = {
            group.name: [o for k, o in enumerate(group.outputs) if not counts.get((g, k))]
            for g, group in enumerate(self.groups)
            if group.name not in inactive
        }
        return self.inactive_messages(
            {"inactive": inactive, "unanchored": {n: o for n, o in unanchored.items() if o}}
        )

    def _arrays(self) -> dict[str, NDArray[np.generic]]:
        assert self._init is not None
        arrays: dict[str, NDArray[np.generic]] = {"mode": np.array(MODES.index(self.mode))}
        for i, init in enumerate(self._init):
            arrays[f"{i}:axes"] = init.axes
            arrays[f"{i}:mean"] = init.mean
            arrays[f"{i}:scale"] = init.scale
            arrays[f"{i}:centres"] = init.centres
            arrays[f"{i}:sigma"] = init.sigma
            if init.beta is not None:
                arrays[f"{i}:beta"] = init.beta
        return arrays

    def use_initialization(self, arrays: Mapping[str, NDArray[np.generic]]) -> None:
        """Install the initialization's arrays (from :meth:`initialize` or the run's file)."""
        mode = MODES[int(np.asarray(arrays["mode"]))]
        groups = []
        for i in range(len(self.groups)):
            beta = arrays.get(f"{i}:beta")
            groups.append(
                GroupInitialization(
                    axes=np.asarray(arrays[f"{i}:axes"], dtype=np.int64),
                    mean=np.asarray(arrays[f"{i}:mean"], dtype=np.float64),
                    scale=np.asarray(arrays[f"{i}:scale"], dtype=np.float64),
                    centres=np.asarray(arrays[f"{i}:centres"], dtype=np.float64),
                    eta=np.zeros((0, 0)),
                    beta=None if beta is None else np.asarray(beta, dtype=np.float64),
                    sigma=np.asarray(arrays[f"{i}:sigma"], dtype=np.float64),
                    locality=np.zeros((0, 0)),
                )
            )
        self.mode = mode
        self._init = groups

    @property
    def initialized(self) -> bool:
        """Whether the initialization is installed."""
        return self._init is not None

    def _ensure_initialization(self) -> bool:
        """Install the run's file when there is one; return whether installed."""
        if self._init is None and self.initialization_file is not None:
            path = Path(self.initialization_file)
            if path.is_file():
                with np.load(path, allow_pickle=False) as stored:
                    self.use_initialization({k: np.array(stored[k]) for k in stored.files})
        return self._init is not None

    def _group_kernel(
        self, g: int, datums: Sequence[DataKey], x: NDArray[np.float64], theta: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Return the kernel sums ``k`` ``(n,)`` of one member at a model's ``datums``."""
        group = self.groups[g]
        eta = theta[group.rows]
        if self._init is None:
            if np.any(eta != 0):
                raise SimulationError(
                    "kernel_rbf: the model is not initialized (no model_error_initialization.npz"
                    " in the run), and its parameters are not 0"
                )
            return np.zeros(len(datums))
        outputs = np.array([self._group_of(k)[1] for k in datums], dtype=np.int64)  # type: ignore[index]
        return group_residuals(self._init[g], group.layout, x, outputs, eta)

    def _group_residuals(
        self, g: int, datums: Sequence[DataKey], x: NDArray[np.float64], theta: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Return the residuals ``(n,)`` of one member at a model's ``datums`` with inputs ``x``."""
        group = self.groups[g]
        r = self._group_kernel(g, datums, x, theta)
        outputs = np.array([self._group_of(k)[1] for k in datums], dtype=np.int64)  # type: ignore[index]
        for i, (key, k) in enumerate(zip(datums, outputs, strict=True)):
            output = group.outputs[k]
            r[i] *= self._scales[(group.name, output)]
            if group.well is not None and self._shut(group, output, self._time(key)):
                r[i] = 0.0
        return r

    def _grid(self, g: int) -> list[DataKey]:
        """Return a well model's every output at every report date, time-major."""
        group = self.groups[g]
        return [DataKey(d, f"{o}:{group.name}") for d in self.report_dates for o in group.outputs]

    def _control_aware_series(
        self,
        x_of: Callable[[int, list[DataKey]], NDArray[np.float64]],
        theta: NDArray[np.float64],
        base: Mapping[str, NDArray[np.float64]],
        label: str,
    ) -> dict[str, NDArray[np.float64]]:
        """Return each modelled output's ``y - g`` over the report times (revision 3).

        The kernel sums ``k`` of every output at every report time (``x_of(g, grid)`` gives
        the raw inputs ``(n, m_in)``), the shifts ``r' = c tanh(k)``, then the shared
        transform of the member's base ``g``.
        """
        transform = self._deck().transform
        n_steps = len(self.report_dates)
        shifts: dict[str, NDArray[np.float64]] = {}
        for g, group in enumerate(self.groups):
            assert group.well is not None  # well inputs only
            grid = self._grid(g)
            k = self._group_kernel(g, grid, x_of(g, grid), theta)
            k = k.reshape(n_steps, len(group.outputs))
            for i, output in enumerate(group.outputs):
                shifts[f"{output}:{group.name}"] = bounded_shift(
                    k[:, i], transform.bound_scale(group.well, output)
                )
        return transform.residuals(base, shifts, label)

    def _pick(
        self, series: Mapping[str, NDArray[np.float64]], keys: Sequence[DataKey]
    ) -> dict[int, float]:
        """Return the series' value at each covered key's report time, by the key's position."""
        found: dict[int, float] = {}
        for i, key in enumerate(keys):
            if self._group_of(key) is None:
                continue
            datum = _data_key(key)
            if datum.datatype.startswith(INPUT_PREFIX) or datum.datatype.startswith(
                SIMULATED_PREFIX
            ):
                continue
            found[i] = float(series[datum.datatype][self._time(datum)])
        return found

    def initialized_residuals(
        self,
        observations: ObservationSet,
        simulated: NDArray[np.float64],
        inputs: NDArray[np.float64],
        parameters: NDArray[np.float64],
        keys: Sequence[DataKey],
    ) -> NDArray[np.float64]:
        """Return r at ``keys`` ``(len(keys), n_ok)`` in memory, from the iteration-0 inputs."""
        context = _Context(self, observations, simulated, inputs)
        out = np.zeros((len(keys), simulated.shape[1]))
        if self.control_aware:
            grids = {
                g: context.inputs(g, self._grid(g), self.mode) for g in range(len(self.groups))
            }
            for j in range(simulated.shape[1]):

                def member_inputs(g: int, _grid: list[DataKey], j: int = j) -> NDArray[np.float64]:
                    return grids[g][:, :, j]

                series = self._control_aware_series(
                    member_inputs, parameters[:, j], context.base(j), f"member {j}"
                )
                for i, value in self._pick(series, keys).items():
                    out[i, j] = value
            return out
        by_group: dict[int, list[int]] = {}
        for i, key in enumerate(keys):
            found = self._group_of(key)
            if found is not None:
                by_group.setdefault(found[0], []).append(i)
        for g, indices in by_group.items():
            datums = [_data_key(keys[i]) for i in indices]
            x = context.inputs(g, datums, self.mode)
            for j in range(simulated.shape[1]):
                out[indices, j] = self._group_residuals(g, datums, x[:, :, j], parameters[:, j])
        return out

    # ------------------------------------------------------------------ the forecast

    def case_states(self, case: Path) -> BlockStates:
        """Return a simulated case's block states (as ``pg_lstm``'s).

        Raises
        ------
        ConfigError
            If the simulator's reader is neither of a corner-point grid nor one with wells.
        """
        if self.case_state_reader is None:
            return CaseFiles(case)
        reader = self.case_state_reader(case)
        if isinstance(reader, CornerGeometryReader):
            return CaseFiles(case, reader)
        if isinstance(reader, WellsReader):
            step_dates = dict(zip(self.report_steps, self.report_dates, strict=True))
            return StepStates(ReaderDatedStates(reader, metric=True), step_dates, case.name)
        raise ConfigError(
            f"kernel_rbf reads a deck run's INIT, restarts and summary, or a reader with wells; "
            f"the {type(reader).__name__} reader of {case.name} is neither"
        )

    def residuals(
        self, case: Path, theta: NDArray[np.float64], keys: Sequence[DataKey]
    ) -> NDArray[np.float64]:
        """Return r at ``keys`` for one simulated member (0 for keys no model covers).

        Also the iteration-0 inputs (:meth:`initialization_keys`).

        Raises
        ------
        SimulationError
            If the states lack a feature, report other dates, or a covered key is not at a
            report date.
        """
        if self.inputs == "state":
            raise SimulationError("kernel_rbf with inputs = 'state' reads no case files")
        theta = np.asarray(theta, dtype=np.float64)
        if theta.shape != (self.n_params,):
            raise SimulationError(
                f"kernel_rbf: {self.state_variable} must have {self.n_params} values, "
                f"got {theta.shape}"
            )
        return self.state_residuals(self.case_states(case), theta, keys)

    def state_residuals(
        self, states: BlockStates, theta: NDArray[np.float64], keys: Sequence[DataKey]
    ) -> NDArray[np.float64]:
        """Return :meth:`residuals` from a member's block states (a case's, or a surrogate's).

        Raises
        ------
        SimulationError
            As :meth:`residuals`.
        """
        theta = np.asarray(theta, dtype=np.float64)
        initialized = self._ensure_initialization()
        dates = states.report_dates(self.report_steps)
        if [d[:10] for d in dates] != list(self.report_dates):
            raise SimulationError(
                f"kernel_rbf: {states.label} reports {dates} at the report steps "
                f"{list(self.report_steps)}, not report_dates {list(self.report_dates)}"
            )
        features = well_features(states, self.wells, self.report_steps, self.phases)
        position = {w.name: i for i, w in enumerate(self.wells)}
        values = np.zeros(len(keys))
        by_group: dict[int, list[int]] = {}
        for i, key in enumerate(keys):
            datatype = key.datatype
            if datatype.startswith(RESIDUAL_PREFIX + INPUT_PREFIX):
                j, _, name = datatype.removeprefix(RESIDUAL_PREFIX + INPUT_PREFIX).partition(":")
                if j.isdigit() and name in position:
                    values[i] = features[position[name]][self._time(key), int(j)]
                continue
            if datatype.startswith(RESIDUAL_PREFIX + SIMULATED_PREFIX):
                output, _, name = datatype.removeprefix(
                    RESIDUAL_PREFIX + SIMULATED_PREFIX
                ).partition(":")
                values[i] = _well_vector(states, output, name, self.report_steps[self._time(key)])
                continue
            found = self._group_of(key)
            if found is not None:
                by_group.setdefault(found[0], []).append(i)
        if self.control_aware and not initialized:
            # Before its initialization (iteration 0) the model corrects nothing:
            # r = 0, as the additive one at c = 0. The transform at zero shifts is not the
            # identity (a producer on its target within target_tolerance gets
            # T (1 - g_wct), not its own oil rate), and the in-memory re-evaluation adds the
            # initialized r to this forecast, which must therefore be g itself.
            self._deck().simulated(states)  # its checks (states, pressure unit) all the same
            if any(np.any(theta[group.rows] != 0) for group in self.groups):
                raise SimulationError(
                    "kernel_rbf: the model is not initialized (no model_error_initialization.npz"
                    " in the run), and its parameters are not 0"
                )
            return values
        if self.control_aware:
            deck = self._deck()
            g_base = deck.simulated(states)

            def x_of(g: int, grid: list[DataKey]) -> NDArray[np.float64]:
                group = self.groups[g]
                assert group.well is not None
                base = self._block_inputs(group.well, features[position[group.name]], self.mode)
                times = [self._time(k) for k in grid]
                g_values = (
                    [g_base[k.datatype][t] for k, t in zip(grid, times, strict=True)]
                    if self.simulated
                    else []
                )
                return self._datum_inputs(g, grid, base[times], g_values)

            series = self._control_aware_series(x_of, theta, g_base, states.label)
            for i, value in self._pick(series, keys).items():
                values[i] = value
            return values
        for g, indices in by_group.items():
            group = self.groups[g]
            assert group.well is not None
            base = self._block_inputs(group.well, features[position[group.name]], self.mode)
            datums = [_data_key(keys[i]) for i in indices]
            times = [self._time(k) for k in datums]
            simulated = (
                [
                    _well_vector(
                        states, k.datatype.partition(":")[0], group.name, self.report_steps[t]
                    )
                    for k, t in zip(datums, times, strict=True)
                ]
                if self.simulated
                else []
            )
            x = self._datum_inputs(g, datums, base[times], simulated)
            values[indices] = self._group_residuals(g, datums, x, theta)
        return values

    # ------------------------------------------------------------------ inputs = "state"

    @property
    def uses_datum_inputs(self) -> bool:
        """With ``inputs = "state"``: the simulator's per-datum input rows."""
        return self.inputs == "state"

    def datum_input_keys(self, keys: Sequence[DataKey]) -> list[DataKey]:
        """Return the data keys whose input rows the residuals and inputs at ``keys`` need."""
        found: dict[DataKey, None] = {}
        for key in keys:
            base = _input_base(key) or (_data_key(key) if self._group_of(key) else None)
            if base is not None:
                found[base] = None
        return list(found)

    def datum_residuals(
        self,
        keys: Sequence[DataKey],
        input_keys: Sequence[DataKey],
        inputs: NDArray[np.float64],
        simulated: Mapping[DataKey, float],
        theta: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Return r at ``keys`` from the simulator's input rows (``inputs = "state"``).

        Also the input rows themselves at the keys ``MEC:X<j>:<type>``.

        Raises
        ------
        SimulationError
            If the input rows are not ``input_size`` wide, or ``simulated`` lacks a datum.
        """
        theta = np.asarray(theta, dtype=np.float64)
        rows = np.asarray(inputs, dtype=np.float64)
        if not input_keys:
            rows = np.zeros((0, self.input_size))  # no key the models cover
        if rows.shape != (len(input_keys), self.input_size):
            raise SimulationError(
                f"kernel_rbf: the simulator's input rows are {rows.shape}, not "
                f"({len(input_keys)}, {self.input_size}) (input_size)"
            )
        self._ensure_initialization()
        where = {k: i for i, k in enumerate(input_keys)}
        values = np.zeros(len(keys))
        by_group: dict[int, list[int]] = {}
        for i, key in enumerate(keys):
            base = _input_base(key)
            if base is not None:
                j = int(key.datatype.removeprefix(RESIDUAL_PREFIX + INPUT_PREFIX).partition(":")[0])
                values[i] = rows[where[base], j]
                continue
            found = self._group_of(key)
            if found is not None:
                by_group.setdefault(found[0], []).append(i)
        for g, indices in by_group.items():
            datums = [_data_key(keys[i]) for i in indices]
            try:
                g_values = [simulated[k] for k in datums] if self.simulated else []
            except KeyError as error:
                raise SimulationError(f"kernel_rbf: no simulated value at {error}") from None
            x = self._datum_inputs(g, datums, rows[[where[k] for k in datums]], g_values)
            values[indices] = self._group_residuals(g, datums, x, theta)
        return values


class _Context:
    """The iteration-0 forecast's inputs, read by key, for the in-memory evaluations."""

    def __init__(
        self,
        model: KernelRBFModel,
        observations: ObservationSet,
        simulated: NDArray[np.float64],
        inputs: NDArray[np.float64],
    ) -> None:
        self.model = model
        self.keys = model.initialization_keys(observations.keys)
        if inputs.shape[0] != len(self.keys):
            raise ValueError(
                f"kernel_rbf: {inputs.shape[0]} input rows, {len(self.keys)} initialization keys"
            )
        self.rows = {k: i for i, k in enumerate(self.keys)}
        self.observed = {k: i for i, k in enumerate(observations.keys)}
        self.simulated = simulated
        self.values = inputs
        self._features: dict[str, NDArray[np.float64]] = {}

    def features(self, well: WellSchedule) -> NDArray[np.float64]:
        """Return a well's raw block features ``(n_steps, width, N)``."""
        if well.name not in self._features:
            width = self.model.n_features * len(well.blocks)
            prefix = f"{RESIDUAL_PREFIX}{INPUT_PREFIX}"
            index = [
                [self.rows[DataKey(date, f"{prefix}{j}:{well.name}")] for j in range(width)]
                for date in self.model.report_dates
            ]
            self._features[well.name] = self.values[np.array(index)]
        return self._features[well.name]

    def base(self, j: int) -> dict[str, NDArray[np.float64]]:
        """Return member ``j``'s base ``g`` of the control-aware transform (revision 3)."""
        prefix = f"{RESIDUAL_PREFIX}{SIMULATED_PREFIX}"
        return {
            f"{t}:{name}": np.array(
                [
                    self.values[self.rows[DataKey(d, f"{prefix}{t}:{name}")], j]
                    for d in self.model.report_dates
                ]
            )
            for t, name in self.model._deck().transform.base_keys
        }

    def inputs(self, g: int, datums: Sequence[DataKey], mode: Inputs) -> NDArray[np.float64]:
        """Return the raw inputs ``(n_d, m_in, N)`` of a model's ``datums`` in ``mode``."""
        model = self.model
        group = model.groups[g]
        n_ok = self.values.shape[1]
        out = []
        if mode == "state":
            prefix = f"{RESIDUAL_PREFIX}{INPUT_PREFIX}"
            index = np.array(
                [
                    [self.rows[DataKey(k.time, f"{prefix}{j}:{k.datatype}", k.index)]
                     for j in range(model.input_size)]
                    for k in datums
                ]
            )  # fmt: skip
            base_all = self.values[index]  # (n_d, input_size, N)
            for j in range(n_ok):
                g_values: NDArray[np.float64] | list[float] = (
                    self.simulated[[self.observed[k] for k in datums], j] if model.simulated else []
                )
                out.append(model._datum_inputs(g, datums, base_all[:, :, j], g_values))
            return np.stack(out, axis=2)
        assert group.well is not None
        features = self.features(group.well)
        times = [model._time(k) for k in datums]
        prefix = f"{RESIDUAL_PREFIX}{SIMULATED_PREFIX}"
        for j in range(n_ok):
            base = model._block_inputs(group.well, features[:, :, j], mode)
            g_values = (
                [
                    self.values[
                        self.rows[DataKey(model.report_dates[t], f"{prefix}{k.datatype}")], j
                    ]
                    for k, t in zip(datums, times, strict=True)
                ]
                if model.simulated
                else []
            )
            out.append(model._datum_inputs(g, datums, base[times], g_values))
        return np.stack(out, axis=2)


def _data_key(key: DataKey) -> DataKey:
    """Return the data key of a residual key ``MEC:<type>`` (the key itself otherwise)."""
    return DataKey(key.time, key.datatype.removeprefix(RESIDUAL_PREFIX), key.index)


def _input_base(key: DataKey) -> DataKey | None:
    """Return the data key of a state-mode input key ``MEC:X<j>:<type>``, else ``None``."""
    prefix = RESIDUAL_PREFIX + INPUT_PREFIX
    if not key.datatype.startswith(prefix):
        return None
    j, _, datatype = key.datatype.removeprefix(prefix).partition(":")
    return DataKey(key.time, datatype, key.index) if j.isdigit() and datatype else None


def _well_vector(states: BlockStates, keyword: str, well: str, step: int) -> float:
    if not isinstance(states, WellVectorStates):
        raise SimulationError(
            f"kernel_rbf: simulated = true reads the summary; {states.label} has no vectors"
        )
    return float(states.well_vector(keyword, well, step))


def _choice(name: str, value: str, allowed: Sequence[str]) -> None:
    if value not in allowed:
        raise ValueError(f"kernel_rbf: {name} must be one of {list(allowed)}, got {value!r}")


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
        raise ValueError(f"kernel_rbf: report_dates must be ISO dates, got {list(dates)}") from None
    if len(parsed) != n_steps or any(b <= a for a, b in itertools.pairwise(parsed)):
        raise ValueError(
            f"kernel_rbf: report_dates must be {n_steps} increasing dates, one per report step"
        )
    return tuple(d.isoformat() for d in parsed)


def describe(record: Mapping[str, object]) -> str:
    """Return an initialization record as JSON text (sorted keys)."""
    return json.dumps(record, sort_keys=True, default=float)
