"""Surrogate models' interface: fitted models that stand in for a simulator stack.

A surrogate is a plugin of ``core.plugins.surrogate_models`` (entry-point group
``apex.surrogate_models``). It maps what a simulator receives, a member's state ``{variable:
(size, n_members)}`` (after any parameterization), to the simulator's answers at
:class:`~apex.domain.observations.DataKey` s, ``(n_keys, n_members)``, the ensemble axis last.

What a plugin does, and what core does instead:

- the plugin fits (:meth:`SurrogateModel.fit`, the only place it may draw random numbers,
  from the generator it is given), gives its input coordinates and projection residual
  (:meth:`SurrogateModel.coordinates`), predicts deterministically
  (:meth:`SurrogateModel.predict`), and turns itself into plain arrays and back
  (:meth:`SurrogateModel.to_arrays`, ``from_arrays``: no pickle, nothing executed on load);
- core builds the validated domain from those coordinates and checks members against it
  (``algorithms/surrogates/domain.py``), gates the model on held-out full runs
  (``algorithms/surrogates/gate.py``) and writes and reads its files
  (``storage/surrogate_files.py``). A plugin cannot widen its own domain or loosen its gate.

Optional capabilities, read with ``getattr`` as the simulators' are:

- ``predict_fields`` (:class:`FieldSurrogate`): state fields at given times;
- ``limited_fields``, ``field_limits_setting`` and ``field_corrections``
  (:class:`LimitedFields`): limits the model holds its predicted fields to, how to set
  them, and what they changed;
- ``refuses_workflow`` (:class:`WorkflowRefuser`): why a model cannot serve a workflow that
  its capabilities allow;
- ``predict_std`` (:class:`UncertainSurrogate`): a predictive standard deviation, e.g. a
  Gaussian process's;
- ``predict_corrected`` (:class:`CoarseCorrectedSurrogate`): a correction of a coarse
  simulation's forecast, from the member's inputs and that forecast;
- ``trains_on_coarse``, a ``bool`` (``False`` by default): the plugin learns from a
  ``[coarse]`` stack's runs in training only (``SnapshotSet.coarse_outputs`` and the
  coarse-only members decision 13; e.g. pretraining on them) and predicts without
  a coarse forecast, so history matching runs no coarse stack for it;
- ``refits_without_fields``, a ``bool`` (``False`` by default): a plugin fitted on state
  fields can be fitted again on snapshots without them, as a history match's refit does (its
  checks save no fields), giving the outputs alone; without it such a refit is refused;
- ``uses_calibration_runs``, a ``bool`` of the instance (``False`` by default): the plugin
  calibrates its spread on runs of their own (``SnapshotSet.calibration_runs()``, ``[design]
  calibration``, drawn automatically when unset), e.g. a Laplace posterior's two scales, and
  on its validation share without them;
- ``uses_gradients``, a ``bool`` (``False`` by default): the plugin learns from the runs'
  gradients (``SnapshotSet.gradients``, ``(n_keys, n_inputs, n_runs)``), so its build runs
  every member with its sensitivities (``SensitivitySimulator.run_with_sensitivities``,
  through :class:`apex.simulation.sensitivity.SensitivityRun`); a build is refused where the
  stack cannot give them (no sensitivities, parameterizations, state fields, a coarse stack,
  a plan other than ``prior``, ``lhs`` and ``file``);
- ``unstructured_fields``, a ``bool`` (``False`` by default): the plugin takes state fields
  (``SnapshotSet.fields``) on an unstructured mesh, each field over the mesh's cells in its
  case-state reader's order (decision 5); without it a build with ``[case] fields``
  needs a reader that always gives a structured grid (``structured_mesh``), on whose whole
  grid the fields are, in Eclipse (F) order with inactive cells 0. A plugin with
  ``unstructured_fields`` on a reader that gives a structured grid still gets that whole
  grid, padded with zeros on the inactive cells;
- ``uses_connectivity``, a ``bool`` (``False`` by default): the plugin takes the runs' cells
  and the faces between them through a method
  ``use_connectivity(mesh: CaseMesh, graph: CellGraph)``, which a build (with or without
  ``[case] fields``) calls before ``fit`` when its simulator's case-state reader has the
  capability ``connectivity`` (the graph of the first run read; the cells the reader gives,
  ``apex.domain.cell_graph``); without the capability it is not called and the plugin keeps
  to its own geometry. An instance may refine the class's word (``False`` for options that
  take no graph): a build whose plugin instance does not take it records none. A refit in
  history matching hands the new model the one the active model was fitted on, when the
  plugin gives it (``fitted_connectivity()``);
- ``control_variables``, a ``tuple[str, ...]`` of the instance (optional): the
  inputs it takes as controls although they are variables of the case's state. A plugin
  that takes controls should say, ``()`` for none: without the attribute, or with ``None``,
  a history-matching case's runs of the same model cannot be told, which a build says; a
  plugin that wraps another passes its word on (:func:`control_variables_of`). The other
  inputs are what makes a run's model: runs that agree in them exactly share it
  (:func:`equal_columns`);
- ``leaves_out_models``, a ``bool`` of the instance (``False`` by default): its fitting
  procedure may only be validated on models it has not seen, so a build's folds keep all runs
  of a model together (``[design] fold_by = "model"``), and held-out runs that share a
  model with training runs are refused;
- ``refuses_build`` (:class:`BuildRefuser`): why the plugin, as its options make it, cannot be
  fitted on a build's data, asked before the build's runs;
- ``fit_fields``, a ``tuple[str, ...]`` of the instance (``()`` by default): state fields its
  fit reads and it does not predict. A build saves those its ``[case] fields`` lists for the
  fit; they are not gated, nor in the model's manifest (:func:`fit_fields_of`);
- ``requires``, a ``tuple[str, ...]`` of simulator capabilities the plugin needs to be
  trained (the intrusive reduced models); none by default;
- ``version``, a ``str`` recorded in the manifest;
- ``capabilities``, a :class:`SurrogateCapabilities`: what the plugin
  takes and gives, which each workflow's :class:`SurrogateRequirement` is checked against.
  The class's value is what the plugin can do with some options; an instance may narrow it
  for its own options (``self.capabilities = ...``). Read with :func:`capabilities_of`,
  which derives one for a plugin that declares none.

A plugin's options declare what their strings name (``core.options``), as every
plugin's.

Design plans are plugins of ``core.plugins.surrogate_designs`` (entry-point
group ``apex.surrogate_designs``): core's own (:class:`BuiltinDesign`) and adaptive ones
(:class:`AdaptiveDesign`) that choose runs from a fitted surrogate.
"""

import functools
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Literal, Protocol, Self, TypeGuard, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from apex.core.simulation import DatedStates
from apex.domain.observations import DataKey
from apex.domain.surrogate import SnapshotSet

logger = logging.getLogger(__name__)

#: What a model is given: ``{variable: (size, n_members)}``.
SurrogateInputs = Mapping[str, NDArray[np.float64]]

#: What :meth:`SurrogateModel.to_arrays` returns: the plugin's own manifest (JSON values only:
#: strings, finite numbers, booleans, ``None``, lists and string-keyed mappings of them) and
#: its arrays (numbers or text, no objects).
SurrogateParts = tuple[Mapping[str, object], Mapping[str, NDArray[np.generic]]]


@runtime_checkable
class SurrogateModel(Protocol):
    """A fitted model that stands in for one simulator stack on one case.

    Attributes
    ----------
    keys
        The keys it answers, once fitted; any other is outside its domain.
    """

    keys: tuple[DataKey, ...]

    def fit(self, snapshots: SnapshotSet, rng: np.random.Generator) -> None:
        """Fit to the training runs; all randomness comes from ``rng``.

        The held-out runs are never given to it.

        Raises
        ------
        ValueError
            If the snapshots do not suit the model (too few runs, no variation).
        """
        ...

    def coordinates(
        self, inputs: SurrogateInputs
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return the inputs' coordinates and their projection residual.

        Coordinates are ``(n_coordinates, n_members)``: what the model's regression sees
        (the inputs themselves, or their reduced coordinates). The residual is
        ``(n_members,)``, how far each input lies off the reduced subspace (zeros without a
        reduction). Core bounds both to the validated domain.
        """
        ...

    def predict(self, inputs: SurrogateInputs, keys: Sequence[DataKey]) -> NDArray[np.float64]:
        """Return the values at ``keys``, ``(len(keys), n_members)``.

        Deterministic: no generator, nothing drawn; equal inputs give equal outputs.
        """
        ...

    def to_arrays(self) -> SurrogateParts:
        """Return the fitted model as its own manifest and arrays (pure: no I/O)."""
        ...

    @classmethod
    def from_arrays(
        cls, manifest: Mapping[str, object], arrays: Mapping[str, NDArray[np.generic]]
    ) -> Self:
        """Return the fitted model :meth:`to_arrays` described (pure: no I/O)."""
        ...


@runtime_checkable
class RefitOptions(Protocol):
    """A fitted model that hands options to an optimization's refits (optional).

    A refit builds a fresh model of the plugin from the configuration's options. A model with
    this method returns the options a refit takes from it instead (for instance a value its
    fit estimated that the configuration asked to keep through the refits). The refitter
    accepts only options of the plugin that name nothing (numbers, flags, text): an option
    declared as a file, code, a program, its arguments, a host or a mapping is refused.

    A model may also have ``version_options``, a tuple naming those of them the next version
    of a registered model keeps where its configuration does not give them: what the
    model is, such as an option whose default has changed since, not what its fit estimated.
    """

    def refit_options(self) -> Mapping[str, object]:
        """Return the options a refit of this fitted model takes over the configuration's."""
        ...


@runtime_checkable
class IncrementalSurrogate(Protocol):
    """A surrogate warm-started from its previous version on new runs.

    Declared by ``refits_from_runs = "update"``: an update may call :meth:`update` on the
    previous version's model with the runs it lacks (a GP's new points, a network fine-tuned),
    instead of fitting a new model on every run. The fitted result must be what the plugin
    documents; an update gates it as any version is gated.
    """

    def update(self, snapshots: SnapshotSet, rng: np.random.Generator) -> None:
        """Take in the runs ``snapshots`` holds that the model has not seen."""
        ...


@runtime_checkable
class FoldAwareSurrogate(Protocol):
    """A model told which fold of a build validated by folds it fits (optional; rev. 6).

    A build validated by folds fits a fresh model per fold, each with a generator of its
    own. A plugin whose draws come from fixed integers rather than its generator would fit
    every fold alike; a model with this method is told, before its ``fit``, the fold it fits
    (``0 .. K-1``). The shipped model, fitted on every run, is never told (it keeps
    ``None``), so its fit is the one a build validated by held-out runs gives.
    """

    def set_validation_fold(self, fold: int | None) -> None:
        """Record the fold this model is fitted for (``None``: not a fold's model)."""
        ...


@runtime_checkable
class FieldSurrogate(Protocol):
    """A surrogate that also predicts state fields (optional capability)."""

    def predict_fields(
        self, inputs: SurrogateInputs, names: Sequence[str], times: Sequence[str]
    ) -> dict[str, NDArray[np.float64]]:
        """Return ``{name: (n_cells, len(times), n_members)}``; deterministic."""
        ...


@dataclass(frozen=True)
class FieldCorrection:
    """What a model's own limits changed in one predicted field.

    Attributes
    ----------
    cells
        ``(n_members,)``: the values moved onto a limit, over the cells and times asked.
    largest
        ``(n_members,)``: the largest such change, in the field's unit (0 without any).
    counts
        More about the same prediction, by names of the model's own: ``(n_members,)`` whole
        numbers, which a run adds up over its members. For example how many values had an
        input outside the range the model was fitted on, which the limits hide. Default: none.
    extremes
        The same for finite values ``(n_members,)``, of which a run keeps the largest.
    """

    cells: NDArray[np.int64]
    largest: NDArray[np.float64]
    counts: Mapping[str, NDArray[np.int64]] = field(default_factory=dict)
    extremes: Mapping[str, NDArray[np.float64]] = field(default_factory=dict)


@runtime_checkable
class LimitedFields(Protocol):
    """A field surrogate that can hold its fields within limits (optional capability).

    A saturation predicted outside 0 to 1, for example. The limits are the plugin's options,
    fixed when the model is built. They hide the model's error, so the user must be able to
    see it: a run states what they changed (``surrogate.field_corrections`` in its summary),
    and one stopped by a value out of range says how to turn them on.
    """

    def limited_fields(self) -> tuple[str, ...]:
        """Return the fields this model holds within limits (none: ``()``)."""
        ...

    def field_limits_setting(self, limits: Mapping[str, tuple[float, float]]) -> str:
        """Return the model option to set for ``limits`` ``{field: (low, high)}``, as TOML.

        The whole setting, any limits the model has included; ``""`` when it holds these
        fields within these limits already.
        """
        ...

    def field_corrections(
        self, inputs: SurrogateInputs, names: Sequence[str], times: Sequence[str]
    ) -> dict[str, FieldCorrection]:
        """Return what the limits change in ``predict_fields(inputs, names, times)``.

        One entry per field of ``names`` with limits. Deterministic, and without effect on
        any prediction.
        """
        ...


@runtime_checkable
class WorkflowRefuser(Protocol):
    """A surrogate that cannot serve every workflow its capabilities allow (optional).

    :class:`SurrogateCapabilities` say what kind of input a model takes; this says what a
    fitted model cannot do with it, a model that can forecast only the members it was built
    on, for example. A workflow asks before any run, so that it is refused with the reason
    and not stopped at its first forecast: a history match and an optimization in
    validation too, a prediction at its start (in validation too with control scenarios), a
    check on new runs at its start.
    """

    def refuses_workflow(self, workflow: str, fields: tuple[str, ...]) -> str | None:
        """Return why the model cannot serve ``workflow``, or ``None`` if it can.

        ``workflow`` is a key of :data:`SURROGATE_REQUIREMENTS`, or ``"check"``: a gate on new
        full runs of members the model was not built on; a name the model does not
        know is not refused. ``fields`` are the state fields the workflow will ask
        ``predict_fields`` for, empty when it asks for responses only or when they are not
        known yet: a workflow asks again once they are. The reason completes "the plugin
        cannot serve the workflow: ..." and says what to use instead.

        A build for an optimization asks before the fit: a model not fitted yet returns
        ``None`` for what it cannot tell, and never raises.
        """
        ...


@dataclass(frozen=True)
class BuildRequest:
    """What a build will give a plugin's fit, known before any run (:class:`BuildRefuser`).

    Attributes
    ----------
    keys
        The data the surrogate will answer.
    fit_only_keys
        The data the runs return for the fit alone (``[case] fit_only``).
    fields, field_times
        The state fields saved with every run, and their times.
    runs
        The training runs of the smallest fit: the build's, or a fold's. (A plan that chooses
        its runs as it goes also fits on its first, smaller batches.)
    optimization
        Whether the build is an optimization's, which takes no fields.
    models
        At most how many different models (state variables but the controls) the smallest fit
        has; ``None`` while it is not known. A build asks again once its design is drawn.
    runs_made
        Whether the runs exist already (another run's or build's, or a store's): a refusal
        saves none, and their data cannot be changed.
    """

    keys: tuple[DataKey, ...]
    fit_only_keys: tuple[DataKey, ...] = ()
    fields: tuple[str, ...] = ()
    field_times: tuple[str, ...] = ()
    runs: int = 0
    optimization: bool = False
    models: int | None = None
    runs_made: bool = False


@runtime_checkable
class BuildRefuser(Protocol):
    """A surrogate that cannot be fitted on every build's runs (optional).

    A build asks an unfitted model before any run: what its fit would refuse afterwards costs
    the runs, all of them where the remedy changes the data they return.
    """

    def refuses_build(self, request: BuildRequest) -> str | None:
        """Return why the plugin cannot be fitted on the build's runs, or ``None``.

        The reason completes "the surrogate cannot be fitted on this build's runs: ..." and
        says what to change. What cannot be told yet is not refused, unless the remedy costs no
        run and the runs are still to be made; nothing is raised.
        """
        ...


@runtime_checkable
class BlockStateSurrogate(Protocol):
    """A surrogate that gives one member's block states (optional).

    What a model-error model reads of a run (``core.simulation.BlockStates``), from the
    surrogate's own prediction: the static arrays, and the pressures, saturations,
    densities and wells' bottom-hole pressures at report dates. With it a run may combine
    ``[surrogate]`` and ``[model_error]``: the model-error residuals of a member the
    surrogate forecasts are computed from these states. ``predict_block_states`` must agree
    with ``predict`` for the same member (one prediction, one source), and give the values
    the deck's files would hold, in their units and cell order (the contract of
    ``core.simulation.DatedStates``); a plugin's tests check it on a deck's run with
    ``apex.testing.assert_block_states_conform``.
    """

    def predict_block_states(self, inputs: SurrogateInputs, dates: Sequence[str]) -> DatedStates:
        """Return one member's states (``inputs`` of one column) at the ISO ``dates``."""
        ...


@runtime_checkable
class UncertainSurrogate(Protocol):
    """A surrogate that gives a predictive standard deviation (optional capability)."""

    def predict_std(self, inputs: SurrogateInputs, keys: Sequence[DataKey]) -> NDArray[np.float64]:
        """Return the standard deviation at ``keys``, ``(len(keys), n_members)``, >= 0."""
        ...


class BuiltinDesign:
    """Core's own design plans (``prior``, ``lhs``, ``file``, ``run``).

    Registered in ``surrogate_designs`` under their names so that every plan is found in one
    place; the build draws them in one go (``services.surrogates.draw_design``).
    """

    adaptive = False


@runtime_checkable
class AdaptiveDesign(Protocol):
    """A design plan that chooses training runs where a fitted surrogate is uncertain.

    The build draws the held-out runs and :meth:`initial_runs` training runs
    from the prior, then a pool of :meth:`candidate_runs` prior draws; it runs the members,
    fits the surrogate on the training runs so far and asks :meth:`choose` for the next batch
    of :meth:`batch_runs` candidates, until ``[design] training`` runs are made. Choosing is
    deterministic (no generator): equal inputs choose alike.

    An optional ``uses``, a ``tuple[str, ...]`` of the surrogate's capabilities the plan
    calls (e.g. ``("predict_std",)``; not ``requires``, which names a plugin's modules), lets
    a build refuse an unsuitable surrogate before any run (read with ``getattr``).
    """

    adaptive: bool

    def initial_runs(self, training: int) -> int:
        """Return how many of the ``training`` runs are drawn before any choice (>= 2)."""
        ...

    def batch_runs(self) -> int:
        """Return how many runs each choice adds (the last batch may be smaller)."""
        ...

    def candidate_runs(self) -> int:
        """Return the size of the pool of prior draws the runs are chosen from."""
        ...

    def choose(
        self,
        model: SurrogateModel,
        chosen: Mapping[str, NDArray[np.float64]],
        candidates: Mapping[str, NDArray[np.float64]],
        count: int,
        *,
        keys: Sequence[DataKey],
        variances: NDArray[np.float64] | None,
    ) -> list[int]:
        """Return ``count`` distinct columns of ``candidates`` to run next.

        Parameters
        ----------
        model
            The surrogate fitted on the training runs so far.
        chosen, candidates
            The training runs so far and the candidates not chosen yet, as the surrogate's
            inputs ``{variable: (size, n)}``.
        keys
            The model's keys.
        variances
            ``(len(keys),)``, the observation errors' variances (``None``: unknown).
        """
        ...


@runtime_checkable
class CoarseCorrectedSurrogate(Protocol):
    """A surrogate that corrects a coarse simulation's forecast.

    Its training runs carry a coarse stack's outputs at the same keys
    (:attr:`~apex.domain.surrogate.SnapshotSet.coarse_outputs`); it predicts from a member's
    inputs and its coarse forecast. Its :meth:`SurrogateModel.predict` refuses, naming the
    coarse forecast it lacks. Core bounds its domain in both: the inputs' coordinates and
    :meth:`coarse_coordinates`, the latter's residual as one more coordinate.
    """

    def coarse_coordinates(
        self, coarse: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return the coarse forecast's coordinates ``(d_c, n)`` and residual ``(n,)``.

        ``coarse`` is ``(n_keys, n)`` at the model's keys.
        """
        ...

    def predict_corrected(
        self,
        inputs: Mapping[str, NDArray[np.float64]],
        coarse: NDArray[np.float64],
        keys: Sequence[DataKey],
    ) -> NDArray[np.float64]:
        """Return the corrected values at ``keys``, ``(len(keys), n)``; deterministic.

        ``coarse`` ``(n_model_keys, n)``: the members' coarse forecasts at the model's keys.
        """
        ...


@runtime_checkable
class EarlyStartSurrogate(Protocol):
    """A surrogate that continues a member's own early data.

    Each member is simulated up to :attr:`early_until` (a report date: ``MemberInput.stop_at``,
    on a simulator with ``stops_at_report_dates``), and the model predicts the rest of its
    keys from that member's values at :meth:`early_keys` (its keys up to the date), returned
    as they are. A build needs no extra runs: a full run's early data is its values at those
    keys. Its :meth:`SurrogateModel.predict` refuses, naming the early data it lacks. Core
    bounds its domain in the inputs' coordinates and :meth:`early_coordinates`, the latter's
    residual as one more coordinate (as a coarse-corrected model's coarse forecast).
    """

    #: The report date (ISO) members are simulated up to.
    early_until: str

    def early_keys(self) -> tuple[DataKey, ...]:
        """Return the model's keys up to :attr:`early_until`, in its keys' order."""
        ...

    def early_coordinates(
        self, early: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return the early data's coordinates ``(d_e, n)`` and residual ``(n,)``.

        ``early`` is ``(len(early_keys()), n)``.
        """
        ...

    def predict_from_early(
        self,
        inputs: Mapping[str, NDArray[np.float64]],
        early: NDArray[np.float64],
        keys: Sequence[DataKey],
    ) -> NDArray[np.float64]:
        """Return the values at ``keys``, ``(len(keys), n)``; deterministic.

        ``early`` ``(len(early_keys()), n)``: the members' simulated values up to the date,
        which a key among the early keys gets back unchanged.
        """
        ...


# ============================================== capabilities

#: What a surrogate may take: the member's ``state`` (after its parameterizations), the
#: wells' ``controls`` (an optimization's, or a prediction's scenario), the member's own
#: ``early_responses`` (its simulated responses up to a date, :class:`EarlyStartSurrogate`)
#: and a ``coarse_responses`` forecast (:class:`CoarseCorrectedSurrogate`).
SURROGATE_INPUTS = frozenset({"state", "controls", "early_responses", "coarse_responses"})

#: What a surrogate may give: ``responses`` at data keys (every model's ``predict``), and
#: state ``fields`` over time (:class:`FieldSurrogate`).
SURROGATE_OUTPUTS = frozenset({"responses", "fields"})


@dataclass(frozen=True)
class SurrogateCapabilities:
    """What a surrogate plugin takes and gives.

    Attributes
    ----------
    inputs
        A non-empty subset of :data:`SURROGATE_INPUTS`.
    outputs
        A non-empty subset of :data:`SURROGATE_OUTPUTS`.
    extrapolates
        Whether it predicts beyond its training runs' horizon in time.
    uncertainty
        Whether it gives a predictive standard deviation (``predict_std``).
    gradients
        Whether it supplies the derivatives of its outputs with respect to its inputs.
    refits_from_runs
        How a registered model of it is updated from new runs: ``refit``
        (fitted again on the pooled runs, the default), ``update`` (also warm-started from
        the previous version, :class:`IncrementalSurrogate`), or ``none`` (refused: its runs
        must come from its own design, e.g. an adaptive one).
    """

    inputs: frozenset[str]
    outputs: frozenset[str] = frozenset({"responses"})
    extrapolates: bool = False
    uncertainty: bool = False
    gradients: bool = False
    refits_from_runs: Literal["refit", "update", "none"] = "refit"

    def __post_init__(self) -> None:
        """Check the words against the vocabularies.

        Raises
        ------
        ValueError
            If ``inputs`` or ``outputs`` is empty or names an unknown word.
        """
        for name, given, known in (
            ("inputs", self.inputs, SURROGATE_INPUTS),
            ("outputs", self.outputs, SURROGATE_OUTPUTS),
        ):
            words = frozenset(given)
            object.__setattr__(self, name, words)  # a list or set given: kept as frozen
            if not words:
                raise ValueError(f"a surrogate's {name} cannot be empty")
            unknown = sorted(words - known)
            if unknown:
                raise ValueError(f"unknown surrogate {name} {unknown}: known are {sorted(known)}")

    def without_inputs(self, *names: str) -> "SurrogateCapabilities":
        """Return a copy without the inputs ``names``: an instance narrowing its class's.

        Raises
        ------
        ValueError
            If no input would be left.
        """
        return replace(self, inputs=self.inputs - frozenset(names))

    def as_dict(self) -> dict[str, object]:
        """Return the capabilities as JSON values (sorted lists for the sets)."""
        return {
            "inputs": sorted(self.inputs),
            "outputs": sorted(self.outputs),
            "extrapolates": self.extrapolates,
            "uncertainty": self.uncertainty,
            "gradients": self.gradients,
        }


@dataclass(frozen=True)
class SurrogateRequirement:
    """What a workflow needs of a surrogate.

    Attributes
    ----------
    workflow
        The use's name: a workflow's (``history_matching``, ``prediction``,
        ``optimization``, ...), or a workflow's under a condition that needs more of a model
        (``prediction_scenarios``: a prediction with control scenarios).
    outputs
        The outputs it needs, each.
    refused_inputs
        ``(input, why)`` pairs: inputs it cannot give a model, with the reason.
    required_inputs
        ``(input, why)`` pairs: inputs a model must take, with the reason and what to use
        instead.
    extrapolates, uncertainty, gradients
        The capabilities it needs (none by default).
    label
        How a refusal names it (default: ``workflow`` with spaces for underscores).
    """

    workflow: str
    outputs: frozenset[str] = frozenset({"responses"})
    refused_inputs: tuple[tuple[str, str], ...] = field(default=())
    required_inputs: tuple[tuple[str, str], ...] = field(default=())
    extrapolates: bool = False
    uncertainty: bool = False
    gradients: bool = False
    label: str = ""

    def name(self) -> str:
        """Return how a refusal names it: its ``label``, else its workflow's name."""
        return self.label or self.workflow.replace("_", " ")


#: Each workflow's requirement. They reproduce what each workflow
#: accepted before capabilities were declared, with two stricter rows (the user,
#: 2026-11-21): a history match needs a model of the member's ``state`` (the variables it
#: updates) and takes any such model; a prediction refuses a coarse-corrected one (its
#: coarse stack would have to run to the horizon; times beyond a model's keys are refused
#: by the keys themselves, so it does not need ``extrapolates``); an optimization needs a
#: model of the wells' ``controls`` (the variables it changes) and refuses an early-start
#: one. A prediction with control scenarios (``[controls]``) has a row of its own,
#: ``prediction_scenarios``, which also needs a model of the ``controls`` (the user,
#: 2026-11-21): a model that does not take them would forecast as if the controls were its
#: build's. A workflow added later (e.g. risk assessment) adds its row.
SURROGATE_REQUIREMENTS: Mapping[str, SurrogateRequirement] = MappingProxyType(
    {
        "history_matching": SurrogateRequirement(
            "history_matching",
            required_inputs=(
                (
                    "state",
                    "a history match updates each member's state, and a model that does not "
                    "take it does not answer from the state it updates; use a surrogate that "
                    "takes the state",
                ),
            ),
        ),
        "prediction": SurrogateRequirement(
            "prediction",
            refused_inputs=(
                (
                    "coarse_responses",
                    "a prediction would have to run its coarse stack to the horizon",
                ),
            ),
        ),
        "prediction_scenarios": SurrogateRequirement(
            "prediction_scenarios",
            label="a prediction with control scenarios",
            required_inputs=(
                (
                    "controls",
                    "a prediction with control scenarios gives every member the scenario's "
                    "controls, and a model that does not take them would forecast as if the "
                    "controls were its build's; use a surrogate that takes controls, built "
                    "over the scenario's controls, or drop [controls], or forecast with the "
                    "simulator (no [surrogate])",
                ),
            ),
            refused_inputs=(
                (
                    "coarse_responses",
                    "a prediction would have to run its coarse stack to the horizon",
                ),
            ),
        ),
        "optimization": SurrogateRequirement(
            "optimization",
            required_inputs=(
                (
                    "controls",
                    "an optimization changes the wells' controls, and a model that does not "
                    "take them does not answer from the controls it changes; use a surrogate "
                    "that takes controls, built over the optimization's controls",
                ),
            ),
            refused_inputs=(
                (
                    "early_responses",
                    "each evaluation would need its own early simulation first",
                ),
            ),
        ),
    }
)


def missing_capabilities(
    capabilities: SurrogateCapabilities, requirement: SurrogateRequirement
) -> list[str]:
    """Return what ``capabilities`` lack for ``requirement``, one phrase each (empty: none).

    An output the workflow needs that the model does not give, an input the workflow needs
    that the model does not take (with why and what to use instead), an input the model
    takes that the workflow cannot give (with why), and each capability the workflow needs.
    """
    found = [
        f"outputs: {name} (not given)"
        for name in sorted(requirement.outputs - capabilities.outputs)
    ]
    found += [
        f"inputs: {name} (not taken: {why})"
        for name, why in requirement.required_inputs
        if name not in capabilities.inputs
    ]
    found += [
        f"inputs: {name} ({why})"
        for name, why in requirement.refused_inputs
        if name in capabilities.inputs
    ]
    found += [
        f"{name} (not supplied)"
        for name in ("extrapolates", "uncertainty", "gradients")
        if getattr(requirement, name) and not getattr(capabilities, name)
    ]
    return found


def refusal(plugin: str, capabilities: SurrogateCapabilities, workflow: str) -> str | None:
    """Return why ``workflow`` refuses the plugin ``plugin``, or ``None`` if it serves.

    ``workflow`` is a key of :data:`SURROGATE_REQUIREMENTS`: a workflow, or a workflow under
    a condition (``prediction_scenarios``).

    Raises
    ------
    KeyError
        If ``workflow`` has no requirement (:data:`SURROGATE_REQUIREMENTS`).
    """
    requirement = SURROGATE_REQUIREMENTS[workflow]
    missing = missing_capabilities(capabilities, requirement)
    if not missing:
        return None
    return f"the surrogate plugin {plugin!r} cannot serve {requirement.name()}: " + "; ".join(
        missing
    )


def serves(capabilities: SurrogateCapabilities) -> list[str]:
    """Return the uses whose requirement ``capabilities`` meet, in the table's order.

    The uses are the table's keys: workflows, and a workflow under a condition that needs
    more (``prediction_scenarios``).
    """
    return [
        name
        for name, requirement in SURROGATE_REQUIREMENTS.items()
        if not missing_capabilities(capabilities, requirement)
    ]


def _has(model: object, *names: str) -> bool:
    """Whether ``model`` (a class or an instance) has a callable of every name."""
    return all(callable(getattr(model, name, None)) for name in names)


def _early_start(model: object) -> bool:
    """Whether ``model`` continues each member's early run (an instance by its protocol)."""
    if isinstance(model, type):
        return _has(model, "early_keys", "early_coordinates", "predict_from_early")
    return isinstance(model, EarlyStartSurrogate)


def _coarse_corrected(model: object) -> bool:
    """Whether ``model`` corrects a coarse forecast (an instance by its protocol)."""
    if isinstance(model, type):
        return _has(model, "coarse_coordinates", "predict_corrected")
    return isinstance(model, CoarseCorrectedSurrogate)


@functools.cache
def _derived_note(plugin: str) -> None:
    """Log once per plugin type that its capabilities were derived (it declares none)."""
    logger.debug("surrogate plugin %s declares no capabilities: derived from its methods", plugin)


def control_variables_of(model: object) -> tuple[str, ...] | None:
    """Return the state's variables ``model`` takes as controls; ``None`` if it does not say.

    Its ``control_variables``. Without the attribute: none for a plugin
    that takes no controls, unknown for one that does.
    """
    if hasattr(model, "control_variables"):
        declared = model.control_variables
        return None if declared is None else tuple(str(name) for name in declared)
    return None if "controls" in capabilities_of(model).inputs else ()


def capabilities_of(model: object) -> SurrogateCapabilities:
    """Return the capabilities of a surrogate plugin's class or of a model (an instance).

    A declared ``capabilities`` is taken as given, except that an instance's structural
    capabilities are read from the instance itself: ``uncertainty`` is whether it has a
    ``predict_std``, ``fields`` whether it has a ``predict_fields`` (``responses`` always:
    every model predicts at keys), and ``early_responses``/``coarse_responses`` whether it
    is an :class:`EarlyStartSurrogate` or a :class:`CoarseCorrectedSurrogate` (an instance
    whose declared inputs would then be empty takes the ``state``). The workflows call
    those methods, so a declaration can neither claim nor hide them (several plugins set
    ``predict_std`` per instance, from their options). One exception: an instance whose own
    declaration (set on the instance, not its class's) leaves out ``fields`` predicts none,
    though its class has a ``predict_fields``: a plugin whose options choose its outputs
    says so there (one that sets its own must list ``fields`` when it predicts them). Ask
    :func:`predicts_fields`, not ``isinstance(model, FieldSurrogate)``.

    A plugin that declares none (one written before declarations: the interface stays
    stable) gets one derived from its methods: ``inputs`` ``{state, controls}``, plus
    ``early_responses`` or ``coarse_responses`` as above; ``outputs`` ``responses``, plus
    ``fields`` with ``predict_fields``; ``uncertainty`` with ``predict_std``; no
    ``extrapolates`` or ``gradients``.
    """
    declared = getattr(model, "capabilities", None)
    early, coarse = _early_start(model), _coarse_corrected(model)
    if not isinstance(declared, SurrogateCapabilities):
        kind = model if isinstance(model, type) else type(model)
        _derived_note(f"{kind.__module__}.{kind.__qualname__}")
        declared = SurrogateCapabilities(
            inputs=frozenset({"state", "controls"}),
            outputs=frozenset({"responses"}),
            uncertainty=_has(model, "predict_std"),
        )
        if _has(model, "predict_fields"):
            declared = replace(declared, outputs=declared.outputs | {"fields"})
    elif isinstance(model, type):
        return declared
    extra = {"early_responses"} if early else set()
    extra |= {"coarse_responses"} if coarse else set()
    if isinstance(model, type):
        return replace(declared, inputs=declared.inputs | extra) if extra else declared
    # An instance: every structural word from the instance itself (every model predicts at
    # keys, so it gives responses), the declaration adding only what structure cannot tell.
    inputs = (declared.inputs - {"early_responses", "coarse_responses"}) | extra
    own = getattr(model, "__dict__", {}).get("capabilities")
    narrowed = isinstance(own, SurrogateCapabilities) and "fields" not in own.outputs
    fields = _has(model, "predict_fields") and not narrowed
    return replace(
        declared,
        inputs=frozenset(inputs or {"state"}),
        outputs=frozenset({"responses", "fields"} if fields else {"responses"}),
        uncertainty=_has(model, "predict_std"),
    )


def equal_columns(
    inputs: Mapping[str, NDArray[np.float64]], names: Sequence[str]
) -> NDArray[np.int64]:
    """Return a label per run, the same for runs whose variables ``names`` are equal.

    ``inputs`` holds ``(size, n_runs)`` arrays; values are compared exactly, every variable
    of ``names`` stacked. Labels count from 0 in the order of the runs. A plugin that leaves
    runs out in its own fit groups them with this, as a build's folds do
    (16).

    Raises
    ------
    ValueError
        If ``names`` is empty: there is nothing to compare.
    """
    if not names:
        raise ValueError("no variable is named to compare the runs by")
    stacked = np.concatenate([np.asarray(inputs[n], dtype=np.float64) for n in names])
    seen: dict[bytes, int] = {}
    # + 0.0: a negative zero is the same value.
    return np.array([seen.setdefault(np.ascontiguousarray(stacked[:, j] + 0.0).tobytes(), len(seen))
                     for j in range(stacked.shape[1])], dtype=np.int64)  # fmt: skip


def fit_fields_of(model: object) -> tuple[str, ...]:
    """Return the state fields a model's fit reads without predicting them (``fit_fields``)."""
    return tuple(getattr(model, "fit_fields", ()))


def predicts_fields(model: object) -> TypeGuard[FieldSurrogate]:
    """Whether a model (an instance) predicts state fields, by :func:`capabilities_of`.

    Not ``isinstance(model, FieldSurrogate)``: that sees the class's method even where the
    instance's options leave the fields out.
    """
    return "fields" in capabilities_of(model).outputs
