"""Surrogate models' use cases: loading a model, building one, checking one.

**Loading** (§2): the plugin named in the manifest is created from the registry
``surrogate_models`` through its ``from_arrays`` (pure: the plugin's own manifest and arrays
in, the fitted model out). The manifest's options are checked against the plugin's declared
options as a configuration's are, and the model must answer exactly the keys the
manifest records.

**Building** (§7, ``apex surrogate build``): a build's configuration names a
history-matching case; its simulator stack, executor and parameterizations are composed
here (:func:`surrogate_case`), the design drawn from the build's stream ``design``
(:func:`draw_design`), the full runs made and the model fitted, bounded and gated by
``workflows/surrogate.py``, and the files written in the build's directory
(``storage/surrogate_directory.py``). A build resumes where it stopped; one whose plugin,
options or gate changed refits on the runs already made.

**Checking** (§7, ``apex surrogate check``): an existing model gated on new full runs, from
a case's prior or a run's posterior; the model file never changes, the verdict goes to
``checks/<id>/``.

**History matching** (§5, phase 3): :func:`surrogate_forecasting` composes what a run with
``[surrogate]`` holds (``workflows/surrogate_forecasts.py``) after the refusals
(:func:`refusals`, :func:`refuse_model`): the model, its local executor, the checks'
tolerances and what a refit needs. Workers load the model by reference
(:func:`fitted_model`, once per process).
"""

import dataclasses
import datetime as dt
import filecmp
import functools
import hashlib
import inspect
import json
import logging
import math
import os
import re
import shutil
import tomllib
import zipfile
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypedDict

import numpy as np
from numpy.typing import NDArray
from pydantic import ValidationError

from apex.algorithms.optimization import optimizers
from apex.algorithms.optimization.protocols import ResponseObjective
from apex.algorithms.surrogates.designs import (
    BUILTIN_PLANS,
    ensemble_design,
    latin_hypercube,
    lhs_design,
    repeated_columns,
    sampled_design,
)
from apex.algorithms.surrogates.domain import (
    check_members,
    check_request,
    refuse_keys_outside,
    refuse_outside,
)
from apex.algorithms.surrogates.gate import gate, reference_scales
from apex.core.case_state import CaseStateReaderFactory, StateWriter
from apex.core.errors import (
    ApexError,
    ConfigError,
    PluginError,
    UnknownPluginError,
    WorkflowError,
    validation_problems,
)
from apex.core.options import holds_text
from apex.core.plugins import (
    executors,
    model_error_models,
    priors,
    simulators,
    surrogate_designs,
    surrogate_models,
)
from apex.core.progress import ProgressReporter
from apex.core.simulation import (
    CaseFileSimulator,
    Executor,
    FieldOperator,
    GeophysicalForwardModel,
    ModelErrorModel,
    SeriesRequest,
    Simulator,
    StateInputModel,
    match_vectors,
)
from apex.core.surrogates import (
    SURROGATE_REQUIREMENTS,
    AdaptiveDesign,
    BuildRefuser,
    BuildRequest,
    BuiltinDesign,
    CoarseCorrectedSurrogate,
    EarlyStartSurrogate,
    LimitedFields,
    RefitOptions,
    SurrogateModel,
    WorkflowRefuser,
    capabilities_of,
    control_variables_of,
    equal_columns,
    fit_fields_of,
    predicts_fields,
    refusal,
)
from apex.core.warn_once import once_per_operation
from apex.domain.case_state import (
    DEFAULT_BYTES_PER_VALUE,
    ReferencePack,
    StateAt,
    parse_state_times,
    state_output_bytes,
)
from apex.domain.config import HistoryMatchConfig, PluginSection, SurrogateRunSection
from apex.domain.observations import DataKey, ObservationSet
from apex.domain.optimization import OptimizationConfig
from apex.domain.prediction import PredictionSurrogateSection
from apex.domain.state import StateLayout, StateVariable
from apex.domain.surrogate import (
    FOLDS_BY_MODEL_NOTE,
    FOLDS_NOTE,
    STORED_PLANS,
    BuildCost,
    CoarseSection,
    DesignSection,
    DomainSummary,
    FitRecord,
    GateResult,
    GateTolerances,
    SnapshotProvenance,
    SnapshotReference,
    SnapshotSet,
    SurrogateBuildPlan,
    SurrogateBuildSummary,
    SurrogateCheckSummary,
    SurrogateConfig,
    SurrogateManifest,
    SurrogateSeries,
    TrainingDomain,
    field_time_position,
    key_document,
    one_value_each,
    time_position,
)
from apex.services import composition
from apex.services import optimization as optimization_services
from apex.services.chosen_runs import (
    SNAPSHOTS_PLAN,
    ChosenSnapshots,
    check_chosen,
    choose,
    read_chosen,
)
from apex.services.identity import code_version, tree_hash
from apex.services.plugins import check_options, option_roles
from apex.simulation.deck import deck_layout, restart_schedule
from apex.simulation.geophysics import GeophysicsSimulator
from apex.simulation.model_error import ModelErrorSimulator
from apex.simulation.predicted_case import SATURATION_NAMES
from apex.simulation.reference_pack import (
    collect_pack,
    has_record,
    recorded_runs,
    snapshot_states,
)
from apex.simulation.sensitivity import SensitivityRun
from apex.simulation.state_fields import (
    ACTIVITY_COMPLETE,
    CellGraphRecorder,
    StateFieldModel,
    begin_activity,
    field_keys,
    read_activity,
    split_fields,
)
from apex.simulation.surrogate import SurrogateSimulator
from apex.storage import provenance
from apex.storage.inputs import read_observation_section
from apex.storage.locks import exclusive, serialized
from apex.storage.run_directory import SURROGATE, RunDirectory
from apex.storage.run_results import RunResults
from apex.storage.run_store import RunStore, StoredRun
from apex.storage.surrogate_directory import (
    ACTIVE_CELLS,
    BUILD_FINGERPRINT,
    CHECK,
    CHECK_FINGERPRINT,
    FIELDS_CONNECTIVITY,
    FOLDS_RECORD,
    GATE,
    MODEL,
    PACK_RECORD,
    SNAPSHOTS,
    SUMMARY,
    StoredDesign,
    SurrogateDirectory,
    constant_snapshot_inputs,
    load_snapshots,
    snapshots_digest,
)
from apex.storage.surrogate_files import (
    cost_path,
    read_cost,
    read_reference_pack,
    read_surrogate,
    write_cost,
    write_surrogate,
)
from apex.workflows.geophysics import GeophysicsModel
from apex.workflows.history_matching import RandomStreams
from apex.workflows.parameterization import PropertyMap, parameterized
from apex.workflows.predicted_geophysics import PredictedGeophysics, is_constant_value
from apex.workflows.prediction import PredictionSurrogate
from apex.workflows.simulated_objective import SimulatedObjective
from apex.workflows.surrogate import (
    DerivedData,
    FitOutcome,
    FoldPrediction,
    MembersOutcome,
    RunModels,
    check_success,
    column_objectives,
    early_data,
    fit_and_gate,
    fit_folds_and_gate,
    fold_split,
    fold_split_by_model,
    gated_rows,
    relative_datatypes,
    run_members,
    with_derived,
)
from apex.workflows.surrogate_forecasts import ActiveModel, SurrogateForecasting
from apex.workflows.surrogate_optimization import (
    ActiveSurrogate,
    InsideCheck,
    SurrogateObjective,
    SurrogateRefitter,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LoadedSurrogate:
    """A fitted surrogate ready to predict, with what its files say about it."""

    path: Path
    model: SurrogateModel
    manifest: SurrogateManifest
    domain: TrainingDomain
    identity: str


def current_options(plugin: str, options: Mapping[str, object]) -> dict[str, object]:
    """Return a manifest's options without those its plugin has retired.

    A plugin lists in ``retired_options`` the options it no longer takes but older
    manifests still name (e.g. a setting that became a run-time one), so that those models
    load and refit; the rest are checked against the plugin's options as before.
    """
    retired = frozenset(getattr(surrogate_models.factory(plugin), "retired_options", ()))
    dropped = sorted(set(options) & retired)
    if dropped:
        logger.info(
            "retired surrogate options ignored",
            extra={"event": "surrogate_retired_options", "plugin": plugin, "options": dropped},
        )
    return {k: v for k, v in options.items() if k not in retired}


def load_surrogate(path: Path, *, identity: str | None = None) -> LoadedSurrogate:
    """Load the surrogate whose manifest is ``path``.

    Parameters
    ----------
    path
        The manifest (``.json``); its arrays are beside it.
    identity
        The identity expected (e.g. a run's recorded one); ``None`` accepts any.

    Raises
    ------
    ConfigError
        If the files are refused (``storage.surrogate_files.read_surrogate``), the options are
        not the plugin's, or the model does not answer the manifest's keys.
    UnknownPluginError
        If no plugin of that name is registered.
    PluginError
        If the plugin cannot be loaded from arrays.
    """
    stored = read_surrogate(path, identity=identity)
    manifest = stored.manifest
    factory = surrogate_models.factory(manifest.plugin)
    problems = check_options(
        "surrogate_models", manifest.plugin, current_options(manifest.plugin, manifest.options)
    )
    if problems:
        raise ConfigError(
            f"the surrogate {Path(path).name} names options its plugin {manifest.plugin!r} "
            "does not take: " + "; ".join(problems)
        )
    from_arrays = getattr(factory, "from_arrays", None)
    if not callable(from_arrays):
        raise PluginError(f"the surrogate plugin {manifest.plugin!r} has no from_arrays")
    model = from_arrays(manifest.model, stored.arrays)
    if not isinstance(model, SurrogateModel):
        raise PluginError(
            f"the surrogate plugin {manifest.plugin!r} did not give a surrogate model"
        )
    if tuple(model.keys) != manifest.data_keys():
        raise ConfigError(
            f"the surrogate {Path(path).name}: its plugin answers other keys than its manifest "
            "records"
        )
    return LoadedSurrogate(
        path=Path(path),
        model=model,
        manifest=manifest,
        domain=manifest.training_domain(),
        identity=stored.identity,
    )


# =================================================================== the workflow (§7)

#: The build's random streams, spawned from ``[surrogate] seed`` in this order.
#: ``folds`` (appended last, so the others' seeds are unchanged) is the parent of the
#: per-fold fit generators of a build validated by folds (:func:`fold_stream`).
BUILD_STREAMS = ("design", "surrogate", "design_fit", "folds")

#: The build's subfolder of the coarse stack's runs.
COARSE = "coarse"

#: Simulators whose runs a surrogate cannot stand in for ("Refused").
REFUSED_SIMULATORS = {
    "intersect_visage": "its coupling reads each step's restart files",
    "ert": "ERT runs a case's members in batches; build from the native case (apex ert convert)",
}


def build_streams(seed: int) -> dict[str, np.random.Generator]:
    """Return the build's streams, one per name of :data:`BUILD_STREAMS`, from ``seed``."""
    children = np.random.SeedSequence(seed).spawn(len(BUILD_STREAMS))
    return {
        name: np.random.default_rng(child)
        for name, child in zip(BUILD_STREAMS, children, strict=True)
    }


def fold_stream(seed: int, fold: int) -> np.random.Generator:
    """Return fold ``fold``'s fit generator in a build validated by folds.

    The ``fold``-th child of the build's stream ``folds`` (``SeedSequence(seed)``'s child at
    its index in :data:`BUILD_STREAMS`, spawned ``fold + 1`` times): each fold's draws are
    its own, whatever folds were fitted before, so a fold fitted on resume is the one an
    uninterrupted build fits.
    """
    index = BUILD_STREAMS.index("folds")
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(index, fold)))


def load_surrogate_config(path: Path, *, place: bool = True) -> SurrogateConfig:
    """Read and validate a build's configuration, resolving its relative paths.

    ``place``: give a build without ``output_dir`` its folder beside the file (the CLI's
    ``runs/<name>``); the service places it itself (decision 2).

    Raises
    ------
    ConfigError
        If the file cannot be read or does not match the schema.
    """
    try:
        raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise ConfigError(f"cannot read the surrogate configuration {path}: {error}") from error
    try:
        config = SurrogateConfig.model_validate(raw)
    except ValidationError as error:
        raise ConfigError(
            f"invalid surrogate configuration {path}:\n{validation_problems(error)}"
        ) from error
    return resolve_surrogate_config(config, Path(path).resolve().parent, place=place)


def resolve_surrogate_config(
    config: SurrogateConfig, base: Path, *, place: bool = True
) -> SurrogateConfig:
    """Return ``config`` with its paths resolved against ``base`` and its output folder set.

    ``place=False`` leaves a missing ``output_dir`` unset (the service places it).
    """

    def resolve(value: Path) -> Path:
        return value if value.is_absolute() else (base / value).resolve()

    section = config.surrogate
    design = config.design
    execution = config.execution
    if execution is not None:
        execution = execution.model_copy(update={"options": {
            key: str(resolve(Path(value)))
            if key.endswith(composition.PATH_OPTION_SUFFIXES) and isinstance(value, str)
            else value
            for key, value in execution.options.items()
        }})  # fmt: skip
    # The plugin's options naming files are resolved as every plugin's are (the convention:
    # options named *_file, *_dir or *_path, against the configuration's folder).
    # Not through symbolic links: a model records them relative to itself, as written.
    options = {
        key: os.path.abspath(base / value) if _is_path_option(key, value) else value
        for key, value in section.options.items()
    }
    return config.model_copy(update={
        "surrogate": section.model_copy(update={
            "output_dir": None if section.output_dir is None and not place
            else resolve(section.output_dir or Path("runs") / section.name),
            "options": options}),
        "case": config.case.model_copy(update={"config_file": resolve(config.case.config_file)}),
        "design": design.model_copy(update={
            "ensemble_file": design.ensemble_file and resolve(design.ensemble_file),
            "run_dir": None if design.run_dir is None else resolve(design.run_dir),
            "store_dir": None if design.store_dir is None else resolve(design.store_dir),
            "snapshots_file": design.snapshots_file and resolve(design.snapshots_file),
            "runs_file": design.runs_file and resolve(design.runs_file),
            # A plan's options naming files are resolved as every plugin's.
            "options": {
                key: os.path.abspath(base / str(value)) if _is_path_option(key, value) else value
                for key, value in design.options.items()
            },
        }),
        "execution": execution,
        "coarse": None if config.coarse is None else config.coarse.model_copy(update={
            "options": {
                key: os.path.abspath(base / str(value)) if _is_path_option(key, value) else value
                for key, value in config.coarse.options.items()
            },
            "parameterizations": [
                p.model_copy(update={"options": {
                    key: os.path.abspath(base / str(value)) if _is_path_option(key, value)
                    else value
                    for key, value in p.options.items()
                }})
                for p in config.coarse.parameterizations
            ],
        }),
    })  # fmt: skip


def _is_path_option(key: str, value: object) -> bool:
    return key.endswith(composition.PATH_OPTION_SUFFIXES) and isinstance(value, str)


def options_relative_to(options: Mapping[str, object], folder: Path) -> dict[str, object]:
    """Return a plugin's options with those naming files relative to ``folder``.

    A model's manifest records them so (a model's folder, ``folder``), so that its identity
    does not depend on where the build ran: a build and its case files moved together keep
    the model's identity, and a refit finds them again (:func:`options_resolved_in`).
    """
    return {
        key: os.path.relpath(os.path.abspath(str(value)), os.path.abspath(folder))
        if _is_path_option(key, value)
        else value
        for key, value in options.items()
    }


def options_resolved_in(options: Mapping[str, object], folder: Path) -> dict[str, object]:
    """Return a manifest's options with those naming files resolved against ``folder``.

    The inverse of :func:`options_relative_to`; absolute paths (models written before
    2026-11-02) are kept as they are. Both work on the paths as written, never following
    symbolic links, so that a link moved with the model still points where it did.
    """
    return {
        key: os.path.abspath(folder / str(value)) if _is_path_option(key, value) else value
        for key, value in options.items()
    }


def _digest(document: object) -> str:
    return hashlib.sha256(
        json.dumps(document, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


def _with_contents(value: object) -> object:
    """Return a JSON value with every existing file or folder it names replaced by a digest.

    A file by its SHA-256, a folder by its input files' (``services.identity.tree_hash``:
    outputs and hidden files left out). Strings that name nothing on disk stay as they are.
    """
    if isinstance(value, dict):
        return {k: _with_contents(v) for k, v in sorted(value.items())}
    if isinstance(value, list):
        return [_with_contents(v) for v in value]
    if isinstance(value, str) and ("/" in value or value.endswith((".npz", ".npy", ".csv"))):
        path = Path(value)
        if path.is_file():
            return {"file_sha256": provenance.file_hash(path)}
        if path.is_dir():
            # A folder (a deck's case_dir, say) by the content of its input files, as run
            # identity hashes a model folder: a copied case is the same case.
            return {"dir_sha256": tree_hash(path)}
    return value


def stack_provenance(
    case: HistoryMatchConfig | OptimizationConfig, simulator: Simulator
) -> SnapshotProvenance:
    """Return what names a case's simulator stack, as a model records it.

    ``options_digest``: the simulator's options, with the content of every file they name;
    ``deck_digest``: the deck template's folder (its includes), as run identity hashes it;
    ``case_digest``: what else maps the simulator's inputs to its answers
    (``[geophysics]``; ``[model_error]`` never: a surrogate stands for the deck alone,
    ``g``, and a case's model error is left out, ``model_error_left_out``; with the
    digest of a case without one, as before). Paths do not count,
    contents do: every file and folder an option names (one with ``/`` in it, or a data
    file's suffix) is hashed by its content, so a copied case is the same case. A path
    given without a separator, or a file a deck reads through a path written inside it (not
    an option), is not followed: such a change is seen only through the deck template's
    folder digest.
    """
    assert case.simulator is not None  # an optimization without one is refused before
    options = json.loads(case.simulator.model_dump_json())["options"]
    template = case.simulator.options.get("deck_template_file")
    version = getattr(simulator, "version", None)
    left_out = isinstance(case, HistoryMatchConfig) and case.model_error is not None
    return SnapshotProvenance(
        simulator=case.simulator.name,
        simulator_version=None if not callable(version) else _version(version),
        options_digest=_digest(_with_contents(options)),
        deck_digest=None if template is None else tree_hash(Path(str(template)).parent),
        case_digest=case_digest(case),
        apex_commit=code_version()["commit"],
        model_error_left_out=left_out,
    )


def case_digest(case: HistoryMatchConfig | OptimizationConfig, *, geophysics: bool = True) -> str:
    """Return a stack's ``case_digest`` (:func:`stack_provenance`).

    ``geophysics=False`` leaves ``[geophysics]`` out, as ``[model_error]`` always is: the
    digest of a run whose ``[geophysics]`` data a surrogate's predicted fields give, which
    the surrogate (built on the flow stack alone) is compared with.
    """
    # An optimization has neither section: its case digest is that of an empty document.
    if not isinstance(case, HistoryMatchConfig):
        return _digest(_with_contents({}))
    update: dict[str, object] = {"model_error": None}
    if not geophysics:
        update["geophysics"] = None
    elif case.geophysics is not None:
        # Read only on predicted fields, so no part of what the deck's runs give.
        update["geophysics"] = case.geophysics.model_copy(update={"static_from_state": {}})
    document = json.loads(
        case.model_copy(update=update).model_dump_json(include={"geophysics", "model_error"})
    )
    return _digest(_with_contents(document))


def _version(version: Callable[[], object]) -> str | None:
    try:
        value = version()
    except (ApexError, OSError):
        return None
    return None if value is None else str(value)


@dataclass(frozen=True)
class SurrogateCase:
    """A case as a build runs it: its stack, its keys and where its runs go.

    Attributes
    ----------
    config
        The case's history-matching or optimization configuration (resolved).
    layout
        Its state layout: designs are drawn in state space.
    properties
        Its parameterizations: what maps a member's state to the surrogate's inputs.
    input_layout
        The surrogate's inputs (the properties the simulator reads).
    keys
        The keys the surrogate answers.
    variances
        ``(n_keys,)``, their observation errors' variances, for a gate against them;
        ``None`` for relative errors.
    simulator
        The stack, given the state (its parameterizations applied).
    executor
        Where the full runs go.
    provenance
        The stack's provenance (without the design's plan and seed).
    fields, field_times, field_cells
        The state fields every run also saves, the dates and the cells.
    objective
        An optimization's response objective, when the keys are its responses: the gate
        ranks the held-out runs' objectives too.
    realizations
        An optimization's ``[model]`` arrays ``(n_values, n_realizations)`` by name (robust
        optimization): a design member ``m`` is given realization ``m mod n_realizations``.
    run_sections
        The configuration's sections that fix its runs (the build's fingerprint).
    gradients
        Whether every run also returns its values' derivatives with respect to its inputs
        (``SnapshotSet.gradients``), for a plugin with ``uses_gradients``.
    """

    config: HistoryMatchConfig | OptimizationConfig
    layout: StateLayout
    properties: PropertyMap
    input_layout: StateLayout
    keys: tuple[DataKey, ...]
    variances: NDArray[np.float64] | None
    simulator: Simulator
    executor: Executor
    provenance: SnapshotProvenance
    coarse_simulator: Simulator | None = None
    coarse_config: HistoryMatchConfig | OptimizationConfig | None = None
    fields: tuple[str, ...] = ()
    field_times: tuple[str, ...] = ()
    field_cells: int = 0
    #: About how many bytes a run's files take per field value (``None``: the
    #: simulator leaves no state files).
    field_bytes_per_value: float | None = None
    objective: ResponseObjective | None = None
    realizations: Mapping[str, NDArray[np.float64]] = dataclasses.field(default_factory=dict)
    #: Every run also returns its sensitivities (a plugin with ``uses_gradients``):
    #: ``simulator`` is wrapped in :class:`~apex.simulation.sensitivity.SensitivityRun`.
    gradients: bool = False
    run_sections: tuple[str, ...] = ()
    #: Responses every run also returns for the plugin's fit only (``[case] fit_only``; ADR
    #: 0073 revision 8): after the keys and the fields in ``run_keys``, never gated.
    fit_only_keys: tuple[DataKey, ...] = ()
    #: The case's ``[[field_responses]]`` data, gated from the fields.
    derived: DerivedData | None = None

    @property
    def optimization(self) -> bool:
        """Whether the case is an optimization's (its design is over its controls)."""
        return isinstance(self.config, OptimizationConfig)

    @property
    def history_matching(self) -> HistoryMatchConfig:
        """The case's history-matching configuration (refused for an optimization's).

        Raises
        ------
        ConfigError
            If the case is an optimization's.
        """
        if not isinstance(self.config, HistoryMatchConfig):
            raise ConfigError(
                "this needs a history-matching case (a prior, observations); the case is an "
                "optimization's"
            )
        return self.config

    def objective_of(self) -> Callable[[NDArray[np.float64]], NDArray[np.float64]] | None:
        """Return the objective of one column of outputs, when the keys are its responses."""
        objective = self.objective
        if objective is None:
            return None
        return lambda column: np.asarray(objective.evaluate(column), dtype=np.float64)

    def with_realizations(
        self, ids: Sequence[int], controls: Mapping[str, NDArray[np.float64]]
    ) -> dict[str, NDArray[np.float64]]:
        """Return design blocks: ``controls`` ``{name: (size, n)}`` and each member's model.

        Member ``ids[j]`` gets realization ``ids[j] mod n_realizations`` (none: unchanged).
        """
        blocks = {k: np.ascontiguousarray(v) for k, v in controls.items()}
        if not self.realizations:
            return blocks
        width = next(iter(self.realizations.values())).shape[1]
        columns = np.asarray([int(m) % width for m in ids], dtype=np.int64)
        for name, array in self.realizations.items():
            blocks[name] = np.ascontiguousarray(array[:, columns])
        return blocks

    @property
    def run_keys(self) -> tuple[DataKey, ...]:
        """The keys each full run answers: the surrogate's, the fields', the fit-only ones."""
        fields = field_keys(self.fields, self.field_times, self.field_cells) if self.fields else ()
        return (*self.keys, *fields, *self.fit_only_keys)


def _refuse(case: HistoryMatchConfig) -> None:
    if case.model_error is not None:
        # A build's own case has its model error left out (_deck_alone); what reaches here
        # is a run's (plan "run") or a coarse stack's.
        raise ConfigError(
            "a surrogate learns the deck alone (g), and this run's stored forecasts are the "
            "deck with its model error (g + r): build from the case instead ([case] "
            "config_file)"
        )
    name = case.simulator.name
    if name in REFUSED_SIMULATORS:
        raise ConfigError(f"a surrogate cannot stand in for {name!r}: {REFUSED_SIMULATORS[name]}")
    if case.execution.name == "ert":
        raise ConfigError("the 'ert' executor runs ERT's batches; use another [execution]")


def _deck_alone(case: HistoryMatchConfig) -> HistoryMatchConfig:
    """Return ``case`` without its model error: the deck alone, ``g``.

    The ``[model_error]`` section goes, and with it the model's parameters: its state
    variable and that variable's prior. A surrogate learns the deck; a run adds the model
    error back on the surrogate's block states. A case without model error is returned as
    it is.

    Raises
    ------
    ConfigError
        If the model is unknown, or its parameters are drawn in a prior group with others.
    """
    section = case.model_error
    if section is None:
        return case
    try:
        name = str(model_error_models.create(section.name, **section.options).state_variable)
    except (PluginError, TypeError, ValueError) as error:
        raise ConfigError(f"[model_error]: {error}") from error
    grouped = [g for g, group in case.prior.groups.items() if name in group.variables]
    if grouped:
        raise ConfigError(
            f"[model_error]'s parameters {name!r} are drawn with others in the prior group "
            f"{grouped[0]!r}: a surrogate cannot leave them out"
        )
    variables = [v for v in case.state.variables if v.name != name]
    if not variables:
        raise ConfigError(f"the case's state is only [model_error]'s parameters {name!r}")
    return case.model_copy(update={
        "model_error": None,
        "state": case.state.model_copy(update={"variables": variables}),
        "prior": case.prior.model_copy(update={
            "variables": {k: v for k, v in case.prior.variables.items() if k != name}
        }),
    })  # fmt: skip


def _input_layout(layout: StateLayout, properties: PropertyMap) -> StateLayout:
    """Return the layout of the surrogate's inputs: the state, or the properties."""
    if properties.identity:
        return layout
    one = {v.name: np.zeros(v.size) for v in layout.variables}
    sizes = {name: int(np.asarray(value).size) for name, value in properties.member(one).items()}
    return StateLayout(
        [StateVariable(name, sizes[name], grid=properties.grids.get(name))
         for name in properties.names]
    )  # fmt: skip


def _input_sizes(config: HistoryMatchConfig, layout: StateLayout | None) -> dict[str, int]:
    """Return the values a case's deck reads, by name, with their sizes."""
    layout = composition.build_layout(config) if layout is None else layout
    properties = PropertyMap(composition.build_parameterizations(config), layout)
    return {v.name: v.size for v in _input_layout(layout, properties).variables}


def case_keys(
    case: HistoryMatchConfig | OptimizationConfig, outputs: object
) -> tuple[tuple[DataKey, ...], NDArray[np.float64] | None]:
    """Return a build's keys and, for the case's observations, their variances.

    An optimization's are its objective's response keys (``responses``) or listed series,
    always gated by relative errors.

    Raises
    ------
    ConfigError
        If the case transforms field data that would be gated, or a key's time is neither
        a step index nor an ISO date, or the outputs do not suit the kind of case.
    """
    if isinstance(case, OptimizationConfig):
        if outputs == "observations":
            raise ConfigError(
                "the case is an optimization, which has no observations: [case] outputs = "
                "'responses' (its objective's response keys) or { vectors, times }"
            )
        if outputs == "responses":
            keys = tuple(optimization_services.response_objective(case).response_keys())
        else:
            assert isinstance(outputs, SurrogateSeries)
            keys = tuple(DataKey(t, v) for v in outputs.vectors for t in outputs.times)
        check_key_times(keys)
        return keys, None
    if outputs == "responses":
        raise ConfigError(
            "[case] outputs = 'responses' are an optimization's objective's keys; the case is "
            "a history-matching configuration: use 'observations' or { vectors, times }"
        )
    if outputs == "observations":
        observations = read_observation_section(case.observations)
        keys = observations.keys
        variances: NDArray[np.float64] | None = np.asarray(observations.variances, np.float64)
        if case.data_transforms and any(key.index is not None for key in keys):
            # The gate would compare field data in raw space, where their
            # errors are not the method's; refused until that is tested.
            raise ConfigError(
                "the case transforms its field data ([[data_transforms]]): a surrogate of "
                "them is gated in the raw space, which is not the method's; list scalar "
                "outputs ([case] outputs = { vectors, times })"
            )
    else:
        assert isinstance(outputs, SurrogateSeries)
        keys = tuple(DataKey(t, v) for v in outputs.vectors for t in outputs.times)
        variances = None
    check_key_times(keys)
    return tuple(keys), variances


def check_key_times(keys: Sequence[DataKey]) -> None:
    """Refuse keys whose times the domain cannot bound.

    Raises
    ------
    ConfigError
        If a time is neither a step index nor an ISO date.
    """
    bad = []
    for key in keys:
        try:
            time_position(key.time)
        except ValueError:
            bad.append(key.time)
    if bad:
        raise ConfigError(
            "a surrogate's keys need times that are step indices or ISO dates (its domain "
            f"bounds them in time), got {sorted(set(bad))[:5]}"
        )


def surrogate_case(
    case: HistoryMatchConfig | OptimizationConfig,
    keys: Sequence[DataKey],
    variances: NDArray[np.float64] | None,
    *,
    execution: PluginSection | None,
    output_dir: Path,
    coarse: CoarseSection | None = None,
    fields: Sequence[str] = (),
    field_times: Sequence[str] = (),
    field_cells: int | None = None,
    field_plugin: str | None = None,
    field_region: str | None = None,
    connectivity_file: Path | None = None,
    record: Callable[[Simulator, Executor], Simulator] | None = None,
    derived: DerivedData | None = None,
    reference_pack: bool | None = False,
) -> SurrogateCase:
    """Compose the stack a build (or a check) runs, from the case's configuration.

    ``record(simulator, executor)`` wraps the stack's innermost simulator first, before
    fields and the parameterizations (the run store's recorder,
    ``services.run_store.recording``, given the executor that runs the members); it is
    refused with an executor that runs whole stacks elsewhere (the ssh executor's remote
    mode), whose files never come back, and for optimizations (not recorded yet).
    ``None``: as before.

    ``keys`` are what the full runs answer (:func:`case_keys`), ``variances`` their
    observation errors' for a gate against them (``None``: relative errors).
    ``field_plugin`` is the surrogate the fields are saved for: whether it needs a
    structured grid (:func:`field_reader`); ``field_region`` the region of a multi-region
    case they are read from; ``connectivity_file`` where the first run writes its mesh and
    cell graph for a plugin with ``uses_connectivity``, with or
    without fields (:func:`_cell_graph_stack`), ``None``: not written. ``derived`` is the
    field-response data computed from ``fields`` (:func:`derived_data`), not among ``keys``.
    ``reference_pack`` is ``[case]``'s: whether the runs whose fields are read are recorded
    for the model's reference pack (``None``: when they can be).

    Raises
    ------
    ConfigError
        If the case is refused, a plugin is unknown or refuses its options, or
        the keys cannot be bounded in time.
    """
    if isinstance(case, OptimizationConfig):
        if record is not None:
            raise ConfigError("the run store does not record an optimization's runs yet")
        if fields:
            raise ConfigError(
                "a surrogate of an optimization takes no [case] fields yet ("
                "its keys are the objective's responses)"
            )
        # a coarse stack, a separate coarse deck, for a coarse-corrected
        # surrogate of the optimization.
        return _optimization_case(case, keys, execution=execution, coarse=coarse)
    # a case's model error is left out of a build, which simulates the
    # deck alone (g); a run may add the model error back on the surrogate.
    left_out = case.model_error is not None
    case = _without_field_responses(_deck_alone(case), keys)
    _refuse(case)
    if execution is not None:
        case = case.model_copy(update={"execution": execution})
    case = composition.executor_defaults(
        case.model_copy(update={"run": case.run.model_copy(update={"output_dir": output_dir})})
    )
    layout = composition.build_layout(case)
    try:
        stack = composition.forecast_stack(case, layout)
        properties = PropertyMap(composition.build_parameterizations(case), layout)
        executor = executors.create(case.execution.name, **case.execution.options)
        inner, cells, per_value = stack.simulator, 0, None
        if record is not None:
            if getattr(executor, "remote", False):
                raise ConfigError(
                    "the run store records runs whose files come back to this machine: the "
                    "ssh executor's remote mode runs whole stacks on the hosts; use "
                    'mode = "files"'
                )
            inner = record(inner, executor)
        if fields and getattr(executor, "remote", False):
            raise ConfigError(
                "[case] fields with an executor that runs members whole on other hosts: the "
                "hosts' stack does not read the state fields; use the executor's other mode "
                '(mode = "files")'
            )
        if fields:
            # The region, the connectivity file and the operators only when there are any. The
            # active cells always: a later map may need them.
            named = _FieldStackOptions()
            if field_region is not None:
                named["region"] = field_region
            if connectivity_file is not None:
                named["connectivity_file"] = connectivity_file
            if derived is not None:
                named["operators"] = derived.operators
            named["activity_dir"] = Path(output_dir) / ACTIVE_CELLS
            if reference_pack is not False:
                named["pack_dir"] = Path(output_dir) / PACK_RECORD
                named["pack_required"] = reference_pack is True
            inner, cells, per_value = _field_stack(
                case, inner, fields, field_times, field_cells, field_plugin, **named,
            )  # fmt: skip
        elif connectivity_file is not None:
            # No fields, but a plugin that takes the runs' cell graph.
            inner = _cell_graph_stack(case, inner, connectivity_file, executor)
        simulator = parameterized(inner, properties)
        composition.check_executor(executor, simulator)
        composition.prepare_remote(executor, simulator, case)
    except (TypeError, ValueError, PluginError) as error:
        raise ConfigError(f"invalid case for a surrogate: {error}") from error
    provenance_ = stack_provenance(case, stack.simulator).model_copy(
        update={"model_error_left_out": left_out, "field_region": field_region if fields else None}
    )
    coarse_simulator, coarse_config = None, None
    if coarse is not None:
        built = coarse_stack(case, coarse, layout, executor)
        coarse_simulator, coarse_config = built.simulator, built.config
        provenance_ = provenance_.model_copy(update={"coarse": built.provenance})
    return SurrogateCase(
        config=case,
        layout=layout,
        properties=properties,
        input_layout=_input_layout(layout, properties),
        keys=tuple(keys),
        variances=variances,
        simulator=simulator,
        executor=executor,
        provenance=provenance_,
        coarse_simulator=coarse_simulator,
        coarse_config=coarse_config,
        fields=tuple(str(f).upper() for f in fields),
        field_times=tuple(field_times),
        field_cells=cells,
        field_bytes_per_value=per_value,
        run_sections=_RUN_SECTIONS,
        derived=derived,
    )


#: An optimization's sections that fix its runs: what each member is given (its controls'
#: blocks and bounds, the model arrays, the parameterizations) and what runs it.
_OPTIMIZATION_RUN_SECTIONS = ("controls", "model", "parameterizations", "simulator")


def _optimization_case(
    case: OptimizationConfig,
    keys: Sequence[DataKey],
    *,
    execution: PluginSection | None,
    coarse: CoarseSection | None = None,
) -> SurrogateCase:
    """Compose the stack an optimization's surrogate is built (or checked) on.

    The design is over the controls (with ``[model]`` arrays, each member is given one
    realization); the surrogate's inputs are what the simulations are given, through the
    optimization's ``[[parameterizations]]``. The objective ranks the held-out runs when the
    keys are its response keys. With ``coarse``, every design member also runs on the
    optimization's coarse stack (:func:`optimization_coarse_stack`).

    Raises
    ------
    ConfigError
        If the optimization has no simulator, a plugin is unknown or refuses its options, or
        the coarse stack is refused.
    """
    if case.simulator is None:
        raise ConfigError(
            "the optimization's objective is analytic (no [simulator]): a surrogate stands in "
            "for a simulator"
        )
    if case.simulator.name in REFUSED_SIMULATORS:
        raise ConfigError(
            f"a surrogate cannot stand in for {case.simulator.name!r}: "
            f"{REFUSED_SIMULATORS[case.simulator.name]}"
        )
    section = execution or case.execution
    if section.name == "ert":
        raise ConfigError("the 'ert' executor runs ERT's batches; use another [execution]")
    model = optimization_services.model_arrays(case)
    properties = optimization_services.control_properties(case, model)
    layout = optimization_services.control_layout(case, model)
    try:
        raw = simulators.create(case.simulator.name, **case.simulator.options)
        executor = executors.create(section.name, **section.options)
        simulator = raw if properties.identity else parameterized(raw, properties)
        composition.check_executor(executor, simulator)
    except (TypeError, ValueError, PluginError) as error:
        raise ConfigError(f"invalid case for a surrogate: {error}") from error
    objective = optimization_services.response_objective(case)
    responses = tuple(objective.response_keys())
    provenance_ = stack_provenance(case, raw)
    coarse_simulator, coarse_config = None, None
    if coarse is not None:
        built = optimization_coarse_stack(case, coarse, model, executor)
        coarse_simulator, coarse_config = built.simulator, built.config
        provenance_ = provenance_.model_copy(update={"coarse": built.provenance})
    return SurrogateCase(
        config=case.model_copy(update={"execution": section}),
        layout=layout,
        properties=properties,
        input_layout=_input_layout(layout, properties),
        keys=tuple(keys),
        variances=None,
        simulator=simulator,
        executor=executor,
        provenance=provenance_,
        coarse_simulator=coarse_simulator,
        coarse_config=coarse_config,
        # Ranked only when the keys are exactly what the objective reads.
        objective=objective if tuple(keys) == responses else None,
        realizations={k: np.ascontiguousarray(v) for k, v in model.items()},
        run_sections=_OPTIMIZATION_RUN_SECTIONS,
    )


class _FieldStackOptions(TypedDict, total=False):
    """The keywords :func:`_field_stack` is given only when they are named."""

    region: str
    connectivity_file: Path
    operators: Mapping[str, FieldOperator]
    activity_dir: Path
    pack_dir: Path
    pack_required: bool


@dataclass(frozen=True)
class ObservedOutputs:
    """A build's outputs with ``[[field_responses]]`` taken apart (:func:`derived_data`).

    Attributes
    ----------
    keys, variances
        The outputs the surrogate answers itself.
    fields, field_times
        The state fields every run saves: the configuration's and those the responses read.
    derived
        The responses' data, or ``None``.
    """

    keys: tuple[DataKey, ...]
    variances: NDArray[np.float64] | None
    fields: tuple[str, ...]
    field_times: tuple[str, ...]
    derived: DerivedData | None


def derived_data(
    case: HistoryMatchConfig | OptimizationConfig,
    keys: Sequence[DataKey],
    variances: NDArray[np.float64] | None,
    fields: Sequence[str] = (),
    field_times: Sequence[str] = (),
) -> ObservedOutputs:
    """Take a case's ``[[field_responses]]`` data out of its outputs.

    The surrogate learns the state fields they are computed from, so one model serves other
    maps of the same fields and times. ``fields`` and ``field_times`` are the configuration's;
    those the responses need are added.

    Raises
    ------
    ConfigError
        If an operator is refused, the data are to be gated without observation errors, or
        a map has the name of single values.
    """
    listed = tuple(str(f).upper() for f in fields)
    plain = ObservedOutputs(tuple(keys), variances, listed, tuple(field_times), None)
    if not isinstance(case, HistoryMatchConfig):
        return plain
    answered = {section.datatype for section in case.field_responses}
    mine = [i for i, k in enumerate(keys) if k.index is not None and k.datatype in answered]
    if not mine:
        return plain
    if variances is None:
        raise ConfigError("[[field_responses]] data are gated by their observation errors")
    if shared := sorted(answered & {k.datatype for k in keys if k.index is None}):
        # The gate judges by datatype: one entry for both, where each could fail the other.
        raise ConfigError(
            f"[[field_responses]] answer {', '.join(shared)}, which the observations' file holds "
            "single values of too: a surrogate's gate cannot tell them apart, so rename one"
        )
    model = composition.build_field_responses(case)
    if model is None:
        raise ConfigError("[[field_responses]] have no operator to compute them")
    operators = model.operators
    composition.check_field_responses(
        keys, {name: o.size for name, o in operators.items()}, "[[field_responses]]"
    )
    needed = sorted({f for o in operators.values() for f in o.fields})
    times = {field_time_position(t): t for t in field_times}
    for i in mine:
        times.setdefault(field_time_position(keys[i].time), keys[i].time)
    if len({axis for axis, _ in times}) > 1:
        raise ConfigError(
            "[case] field_times and the [[field_responses]] times must all be dates or all seconds"
        )
    rest = [i for i in range(len(keys)) if i not in set(mine)]
    return ObservedOutputs(
        keys=tuple(keys[i] for i in rest),
        variances=np.ascontiguousarray(variances[rest]),
        fields=(*listed, *(f for f in needed if f not in listed)),
        field_times=tuple(times[p] for p in sorted(times)),
        derived=DerivedData(
            operators=operators,
            keys=tuple(keys[i] for i in mine),
            variances=np.ascontiguousarray(variances[mine]),
            reported=frozenset(needed) - frozenset(listed),
            signatures=_signatures(case, [keys[i] for i in mine]),
        ),
    )


def _signatures(case: HistoryMatchConfig, keys: Sequence[DataKey]) -> dict[str, str]:
    """Return what ``GateResult.responses`` records: each map and its operator, by content.

    Not the observation errors, which ``ResponseGate`` records beside it. What is hashed is
    named here, so that a setting added to the section later leaves the stored gates valid.
    """
    by_datatype = {
        section.datatype: _digest(_with_contents({
            "operator": section.operator,
            "field": section.field.upper(),
            "options": json.loads(section.model_dump_json())["options"],
        }))
        for section in case.field_responses
    }  # fmt: skip
    return {f"{k.datatype}@{k.time}": by_datatype[k.datatype] for k in keys}


def _response_document(case: object, outputs: object) -> object:
    """Return what a gate of a case's ``[[field_responses]]`` depends on (``None``: none).

    The operators with their files by content, the observed keys and their variances.
    """
    if not isinstance(case, HistoryMatchConfig) or not case.field_responses:
        return None
    keys, variances = case_keys(case, outputs)
    derived = derived_data(case, keys, variances).derived
    return (
        None
        if derived is None
        else {
            "signatures": derived.signatures,
            "keys": [[k.time, k.datatype, k.index] for k in derived.keys],
            "variances": derived.variances.tolist(),
        }
    )


def _refuse_inactive(folder: Path, derived: DerivedData | None, *, quiet: bool = False) -> None:
    """Refuse groups with a cell that one of the stored runs has inactive.

    Runs made now fail by themselves; runs made before, or by another build, were not
    asked for these groups. ``folder`` holds the runs' record (:func:`read_activity`);
    ``quiet``: say nothing when there is none.

    Raises
    ------
    ConfigError
        If a group reads such a cell: its 0 would pass for a value, on both sides.
    """
    if derived is None:
        return
    active = read_activity(folder / ACTIVE_CELLS)
    if active is None:
        if quiet:
            return
        why = (
            "no run recorded them: all failed, or the simulator returns its fields itself"
            if (folder / ACTIVE_CELLS / ACTIVITY_COMPLETE).is_file()
            else "some runs were made by an earlier version"
        )
        logger.warning(
            f"field responses: the runs' active cells are not known ({why}): a group that reads "
            "an inactive cell is not noticed; leave inactive cells out of the groups",
            extra={"event": "surrogate_activity_unknown", "datatypes": sorted(derived.operators)},
        )
        return
    for datatype, operator in derived.operators.items():
        if operator.cells.max() >= active.size:
            continue  # refused where the data are computed, with the sizes
        if off := int((~active[operator.cells]).sum()):
            raise ConfigError(
                f"field responses: {datatype} reads {off} cell(s) that are inactive in at least "
                f"one of the runs recorded in {folder / ACTIVE_CELLS} (a bank's include those "
                "not chosen), where they hold no value: leave them out of its groups. Where only "
                "some runs have them inactive, a build that makes its own runs (another "
                "output_dir) loses those runs only"
            )


def _without_field_responses(
    case: HistoryMatchConfig, keys: Sequence[DataKey]
) -> HistoryMatchConfig:
    """Return ``case`` without ``[[field_responses]]``, which no key of the runs is.

    Raises
    ------
    ConfigError
        If one is: the snapshots would hold the operator's values, and nothing in their
        identity the groups they were computed with (:func:`derived_data` takes them out).
    """
    answered = {section.datatype for section in case.field_responses}
    if asked := sorted({k.datatype for k in keys if k.index is not None} & answered):
        raise ConfigError(
            f"a surrogate learns the state fields, not the [[field_responses]] data "
            f"({', '.join(asked)}) computed from them; use 'apex surrogate build' with "
            "[case] outputs = 'observations', or list the scalar outputs"
        )
    return case.model_copy(update={"field_responses": []}) if answered else case


def _field_stack(
    case: HistoryMatchConfig,
    simulator: Simulator,
    fields: Sequence[str],
    times: Sequence[str],
    cells: int | None,
    plugin: str | None = None,
    *,
    region: str | None = None,
    connectivity_file: Path | None = None,
    operators: Mapping[str, FieldOperator] | None = None,
    activity_dir: Path | None = None,
    pack_dir: Path | None = None,
    pack_required: bool = False,
) -> tuple[Simulator, int, float | None]:
    """Return the stack that also answers the state fields' keys, and the fields' size.

    The size is the fields' cells and about how many bytes a run's files take per value
    (``None``: the simulator leaves no state files).

    A simulator that leaves case files is wrapped with
    :class:`~apex.simulation.state_fields.StateFieldModel`, reading through the simulator's
    case-state reader (:func:`field_reader`: the mesh and states, a structured grid
    for a grid-based ``plugin``). A :class:`~apex.core.case_state.StateWriter` checks that
    its input writes the states and gives the cells and whether its mesh is a grid;
    otherwise a deck's grid (``DIMENS``/``SPECGRID``) gives the cells, else
    ``field_cells``. Any other simulator must answer the field keys itself (``field_cells``
    given), e.g. ``linear`` with ``fields``.

    ``times`` are all ISO dates or all seconds since the run's start;
    ``region`` names the region of a multi-region case (``[case] field_region``), passed to
    the writer and the reader; a simulator without a writer has one region and refuses it.
    ``connectivity_file`` is handed to the snapshots when the reader gives its
    ``connectivity``, else dropped. ``pack_dir`` records the runs for
    the reference pack when the reader gives corner geometry and the times are dates.

    Raises
    ------
    ConfigError
        If the case has ``[geophysics]`` (its field keys would clash), the times are neither
        dates nor seconds, a region is refused, the cells cannot be known, or a reference
        pack is required (``pack_required``) and the simulator's results cannot give one.
    """
    if case.geophysics is not None:
        raise ConfigError(
            "[case] fields with a [geophysics] case: build field surrogates on its flow stack "
            "(a case without [geophysics])"
        )
    try:
        moments = parse_state_times(times)
    except ValueError as error:
        raise ConfigError(f"[case] field_times must be ISO dates or seconds ({error})") from None
    writer = _state_writer(simulator)
    if writer is not None and isinstance(simulator, CaseFileSimulator):
        names = [str(f).upper() for f in fields]
        if region is None:
            output = writer.state_output(names, moments)
        else:
            if not _takes_region(writer):
                raise ConfigError(
                    f"[case] field_region = {region!r}: the {case.simulator.name!r} "
                    "simulator's states have one region; leave field_region out"
                )
            output = writer.state_output(names, moments, region=region)
        for note in output.notes:
            logger.warning("[case] fields: not checked before the run: %s", note)
        if cells is not None and cells != output.cells:
            raise ConfigError(
                f"[case] field_cells = {cells}, but the {case.simulator.name!r} simulator's "
                f"fields have {output.cells} cells"
            )
        reader, structured = field_reader(case.simulator.name, plugin, structured=output.structured)
        model = StateFieldModel(
            fields, times, output.cells, reader, structured=structured, region=region,
            connectivity_file=_connectivity_target(reader, connectivity_file),
            operators=operators, activity_dir=activity_dir,
            pack_dir=_pack_target(reader, pack_dir, moments, region, required=pack_required),
            pack_required=pack_required,
        )  # fmt: skip
        per_value = output.bytes_per_value or DEFAULT_BYTES_PER_VALUE
        return GeophysicsSimulator(simulator, model), output.cells, per_value
    if region is not None:
        raise ConfigError(
            f"[case] field_region = {region!r}: the {case.simulator.name!r} simulator's "
            "states have one region; leave field_region out"
        )
    if isinstance(simulator, CaseFileSimulator):
        template = case.simulator.options.get("deck_template_file")
        grid: list[int] | None = None
        case_dir = case.simulator.options.get("case_dir")
        if template is not None:
            found = deck_layout(
                Path(str(template)), None if case_dir is None else Path(str(case_dir))
            ).get("grid")
            grid = None if not isinstance(found, list | tuple) else [int(v) for v in found]
        if grid is None and cells is None:
            raise ConfigError(
                "[case] fields: the deck's grid (DIMENS or SPECGRID) cannot be read from its "
                "template; give field_cells"
            )
        dates = [t for t in moments if isinstance(t, dt.date)]
        if template is not None and len(dates) < len(moments):
            logger.warning(
                "[case] fields: the field times are seconds; the deck's restarts are not "
                "checked before the run (the check is by date)"
            )
        elif template is not None:
            # Before any run (as [geophysics]' vintages): a date the deck certainly writes no
            # restart at would fail every member.
            schedule = restart_schedule(
                Path(str(template)), None if case_dir is None else Path(str(case_dir))
            )
            missing = schedule.missing(dates)
            if missing and not schedule.unresolved:
                raise ConfigError(
                    "[case] fields: the deck writes no restart at "
                    + ", ".join(d.isoformat() for d in missing)
                    + " (give each field time a report time and a restart, e.g. RPTRST "
                    "BASIC=2; for the start itself, ask in SOLUTION, "
                    "with no BASIC=0 there before it)"
                )
        total = int(np.prod(grid)) if grid is not None else int(cells or 0)
        if cells is not None and cells != total:
            raise ConfigError(f"[case] field_cells = {cells}, but the deck's grid has {total}")
        # the snapshots read the reader's mesh and states alone.
        reader, structured = field_reader(case.simulator.name, plugin)
        model = StateFieldModel(
            fields, times, total, reader, structured=structured,
            connectivity_file=_connectivity_target(reader, connectivity_file),
            operators=operators, activity_dir=activity_dir,
            pack_dir=_pack_target(reader, pack_dir, moments, region, required=pack_required),
            pack_required=pack_required,
        )  # fmt: skip
        # A restart holds the active cells only; ACTNUM, where the template states it plainly.
        # At least one cell: the estimate's bytes per value must stay positive.
        active = max(_deck_active_cells(template, total), 1)
        restart_bytes = _RESTART_BYTES_PER_VALUE * active / total if total else None
        return GeophysicsSimulator(simulator, model), total, restart_bytes
    if cells is None:
        raise ConfigError(
            f"[case] fields with the {case.simulator.name!r} simulator, which has no restart "
            "files: give field_cells, and the simulator must answer the field keys itself"
        )
    if pack_required:
        raise ConfigError(
            f"{_NO_PACK}: the {case.simulator.name!r} simulator's runs leave no files to read "
            "the grid and static arrays from"
        )
    return simulator, int(cells), None


#: An Eclipse-format restart's arrays are 32-bit floats (``REAL``); the records' markers
#: add a few bytes per thousand values. A restart holds active cells only, so the services
#: scale it by the active fraction of the grid where the deck's text tells it.
_RESTART_BYTES_PER_VALUE = 4.0


def _deck_active_cells(template: object, total: int) -> int:
    """Return the deck's active cells as its text tells them (``ACTNUM``), else ``total``.

    An estimate's input only: a deck whose ``ACTNUM`` is not plain numbers in its template
    (an include, a Mako expression, ``EQUALS``/``BOX``) counts every cell.
    """
    if template is None:
        return total
    try:
        text = Path(str(template)).read_text(errors="replace")
    except OSError:
        return total
    found = re.search(r"^\s*ACTNUM\b(.*?)/", text, flags=re.MULTILINE | re.DOTALL)
    if found is None:
        return total
    body = re.sub(r"--[^\n]*", " ", found.group(1))
    count = active = 0
    for token in body.split():
        repeat, star, value = token.rpartition("*")
        try:
            n = int(repeat) if star else 1
            flag = int(value)
        except ValueError:
            return total
        count += n
        active += n if flag != 0 else 0
    return active if count == total else total


def field_reader(
    simulator: str, plugin: str | None, *, structured: bool = False
) -> tuple[CaseStateReaderFactory, bool]:
    """Return the case-state reader for field snapshots, and whether a grid is needed.

    decision 5. The snapshots need a reader's mesh and states only. A
    surrogate plugin takes an unstructured mesh (its cells in the reader's order) only when
    it declares ``unstructured_fields = True`` (``apex.core.surrogates``); any other needs a
    structured grid, so a reader that does not declare ``structured_mesh`` is refused before
    any run, unless the simulator answers for this case that its mesh is one
    (``structured``, a :class:`~apex.core.case_state.StateWriter`'s
    :class:`~apex.domain.case_state.StateOutput`). ``plugin`` ``None`` (or unknown: refused
    where the surrogate is created) asks for no grid here;
    :class:`~apex.simulation.state_fields.StateFieldModel` is then not told to refuse an
    unstructured mesh.

    Raises
    ------
    ConfigError
        If the simulator has no reader, or the plugin needs a structured grid the reader does
        not promise.
    """
    reader = composition.case_state_reader(simulator, "[case] fields")
    if plugin is None:
        return reader, False
    try:
        factory = surrogate_models.factory(plugin)
    except UnknownPluginError:
        return reader, False
    if bool(getattr(factory, "unstructured_fields", False)):
        return reader, False
    capabilities = frozenset(getattr(reader, "capabilities", ()))
    if "structured_mesh" not in capabilities and not structured:
        raise ConfigError(
            f"[case] fields: the surrogate {plugin!r} needs its fields on a structured grid "
            f"(nx, ny, nz), and the {simulator!r} simulator's case-state reader does not give "
            "one (structured_mesh) for this case; fields on an unstructured mesh are never "
            "mapped onto a grid (decision 5): use a surrogate that takes them "
            "(unstructured_fields)"
        )
    return reader, True


def _connectivity_target(reader: CaseStateReaderFactory, target: Path | None) -> Path | None:
    """Return ``target`` when the reader declares ``connectivity``."""
    if target is None:
        return None
    if "connectivity" not in frozenset(getattr(reader, "capabilities", ())):
        logger.info(
            "the surrogate's cell graph: the simulator's case-state reader gives no "
            "connectivity; the surrogate keeps to its own geometry"
        )
        return None
    return target


_NO_PACK = "[case] reference_pack = true cannot be kept"


def _pack_target(
    reader: CaseStateReaderFactory,
    target: Path | None,
    moments: Sequence[StateAt],
    region: str | None,
    *,
    required: bool,
) -> Path | None:
    """Return ``target`` when the runs can give a reference pack.

    Raises
    ------
    ConfigError
        If they cannot and one is ``required``.
    """
    if target is None:
        return None
    problem = None
    if "corner_geometry" not in frozenset(getattr(reader, "capabilities", ())):
        problem = "the simulator's results give no corner-point grid"
    elif region is not None:
        problem = "it is of a case with one region (field_region is given)"
    elif not all(isinstance(t, dt.date) for t in moments):
        problem = "field_times must be dates"
    if problem is None:
        return target
    if required:
        raise ConfigError(f"{_NO_PACK}: {problem}")
    logger.info("the surrogate keeps no reference pack: %s", problem)
    return None


def _collected_pack(
    config: SurrogateConfig,
    directory: SurrogateDirectory,
    case: SurrogateCase,
    snapshots: SnapshotSet,
) -> ReferencePack | None:
    """Return the reference pack of ``snapshots``' runs, ``None`` if there is none (logged).

    Raises
    ------
    ConfigError
        If the runs give none and ``[case] reference_pack = true``.
    """
    wanted = config.case.reference_pack
    if not case.fields or wanted is False:
        return None
    record = directory.path / PACK_RECORD
    recorded = has_record(record)  # else no digests are computed for nothing
    runs = snapshot_states(snapshots.fields, snapshots.field_times) if recorded else ()
    found = collect_pack(record, case.field_times, runs)
    if found.pack is None:
        if wanted:
            raise ConfigError(
                f"{_NO_PACK}: {found.reason}. The runs are kept: build again in this folder "
                "without reference_pack (its [geophysics] data then need the simulator)"
            )
        # Had the model one before (a changed file, its runs' record gone), a history match
        # that used it now cannot run: said aloud, not as a build that never had one.
        lost = _names_a_pack(directory)
        logger.log(
            logging.WARNING if lost else logging.INFO,
            "no reference pack%s: %s", ", which the earlier model had" if lost else "",
            found.reason,
            extra={"event": "surrogate_reference_pack", "kept": False, "reason": found.reason},
        )  # fmt: skip
        return None
    pack = dataclasses.replace(
        found.pack,
        inputs=tuple(snapshots.inputs),
        constant_inputs={
            name: np.ascontiguousarray(values[:, 0])
            for name, values in snapshots.inputs.items()
            if one_value_each(values)  # as the manifest records them
        },
    )
    logger.info(
        "reference pack kept",
        extra={"event": "surrogate_reference_pack", "kept": True,
               "static": sorted(found.pack.statics), "differing": list(found.pack.differing),
               "initial": sorted(found.pack.initial),
               "constant_inputs": list(pack.constant_inputs)},
    )  # fmt: skip
    return pack


def _names_a_pack(directory: SurrogateDirectory) -> bool:
    """Whether the build's present model, if any, names a reference pack."""
    try:
        return bool(json.loads(directory.model.read_bytes()).get("reference_pack"))
    except (OSError, ValueError):
        return False


def _copy_pack_record(source: Path, target: Path) -> None:
    """Copy the runs' record for a reference pack beside snapshots; replaces another one."""
    if not has_record(source) or source.resolve() == target.resolve():
        return
    temporary = target.with_name(f".{target.name}.tmp")
    shutil.rmtree(temporary, ignore_errors=True)
    # Without the files a running build is still writing (their names start with a dot).
    shutil.copytree(source, temporary, ignore=shutil.ignore_patterns(".*"))
    if target.is_dir():
        shutil.rmtree(target)
    temporary.replace(target)


def _pack_record_part(config: SurrogateConfig) -> dict[str, object]:
    """Return what a build's reference pack adds to its fit's fingerprint, or nothing.

    ``[case] reference_pack`` when given, and for chosen runs their record's content (beside
    the snapshot file, or once that is gone the build's own copy): another record is another
    pack, so another model. Other builds keep their fingerprints.
    """
    part: dict[str, object] = {}
    if config.case.reference_pack is not None:
        part["reference_pack"] = config.case.reference_pack
    snapshots, output = config.design.snapshots_file, config.surrogate.output_dir
    if snapshots is None or not config.case.fields or config.case.reference_pack is False:
        return part
    for folder in (snapshots.parent / PACK_RECORD, output and output / PACK_RECORD):
        if folder is not None and has_record(folder):
            files = sorted([*folder.glob("run_*.json"), *folder.glob("*.npz")])
            part["pack_record"] = _digest({p.name: provenance.file_hash(p) for p in files})
            break
    return part


def _cell_graph_stack(
    case: HistoryMatchConfig, simulator: Simulator, target: Path, executor: object = None
) -> Simulator:
    """Return ``simulator``, recording the first run's cell graph at ``target`` when it can.

    A build without ``[case] fields`` whose plugin takes the runs' cells and faces: the
    simulator's runs must leave case files and its case-state reader must
    declare ``connectivity``; otherwise the simulator is returned as it is (logged), and
    the plugin keeps to its own geometry, as with fields. An executor that reads its members
    remotely rebuilds the stack on its hosts without the recorder: no graph (warned).
    """
    if getattr(executor, "remote", False):
        logger.warning(
            "the surrogate's cell graph: the executor reads its members remotely, where the "
            "graph is not recorded; the surrogate keeps to its own geometry (give its case "
            "file the graph, or run the members' reading here)"
        )
        return simulator
    if not isinstance(simulator, CaseFileSimulator):
        logger.info(
            "the surrogate's cell graph: the %r simulator leaves no case files; the surrogate "
            "keeps to its own geometry",
            case.simulator.name,
        )
        return simulator
    try:
        reader = composition.case_state_reader(case.simulator.name, "the surrogate's cell graph")
    except ConfigError as error:
        logger.info("%s; the surrogate keeps to its own geometry", error)
        return simulator
    found = _connectivity_target(reader, target)
    return simulator if found is None else CellGraphRecorder(simulator, reader, found)


def _wants_connectivity(plugin: str, options: Mapping[str, object]) -> bool:
    """Whether a build's plugin takes the runs' cell graph (``uses_connectivity``).

    A plugin class that declares it may still refine it per instance (e.g. only with some
    coordinates); the instance's is read when the options make one, else the class's (an
    instance the options cannot make fails where the build creates it).
    """
    try:
        factory = surrogate_models.factory(plugin)
    except UnknownPluginError:
        return False
    if not bool(getattr(factory, "uses_connectivity", False)):
        return False
    try:
        model = surrogate_models.create(plugin, **options)
    except (TypeError, ValueError, ImportError):
        return True
    return bool(getattr(model, "uses_connectivity", False))


def _hand_connectivity(model: object, directory: SurrogateDirectory) -> None:
    """Give a plugin with ``uses_connectivity`` the runs' mesh and cell graph, when written."""
    if not bool(getattr(model, "uses_connectivity", False)):
        return
    found = directory.load_connectivity()
    use = getattr(model, "use_connectivity", None)
    if found is None or not callable(use):
        return
    use(*found)


def _copy_activity(config: SurrogateConfig, directory: SurrogateDirectory) -> None:
    """Copy the runs' active cells from beside the snapshot file (:func:`_refuse_inactive`)."""
    assert config.design.snapshots_file is not None
    made = config.design.snapshots_file.parent / ACTIVE_CELLS
    target = directory.path / ACTIVE_CELLS
    if made.is_dir() and made.resolve() != target.resolve():
        if (made / ACTIVITY_COMPLETE).is_file():
            begin_activity(target)
        else:
            (target / ACTIVITY_COMPLETE).unlink(missing_ok=True)
        for path in made.glob("[0-9]*_*.npy"):  # named by their content
            if not (target / path.name).is_file():
                target.mkdir(exist_ok=True)
                temporary = target / f".{path.name}.tmp"
                shutil.copyfile(path, temporary)
                temporary.replace(target / path.name)


def _copy_connectivity(config: SurrogateConfig, directory: SurrogateDirectory) -> None:
    """Copy the runs' mesh and cell graph from beside the snapshot file, for a plugin of it."""
    assert config.design.snapshots_file is not None
    if not _wants_connectivity(config.surrogate.model, config.surrogate.options):
        return
    made = config.design.snapshots_file.parent / FIELDS_CONNECTIVITY
    target = directory.path / FIELDS_CONNECTIVITY
    # A path there that is not a file is refused, never taken as gone (the fingerprint's
    # _cell_graph_part refuses it too, but this must not depend on running after it).
    if made.exists() and not made.is_file():
        raise ConfigError(f"cannot read the cell graph {made}: it is not a file")
    if not made.exists() and target.is_file():
        logger.info("no cell graph beside %s any more: the build's own copy is used",
                    config.design.snapshots_file)  # fmt: skip
    elif not made.exists():
        logger.warning(
            "no cell graph (%s) beside %s: the surrogate keeps to its own geometry. Runs made "
            "with --runs-only, or by a build of a plugin that takes it, record one when their "
            "simulator's case-state reader gives it", FIELDS_CONNECTIVITY,
            config.design.snapshots_file,
        )  # fmt: skip
    elif not target.is_file() or not filecmp.cmp(made, target, shallow=False):
        temporary = target.with_name(f".{target.name}.tmp")
        shutil.copyfile(made, temporary)
        temporary.replace(target)


def _takes_region(writer: StateWriter) -> bool:
    """Whether a writer's ``state_output`` takes ``region`` (single-region ones may not)."""
    try:
        parameters = inspect.signature(writer.state_output).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(
        (p.name == "region" and p.kind is not p.POSITIONAL_ONLY) or p.kind is p.VAR_KEYWORD
        for p in parameters
    )


def _state_writer(simulator: object) -> StateWriter | None:
    """Return the simulator, or the one it wraps (``inner``), that states its states' output."""
    seen: set[int] = set()
    current: object | None = simulator
    # Bounded: a stand-in answering every attribute (a mock) has an endless ``inner`` chain.
    while current is not None and id(current) not in seen and len(seen) < 16:
        # The method on the class: a stand-in answering every attribute (a mock) is not one.
        if isinstance(current, StateWriter) and callable(
            getattr(type(current), "state_output", None)
        ):
            return current
        seen.add(id(current))
        current = getattr(current, "inner", None)
    return None


@dataclass(frozen=True)
class CoarseStack:
    """A coarse stack as a case runs it.

    Attributes
    ----------
    simulator
        Takes a member's state: the case's parameterizations, the coarse ones, then the
        coarse simulator.
    config
        The case with the coarse simulator, options and parameterizations (a history
        match's or an optimization's).
    provenance
        What names it (:func:`stack_provenance`).
    """

    simulator: Simulator
    config: HistoryMatchConfig | OptimizationConfig
    provenance: SnapshotProvenance


def coarse_stack(
    case: HistoryMatchConfig, coarse: CoarseSection, layout: StateLayout, executor: object
) -> CoarseStack:
    """Compose a case's coarse stack.

    The case's simulator with the coarse options, its parameterizations followed by the
    coarse ones; the same layout, keys and executor.

    Raises
    ------
    ConfigError
        If the executor runs members remotely, the case has ``[geophysics]``, the options
        name fidelity ``levels`` (an id outside every level would run the fine deck), the
        plain stack already has ``upscale`` or ``haar`` follows no state variable, the coarse
        deck would inherit the case's ``case_dir``, or the stack is refused or invalid.
    """
    if getattr(executor, "remote", False):
        raise ConfigError(
            "a coarse stack is a second stack: remote members carry one; use the "
            "executor's files mode or local workers"
        )
    if case.geophysics is not None:
        raise ConfigError(
            "a coarse stack with [geophysics]: its grid and masks are the fine deck's; a "
            "coarse stack forecasts the wells' data only"
        )
    if case.field_responses:
        raise ConfigError(
            "a coarse stack with [[field_responses]]: their groups name the fine grid's cells; "
            "a coarse stack forecasts the wells' data only"
        )
    _refuse_coarse_levels({**case.simulator.options, **coarse.options}, case.simulator.options)
    if "case_dir" in case.simulator.options and "case_dir" not in coarse.options:
        raise ConfigError(
            "the coarse stack: the case's simulator has a case_dir (its decks' includes); "
            "give the coarse deck's own in the coarse options, or its includes are the fine "
            "case's"
        )
    config = case.model_copy(update={
        "simulator": case.simulator.model_copy(update={
            "name": coarse.simulator or case.simulator.name,
            "options": {**case.simulator.options, **coarse.options},
        }),
        "parameterizations": [*case.parameterizations, *coarse.parameterizations],
    })  # fmt: skip
    _refuse(config)
    try:
        stack = composition.forecast_stack(config, layout)
        properties = PropertyMap(composition.build_parameterizations(config), layout)
        _check_upscale_state(
            config.simulator.options, frozenset(properties.names), "a property the deck gets"
        )
        simulator = parameterized(stack.simulator, properties)
        if executor is not None:
            composition.check_executor(executor, simulator)
    except (TypeError, ValueError, PluginError) as error:
        raise ConfigError(f"invalid coarse stack: {error}") from error
    return CoarseStack(simulator, config, stack_provenance(config, stack.simulator))


def optimization_coarse_stack(
    case: OptimizationConfig,
    coarse: CoarseSection,
    model: Mapping[str, NDArray[np.float64]],
    executor: object,
) -> CoarseStack:
    """Compose an optimization's coarse stack.

    A separate coarse deck, or the fine deck coarsened for every member by the Eclipse
    simulator's ``upscale``: the optimization's simulator (or ``coarse.simulator``) with the
    coarse options merged over its options, and its parameterizations followed by the coarse
    ones, over the controls and the ``[model]`` arrays; the member's state is the
    optimization's (its controls and one realization).

    Raises
    ------
    ConfigError
        If the executor runs members remotely, the options name fidelity ``levels``
        (COARSEN by member id, which an optimization's journal ids do not fit; an
        ``upscale`` coarsens every member instead), the plain stack already has
        ``upscale``, ``haar`` follows no ``[model]`` array, the coarse deck would inherit
        the optimization's ``case_dir``, the simulator is refused, or a plugin is unknown or
        refuses its options.
    """
    assert case.simulator is not None  # an optimization without one is refused before
    if getattr(executor, "remote", False):
        raise ConfigError(
            "a coarse stack is a second stack: remote members carry one; use the "
            "executor's files mode or local workers"
        )
    options = {**case.simulator.options, **coarse.options}
    _refuse_coarse_levels(options, case.simulator.options)
    if "case_dir" in case.simulator.options and "case_dir" not in coarse.options:
        raise ConfigError(
            "the coarse stack: the optimization's simulator has a case_dir (its decks' "
            "includes); give the coarse deck's own in the coarse options, or its includes are "
            "the fine case's"
        )
    name = coarse.simulator or case.simulator.name
    if name in REFUSED_SIMULATORS:
        raise ConfigError(f"the coarse stack cannot run {name!r}: {REFUSED_SIMULATORS[name]}")
    config = case.model_copy(update={
        "simulator": case.simulator.model_copy(update={"name": name, "options": options}),
        "parameterizations": [*case.parameterizations, *coarse.parameterizations],
    })  # fmt: skip
    properties = optimization_services.control_properties(config, model)
    # A coarse grid may follow a [model] array (one per realization), never a control: the
    # names the deck gets less the controls and whatever a parameterization made from one.
    from_controls = {v.name for v in config.controls.variables}
    for parameterization in properties.parameterizations:
        if from_controls & set(parameterization.variables):
            from_controls |= set(parameterization.outputs)
    _check_upscale_state(
        options,
        frozenset(properties.names) - from_controls,
        "a property the deck gets from the [model] arrays (never from a control)",
    )
    try:
        raw = simulators.create(name, **options)
        simulator = raw if properties.identity else parameterized(raw, properties)
        if executor is not None:
            composition.check_executor(executor, simulator)
    except (TypeError, ValueError, PluginError) as error:
        raise ConfigError(f"invalid coarse stack: {error}") from error
    return CoarseStack(simulator, config, stack_provenance(config, raw))


def _refuse_coarse_levels(options: Mapping[str, object], plain: Mapping[str, object]) -> None:
    """Refuse fidelity ``levels`` in a coarse stack, and an ``upscale`` the plain stack has.

    ``options`` are the coarse stack's merged simulator options, ``plain`` the plain stack's.

    Raises
    ------
    ConfigError
        If ``levels`` are given (COARSEN by member id: an id outside every level runs the
        fine deck, silently), or the plain stack already coarsens every member.
    """
    if "levels" in options:
        raise ConfigError(
            "a coarse stack cannot take fidelity levels: they choose a member's deck by its id "
            ", and an id outside every level would run the fine deck as the coarse "
            "one. Give the coarse deck its own deck_template_file in [coarse] options, or, on "
            "Eclipse, coarsen the fine deck for every member with [coarse] options.upscale "
            ""
        )
    if "upscale" in options and "upscale" in plain:
        raise ConfigError(
            "the simulator's own options have upscale, so the plain stack is coarsened too: "
            "put upscale in [coarse] options only"
        )


def _check_upscale_state(options: Mapping[str, object], allowed: frozenset[str], what: str) -> None:
    """Refuse an ``upscale`` whose ``state`` the coarse deck does not get.

    ``allowed`` are the member's properties (after the parameterizations) it may follow, and
    ``what`` names them in the message.

    Raises
    ------
    ConfigError
        If ``upscale.state`` is not among ``allowed`` (it would fail every member's run).
    """
    upscale = options.get("upscale")
    if not isinstance(upscale, Mapping) or upscale.get("state") is None:
        return
    state = str(upscale["state"])
    if state not in allowed:
        raise ConfigError(
            f"[coarse] options.upscale follows {state!r}, which is not {what}; known: "
            f"{sorted(allowed)}"
        )


def _coarse_label(config: OptimizationConfig) -> str:
    """Name an optimization's coarse stack in messages: its deck, else its simulator."""
    assert config.simulator is not None
    deck = config.simulator.options.get("deck_template_file")
    name = config.simulator.name
    return f"the coarse stack ({name}, deck {deck})" if deck else f"the coarse stack ({name})"


def coarse_relative_to(coarse: CoarseSection, folder: Path) -> CoarseSection:
    """Return a coarse stack with its file options relative to ``folder`` (a manifest's)."""
    return coarse.model_copy(update={
        "options": options_relative_to(coarse.options, folder),
        "parameterizations": [
            p.model_copy(update={"options": options_relative_to(p.options, folder)})
            for p in coarse.parameterizations
        ],
    })  # fmt: skip


def coarse_resolved_in(coarse: CoarseSection, folder: Path) -> CoarseSection:
    """Return a manifest's coarse stack with its file options resolved against ``folder``."""
    return coarse.model_copy(update={
        "options": options_resolved_in(coarse.options, folder),
        "parameterizations": [
            p.model_copy(update={"options": options_resolved_in(p.options, folder)})
            for p in coarse.parameterizations
        ],
    })  # fmt: skip


def case_config(path: Path) -> HistoryMatchConfig | OptimizationConfig:
    """Return the configuration a build's ``[case] config_file`` names (resolved).

    Raises
    ------
    ConfigError
        If it is neither a history-matching nor an optimization configuration.
    """
    return _case_config(path)


def _case_config(path: Path) -> HistoryMatchConfig | OptimizationConfig:
    try:
        document = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise ConfigError(f"cannot read the case configuration {path}: {error}") from error
    if optimization_services.is_optimization(document):
        # An optimization's simulator stack, over its controls.
        return optimization_services.load_optimization_config(path, place=False)
    return composition.load_config(path)


# ----------------------------------------------------------------------------- designs


def _ensemble_file(path: Path, layout: StateLayout) -> dict[str, NDArray[np.float64]]:
    try:
        with np.load(path, allow_pickle=False) as data:
            blocks = {}
            for variable in layout.variables:
                if variable.name not in data.files:
                    raise ConfigError(f"{path} has no array {variable.name!r}")
                block = np.asarray(data[variable.name], dtype=np.float64)
                if block.ndim == 1 and variable.size == 1:
                    block = block[None, :]
                if block.ndim != 2 or block.shape[0] != variable.size:
                    raise ConfigError(
                        f"{path}: {variable.name!r} must be ({variable.size}, n), got {block.shape}"
                    )
                blocks[variable.name] = block
    except (OSError, ValueError) as error:
        raise ConfigError(f"cannot read the design's ensemble {path}: {error}") from error
    return blocks


def _run_columns(
    run_dir: Path, iterations: object, case: SurrogateCase
) -> tuple[dict[str, NDArray[np.float64]], NDArray[np.float64], NDArray[np.bool_]]:
    """Return a run's saved iterates pooled: states ``{var: (size, n)}``, outputs ``(n_keys, n)``.

    Also ``(n,)``, which members' stored forecasts are finite at every key: the others are
    the design's failed runs (recorded, never silently dropped).

    Raises
    ------
    ConfigError
        If the run is of another stack, or its stored forecasts are not the keys' raw values.
    """
    run_config = composition.snapshot_config(RunDirectory(run_dir))
    _refuse(run_config)
    mismatches = case.provenance.stack_mismatches(
        stack_provenance(run_config, composition.forecast_stack(run_config, checks=False).simulator)
    )
    if mismatches:
        raise ConfigError(
            f"{run_dir} ran another simulator stack than the case ({', '.join(mismatches)} "
            "differ): its forecasts are not the case's"
        )
    workflow = composition.build_run(run_config, surrogate=False).workflow
    analysis = workflow.analysis_observations
    index = {key: row for row, key in enumerate(analysis.keys)}
    missing = [k for k in case.keys if k not in index]
    if missing:
        raise ConfigError(
            f"{run_dir} did not forecast {len(missing)} of the surrogate's keys, e.g. {missing[0]}"
        )
    if workflow.transforms and any(k.index is not None for k in case.keys):
        raise ConfigError(f"{run_dir} stored its field forecasts transformed, not raw")
    rows = [index[k] for k in case.keys]
    results = RunResults(run_dir, case.layout)
    chosen = results.iterations if iterations == "all" else list(iterations)  # type: ignore[call-overload]
    states: dict[str, list[NDArray[np.float64]]] = {v.name: [] for v in case.layout.variables}
    outputs = []
    for iteration in chosen:
        try:
            iterate = results.iterate(int(iteration))
        except FileNotFoundError as error:
            raise ConfigError(f"{run_dir}: iteration {iteration}: {error}") from error
        predicted = composition.all_roles(iterate, workflow.role_rows(), analysis.n_data)[rows]
        # Only the simulator's forecasts are snapshots: a surrogate run's own
        # forecasts would train a surrogate on a surrogate.
        simulated = np.array([s != SURROGATE for s in iterate.forecast_source], dtype=bool)
        for name in states:
            states[name].append(np.asarray(iterate.state[name])[:, simulated])
        outputs.append(predicted[:, simulated])
    if not outputs or not sum(o.shape[1] for o in outputs):
        raise ConfigError(
            f"{run_dir} has no saved iterate forecast by the simulator (a surrogate's "
            "forecasts are not snapshots)"
        )
    pooled = np.ascontiguousarray(np.concatenate(outputs, axis=1))
    return (
        {k: np.ascontiguousarray(np.concatenate(v, axis=1)) for k, v in states.items()},
        pooled,
        np.all(np.isfinite(pooled), axis=0),
    )


def _store_runs(
    store_dir: Path, case: SurrogateCase
) -> tuple[list[tuple[StoredRun, dict[str, NDArray[np.float64]]]], CaseFileSimulator, str]:
    """Return the store's usable runs of the case with their inputs, the deck and its stack.

    Usable: of the case's stack, whole (not stopped early) and with the case's inputs
    (another case on the same deck and options shares the stack); runs whose stored inputs
    cannot be read are left out with a warning. In the order of their input digests.

    Raises
    ------
    ConfigError
        If the case has parameterizations, its stack cannot be identified or read back from
        files, or the store holds no usable run of it.
    """
    from apex.services.run_store import stack_identity

    config = case.config
    if not isinstance(config, HistoryMatchConfig):
        raise ConfigError("plan 'store' is for history-matching cases (not optimizations) yet")
    if config.parameterizations:
        raise ConfigError(
            "plan 'store' needs a case without [[parameterizations]]: the store keeps the "
            "simulator's inputs, which cannot be mapped back to the state"
        )
    deck = composition.forecast_stack(_deck_alone(config), checks=False).simulator
    if not isinstance(deck, CaseFileSimulator):
        raise ConfigError(f"plan 'store' reads stored files: {config.simulator} leaves none")
    # The program's version where the case's members run (its [execution]: the ssh
    # executor's hosts), as the recorder named the stack.
    stack_id = stack_identity(config, deck, case.executor).stack_id
    sizes = {v.name: v.size for v in case.layout.variables}
    usable: list[tuple[StoredRun, dict[str, NDArray[np.float64]]]] = []
    seen = False
    for run in RunStore(store_dir).iter(stack_id):
        seen = True
        if run.meta.stop_at is not None:
            continue  # an early-start run is another snapshot
        try:
            inputs = run.inputs()
        except Exception as error:  # noqa: BLE001 (a damaged stored run is left out)
            logger.warning(
                "stored run %s: its inputs cannot be read (%r); left out", run.path, error,
                extra={"event": "store_run_unreadable", "path": str(run.path)},
            )  # fmt: skip
            continue
        if {k: int(v.size) for k, v in inputs.items()} != sizes:
            logger.warning(
                "stored run %s has other inputs than the case's; left out", run.path,
                extra={"event": "store_run_foreign", "path": str(run.path)},
            )  # fmt: skip
            continue
        usable.append((run, inputs))
    if not seen:
        raise ConfigError(f"the run store {store_dir} holds no run of the case's stack {stack_id}")
    if not usable:
        raise ConfigError(f"the run store {store_dir} holds no run with the case's inputs")
    return usable, deck, stack_id


def store_runs_digest(
    store_dir: Path, case: SurrogateCase, named: Collection[str] | None = None
) -> str:
    """Return a digest of the runs plan ``store`` reads (the build's fingerprint takes it).

    Only those: runs of other stacks or cases, or stopped early, leave it unchanged, and so
    do runs outside ``named``, the ones the design names by role (``None``: it takes all).
    """
    usable, _, stack_id = _store_runs(store_dir, case)
    digests = [run.meta.input_digest for run, _ in usable]
    return _digest([stack_id, [d for d in digests if named is None or d in named]])


def store_table(
    store_dir: Path, case: SurrogateCase
) -> tuple[
    list[str], dict[str, NDArray[np.float64]], NDArray[np.float64], NDArray[np.bool_]
]:  # fmt: skip
    """Return a run store's runs of the case: their digests, then as :func:`_run_columns`.

    The digests are the columns', from one reading: a store may grow between two. Inputs
    ``{var: (size, n)}`` (the simulator's inputs, which are the state), outputs
    ``(n_keys, n)`` read from the stored files at the keys, and ``(n,)`` which runs gave
    every key finitely (a stored run that cannot be read counts as failed).

    Raises
    ------
    ConfigError
        As :func:`_store_runs`.
    """
    usable, deck, _ = _store_runs(store_dir, case)
    sizes = {v.name: v.size for v in case.layout.variables}
    columns: dict[str, list[NDArray[np.float64]]] = {name: [] for name in sizes}
    values: list[NDArray[np.float64]] = []
    for run, inputs in usable:
        try:
            read = np.asarray(deck.read(run.case, case.keys), dtype=np.float64)
        except Exception as error:  # noqa: BLE001 (a damaged stored run is a failed one)
            logger.warning(
                "stored run %s does not give the keys: %r", run.path, error,
                extra={"event": "store_run_unreadable", "path": str(run.path)},
            )  # fmt: skip
            read = np.full(len(case.keys), np.nan)
        for name in sizes:
            columns[name].append(np.asarray(inputs[name], dtype=np.float64).reshape(-1))
        values.append(read)
    pooled = np.ascontiguousarray(np.stack(values, axis=1))
    return (
        [run.meta.input_digest for run, _ in usable],
        {k: np.ascontiguousarray(np.stack(v, axis=1)) for k, v in columns.items()},
        pooled,
        np.all(np.isfinite(pooled), axis=0),
    )


def _free_columns(
    section: DesignSection, case: SurrogateCase
) -> tuple[dict[str, NDArray[np.float64]], NDArray[np.float64], NDArray[np.bool_]]:
    """Return the stored forecasts a free plan reuses: a run's (``run``) or a store's."""
    if section.plan == "store":
        assert section.store_dir is not None
        return store_table(section.store_dir, case)[1:]
    assert section.run_dir is not None
    return _run_columns(section.run_dir, section.iterations, case)


#: Plans that reuse stored forecasts: no simulator runs, no coarse runs, no fields.
FREE_PLANS = ("run", "store")


def _stored_generators(case: HistoryMatchConfig, layout: StateLayout) -> list[str]:
    """Return the prior generators of the case that ignore their random stream (``stored``)."""
    names = {case.prior.generator_for(v.name).name for v in layout.variables}
    names |= {section.name for section in case.prior.groups.values()}
    found = []
    for name in sorted(names):
        try:
            factory = priors.factory(name)
        except PluginError:
            continue  # unknown: refused when the prior is drawn
        if getattr(factory, "stored", False):
            found.append(name)
    return found


def _prior_draw(
    case: SurrogateCase, plan: str
) -> Callable[[int, np.random.Generator], dict[str, NDArray[np.float64]]]:
    """Return ``draw(n, rng)``: ``n`` members of the case's prior, in state space.

    Raises
    ------
    ConfigError
        If a stored prior gives the same columns whatever the stream (held-out runs would
        repeat training runs).
    """
    layout = case.layout
    stored = _stored_generators(case.history_matching, layout)
    if stored:
        raise ConfigError(
            f"plan {plan!r} draws from the prior, but {', '.join(stored)} gives stored "
            "columns whatever the random stream: the held-out runs would repeat the "
            "training runs; use plan = 'file' with its ensemble_file"
        )

    def draw(n: int, generator: np.random.Generator) -> dict[str, NDArray[np.float64]]:
        drawn = composition.draw_prior_ensemble(case.history_matching, layout, n, generator)
        return dict(layout.split(drawn))

    return draw


#: Added to a refusal of fields that the case's field responses ask for.
_RESPONSES_TOO = " (which the case's [[field_responses]] are computed from)"


def _has_responses(config: SurrogateConfig) -> bool:
    """Whether a build's outputs hold ``[[field_responses]]`` data, which need state fields.

    A case that cannot be read is refused where it is composed.
    """
    if config.case.outputs != "observations":
        return False
    try:
        case = _case_config(config.case.config_file)
    except (ConfigError, PluginError, TypeError, ValueError):
        return False
    return isinstance(case, HistoryMatchConfig) and bool(case.field_responses)


def design_plan(config: SurrogateConfig) -> BuiltinDesign | AdaptiveDesign:
    """Return ``[design] plan`` from the registry ``surrogate_designs``, with its options.

    Raises
    ------
    ConfigError
        If the plan is unknown, refuses its options, or is neither core's nor adaptive.
    """
    name = config.design.plan
    try:
        factory = surrogate_models.factory(config.surrogate.model)
    except UnknownPluginError:
        factory = None  # refused with its own message where the surrogate is created
    corrects = callable(getattr(factory, "predict_corrected", None))
    # decision 13: a plugin that learns from coarse runs in training only.
    trains = bool(getattr(factory, "trains_on_coarse", False))
    if corrects and config.coarse is None:
        raise ConfigError(
            f"the surrogate {config.surrogate.model!r} corrects a coarse simulation: it needs "
            "the runs' coarse outputs, from a [coarse] stack"
        )
    if trains and config.coarse is None:
        raise ConfigError(
            f"the surrogate {config.surrogate.model!r} trains on coarse runs: it needs a "
            "[coarse] stack (and [design] coarse_only for more coarse runs than fine ones)"
        )
    if factory is not None and not trains and config.design.coarse_only:
        raise ConfigError(
            f"[design] coarse_only = {config.design.coarse_only}: the surrogate "
            f"{config.surrogate.model!r} does not train on coarse runs (trains_on_coarse), so "
            "its fit would not read them: remove coarse_only, or use a plugin that does"
        )
    if factory is not None and not (corrects or trains) and config.coarse is not None:
        raise ConfigError(
            f"[coarse] doubles the runs, but the surrogate {config.surrogate.model!r} does not "
            "correct a coarse simulation: remove [coarse] or use a coarse-corrected plugin"
        )
    saves_fields = bool(config.case.fields) or _has_responses(config)
    if saves_fields:
        # The state fields are saved for a field surrogate, and gated.
        if factory is not None and not callable(getattr(factory, "predict_fields", None)):
            raise ConfigError(
                f"[case] fields{_RESPONSES_TOO if _has_responses(config) else ''}: the surrogate "
                f"{config.surrogate.model!r} predicts no fields (predict_fields); use a field "
                "surrogate (one with predict_fields) or remove fields"
            )
        if config.coarse is not None:
            raise ConfigError("[case] fields with a [coarse] stack are not supported yet")
        if name in FREE_PLANS:
            raise ConfigError(f"plan {name!r} reuses stored forecasts, which hold no fields")
    try:
        plan = surrogate_designs.create(name, **config.design.options)
    except UnknownPluginError as error:
        raise ConfigError(
            f"unknown design plan {name!r}: one of {', '.join(surrogate_designs.names())}"
        ) from error
    except (TypeError, ValueError) as error:
        raise ConfigError(f"[design] plan = {name!r}: {error}") from error
    if isinstance(plan, BuiltinDesign):
        if config.coarse is not None and name in FREE_PLANS:
            raise ConfigError(f"plan {name!r} has no coarse runs: [coarse] needs a drawn design")
        return plan
    if config.coarse is not None or saves_fields:
        raise ConfigError(
            f"the adaptive plan {name!r} with a [coarse] stack or [case] fields is not "
            "supported yet: its fits between batches would need them too"
        )
    if not (isinstance(plan, AdaptiveDesign) and getattr(plan, "adaptive", False)):
        raise ConfigError(f"the design plan {name!r} is neither core's nor an adaptive plan")
    try:
        factory = surrogate_models.factory(config.surrogate.model)
    except UnknownPluginError:
        return plan  # refused with its own message where the surrogate is created
    missing = [c for c in getattr(plan, "uses", ()) if not callable(getattr(factory, c, None))]
    if missing:
        raise ConfigError(
            f"the design plan {name!r} needs a surrogate with {', '.join(missing)}; "
            f"{config.surrogate.model!r} has none"
        )
    return plan


#: The automatic calibration runs of a surrogate's spread (the user, 2026-11-10): a case of
#: up to SMALL_CASE_CELLS grid cells gets CALIBRATION_RUNS_SMALL, a larger one (dearer runs)
#: CALIBRATION_RUNS_LARGE. Measured on a known response (2026-11-10): z RMS on new runs
#: 0.84-1.50 (10th-90th percentile) with 10 runs, 0.91-1.27 with 30, where the validation runs
#: left the spread about 20 % too narrow.
SMALL_CASE_CELLS = 20_000
CALIBRATION_RUNS_SMALL = 30
CALIBRATION_RUNS_LARGE = 20


@dataclass(frozen=True)
class CalibrationCount:
    """How many calibration runs a build draws (``[design] calibration``), and why.

    Attributes
    ----------
    runs
        The count (0: none; a plugin that wants them then calibrates on its validation runs).
    rule
        How it was chosen, for the plan and the log (``None`` when the plugin takes none).
    automatic
        Whether ``[design]`` left it unset (the count then enters the build's identity).
    wanted
        Whether the plugin calibrates its spread on such runs (``uses_calibration_runs``):
        a Laplace spread's scales or an ensemble's factors, say.
    known
        Whether the plugin could be asked (``False``: not installed; a complete build is
        then taken as made).
    free
        Whether they are taken from stored forecasts (plans ``run``, ``store``): no simulator
        runs.
    named
        Whether ``[design]`` names them one by one (an update's).
    """

    runs: int
    rule: str | None
    automatic: bool
    wanted: bool
    known: bool = True
    free: bool = False
    named: bool = False

    def notice(self) -> str | None:
        """Return the line the plan and the build's log state (``None`` without the runs)."""
        if not self.wanted:
            return None
        if self.runs == 0:
            return (
                "no calibration runs: the surrogate's spread is calibrated on its validation "
                "runs, which also chose its training's stopping (a Laplace spread is then about "
                "20 % too narrow on new runs); "
                + (
                    "name calibration runs to change it"
                    if self.named
                    else f"set [design] calibration = {CALIBRATION_RUNS_SMALL} (small cases) or "
                    f"{CALIBRATION_RUNS_LARGE} (large ones) to add runs for it"
                )
                + (f" ({self.rule})" if self.rule else "")
            )
        what = (
            f"{self.runs} calibration runs from the run's stored forecasts (no simulator runs)"
            if self.free
            else f"{self.runs} extra calibration runs"
        )
        if self.named:
            return f"{what} for the surrogate's spread ({self.rule})"
        return (
            f"{what} for the surrogate's spread ({self.rule}); set [design] calibration = K to "
            "change, 0 to calibrate on the validation runs instead"
        )


def _wants_calibration(config: SurrogateConfig) -> bool | None:
    """Whether the configured plugin calibrates its spread on runs of their own.

    ``None`` when it cannot be told because the plugin is not installed (a complete build
    needs no plugin). Other failures of its creation are not hidden: a plugin refusing its
    options is a :class:`ConfigError` with its message, as the build gives; anything else
    propagates.

    Raises
    ------
    ConfigError
        If the plugin refuses its options (``TypeError``, ``ValueError``).
    """
    try:
        model = surrogate_models.create(config.surrogate.model, **config.surrogate.options)
    except (PluginError, ImportError):
        return None
    except (TypeError, ValueError) as error:
        raise ConfigError(f"[surrogate] {config.surrogate.model}: {error}") from error
    return bool(getattr(model, "uses_calibration_runs", False))


#: The most numbers a build's gradients may hold (``n_keys x n_inputs x n_runs``, the
#: training and held-out runs): 400 MB of float64 in ``snapshots.npz``; the build holds a few
#: copies while it assembles them. Gradient-enhanced models suit few inputs (a field of
#: thousands of cells is far beyond what their kernels use), so more is refused.
MAX_GRADIENT_VALUES = 50_000_000


def _wants_gradients(config: SurrogateConfig) -> bool:
    """Whether the configured plugin learns from the runs' gradients (``uses_gradients``).

    When the plugin cannot say (it is not installed, or now refuses its options) and the
    build's folder recorded a fingerprint, that fingerprint's ``gradients`` part: a complete
    build is found without its plugin, as :func:`_completed_build` finds any.

    Raises
    ------
    ConfigError
        If the plugin refuses its options and the folder recorded nothing: refused before
        anything is stamped there (as :func:`_wants_calibration`).
    """
    try:
        model = surrogate_models.create(config.surrogate.model, **config.surrogate.options)
    except (PluginError, ImportError, TypeError, ValueError) as error:
        parts = None
        if config.surrogate.output_dir is not None:
            parts = (
                SurrogateDirectory(config.surrogate.output_dir)
                .read_state()
                .get("fingerprint_parts")
            )
        if isinstance(parts, dict):
            return "gradients" in parts
        if isinstance(error, TypeError | ValueError):
            raise ConfigError(f"[surrogate] {config.surrogate.model}: {error}") from error
        return False
    return bool(getattr(model, "uses_gradients", False))


def _also_calibrates(config: SurrogateConfig) -> bool:
    """Whether the plugin also calibrates a spread on calibration runs.

    ``False`` when the plugin cannot be created (not installed, or now refusing its
    options): the build then rests on its recorded fingerprint (:func:`_wants_gradients`).
    """
    try:
        model = surrogate_models.create(config.surrogate.model, **config.surrogate.options)
    except (PluginError, ImportError, TypeError, ValueError):
        return False
    return bool(getattr(model, "uses_calibration_runs", False))


#: ``state.json``'s record of :func:`_models_rule`; absent for a build by single runs.
MODELS_RULE = "models_kept_apart"


@dataclass(frozen=True)
class _ModelInputs:
    """The inputs that make a run's model.

    ``names``: the inputs that are not controls; none is a case with one model. ``unknown``:
    the plugin takes controls and does not say which of the state's variables they are.
    """

    names: tuple[str, ...]
    unknown: bool = False

    def labels(self, inputs: Mapping[str, NDArray[np.float64]]) -> list[int]:
        """Return a label per run of ``inputs`` ``(size, n)``, the same for the same model."""
        if not self.names:
            return [0] * next(iter(inputs.values())).shape[1]
        return [int(label) for label in equal_columns(inputs, self.names)]


def _model_inputs(model: object, case: SurrogateCase) -> _ModelInputs | None:
    """Return what makes a run's model for this plugin; ``None``: it takes controls alone.

    An optimization knows its controls (:func:`_control_inputs`); otherwise a plugin that
    takes some of the state's variables as controls names them in ``control_variables``.
    """
    if capabilities_of(model).inputs == {"controls"}:
        return None
    declared = control_variables_of(model)
    controls = set(declared or ())
    if case.optimization:
        controls |= _control_inputs(case)
    return _ModelInputs(
        tuple(n for n in case.input_layout.names if n not in controls),
        unknown=not case.optimization and declared is None,
    )


def _leaves_out_models(model: object) -> bool:
    """Whether the plugin's fitting procedure needs whole models left out."""
    return bool(getattr(model, "leaves_out_models", False))


def _fold_by(config: SurrogateConfig, model: object) -> Literal["run", "model"]:
    """Return what the folds leave out: the design's choice, else the plugin's need.

    Raises
    ------
    ConfigError
        If the design names ``run`` for a plugin that needs whole models left out.
    """
    needs = _leaves_out_models(model)
    given = config.design.fold_by
    if given == "run" and needs:
        raise ConfigError(
            f"[design] fold_by = 'run': the surrogate {config.surrogate.model!r} with these "
            "options needs folds of whole models (fold_by = 'model', its default)"
        )
    return "model" if given == "model" or needs else "run"


def _created(config: SurrogateConfig) -> SurrogateModel | None:
    """Return the configured plugin, or ``None`` if it cannot be made (others say why)."""
    try:
        return surrogate_models.create(config.surrogate.model, **config.surrogate.options)
    except (PluginError, ImportError, TypeError, ValueError, ConfigError, OSError):
        return None


def _planned_fold_by(config: SurrogateConfig) -> Literal["run", "model"] | None:
    """Return :func:`_fold_by` for a plan; ``None`` without folds, or if it cannot be told."""
    if config.design.validation != "folds":
        return None
    model = _created(config)
    return config.design.fold_by if model is None else _fold_by(config, model)


def _training_models(
    config: SurrogateConfig, model: object, case: SurrogateCase, design: StoredDesign | None
) -> int | None:  # fmt: skip
    """Return at most how many different models the smallest fit has; ``None``: not known yet.

    A design's runs tell it; before, an optimization's do, by their ids (their realizations).
    """
    made = _model_inputs(model, case)
    if made is None or made.unknown:
        return None
    section = config.design
    if design is not None:
        inputs: Mapping[str, NDArray[np.float64]] = design.training
        if design.plan != SNAPSHOTS_PLAN:  # a snapshot file's runs hold the mapped inputs
            inputs = case.properties.ensemble(inputs)
        count = len({int(m) for m in made.labels(inputs)})
    elif case.optimization and section.plan in BUILTIN_PLANS and section.plan not in STORED_PLANS:
        stored = case.realizations
        every = [int(m) for m in equal_columns(stored, sorted(stored))] if stored else [0]
        if section.plan == "file":  # as many models as the columns drawn can have
            count = min(len(set(every)), section.training)
        else:
            held = section.held_out
            count = len({every[m % len(every)] for m in range(held, held + section.training)})
    else:
        return None
    if section.validation == "folds" and _fold_by(config, model) == "model":
        count -= -(-count // section.n_folds)  # some fold leaves out as many, or more
    return count


def _check_fit(
    config: SurrogateConfig, case: SurrogateCase, design: StoredDesign | None = None
) -> None:
    """Refuse, before any run, a build whose runs the plugin says it could not be fitted on.

    ``design``, once drawn, tells the runs' models.

    Raises
    ------
    ConfigError
        With the plugin's own reason (``core.surrogates.BuildRefuser``).
    """
    model = _created(config)
    if not isinstance(model, BuildRefuser):
        return
    runs = config.design.training
    if config.design.validation == "folds":
        runs -= -(-runs // config.design.n_folds)  # the largest fold left out
    reason = model.refuses_build(BuildRequest(
        case.keys, case.fit_only_keys, case.fields, case.field_times, runs,
        bool(case.optimization), _training_models(config, model, case, design),
        config.design.plan in STORED_PLANS,
    ))  # fmt: skip
    if reason is not None:
        raise ConfigError(
            f"the surrogate {config.surrogate.model!r} cannot be fitted on this build's runs: "
            f"{reason}"
        )


def _models_rule(config: SurrogateConfig, case: SurrogateCase) -> dict[str, object] | None:
    """Return what a build that keeps models apart records of it, beside its fit.

    Which inputs make a model, and by what they are kept apart (folds, or held-out runs of a
    plugin that needs it): both may follow from the plugin, which can change under its name.
    ``None`` for a build that goes by single runs.
    """
    model = _created(config)
    if model is None:
        return None
    folds = config.design.validation == "folds"
    if (folds and _fold_by(config, model) == "run") or (
        not folds and not _leaves_out_models(model)
    ):
        return None
    made = _model_inputs(model, case)
    return None if made is None else {"by": "model", "inputs": sorted(made.names)}


def _same_models(config: SurrogateConfig, case: SurrogateCase, state: Mapping[str, object]) -> bool:
    """Whether a complete build kept apart the models its configuration asks for now.

    A plugin that cannot be asked is taken to need what it needed, unless the design says.
    """
    recorded = state.get(MODELS_RULE)
    if _created(config) is None:
        given = config.design.fold_by
        return given is None or (given == "model") == (recorded is not None)
    return _models_rule(config, case) == recorded


def _refuse_models(
    config: SurrogateConfig, model: object, held_out: Sequence[int], training: Sequence[int]
) -> None:
    """Refuse runs whose models (labels) the validation asked for cannot use.

    Raises
    ------
    ConfigError
        If there are fewer models than folds of whole models, or held-out runs share a model
        with training runs and the plugin needs them apart.
    """
    needs, name = _leaves_out_models(model), config.surrogate.model
    if config.design.validation == "folds":
        folds, found = config.design.n_folds, len({*held_out, *training})
        if _fold_by(config, model) == "model" and found < folds:
            raise ConfigError(
                f"[design] fold_by = 'model': {folds} folds need at least {folds} different "
                f"models, and the {len(held_out) + len(training)} runs have {found}; "
                + (f"the surrogate {name!r} needs whole models left out: give the runs more "
                   "models (several realizations are needed), or lower folds"
                   if needs else "use fold_by = 'run', lower folds, or give the runs more models")
            )  # fmt: skip
        return
    shared = sum(label in set(training) for label in held_out)
    if shared and needs:
        raise ConfigError(
            f"{shared} of the {len(held_out)} held-out runs have the model of a training run: "
            f"the gate would see models the surrogate {name!r} learned from; give the held-out "
            "runs models of their own (several realizations are needed), or use validation = "
            "'folds' (another build, under another name, that makes its runs again)"
        )


def _check_validation_models(config: SurrogateConfig, case: SurrogateCase) -> None:
    """Refuse, before any run, a validation by models that the configuration rules out.

    For an optimization the runs' models are known from their ids alone (their
    realizations); for other cases once the design is drawn (:func:`_check_design_models`).

    Raises
    ------
    ConfigError
        If whole models are asked for and the plugin has none, or cannot tell them; or as
        :func:`_refuse_models`.
    """
    model = _created(config)
    if model is None:
        return
    folds = config.design.validation == "folds"
    by_model = _fold_by(config, model) == "model" if folds else _leaves_out_models(model)
    if not by_model:
        return
    what = "[design] fold_by = 'model'" if folds else "held-out runs of other models"
    made = _model_inputs(model, case)
    name = config.surrogate.model
    if made is None:
        if not folds:
            return
        raise ConfigError(
            f"{what}: the surrogate {name!r} takes controls only, so its runs have no models "
            "to keep apart" + ("" if _leaves_out_models(model) else "; use fold_by = 'run'")
        )
    if made.unknown:
        raise ConfigError(
            f"{what}: the surrogate {name!r} takes controls and does not say which of the "
            "case's state variables they are, so runs of the same model cannot be told"
            + ("" if _leaves_out_models(model) else "; use fold_by = 'run'")
        )
    # Plan file draws its runs from the ensemble's columns, by the seed: which model a held-out
    # run has is known once they are drawn; the most models there can be, for folds, before.
    drawn = config.design.plan in BUILTIN_PLANS and config.design.plan not in STORED_PLANS
    if case.optimization and drawn and (folds or config.design.plan != "file"):
        held, total = config.design.held_out, config.design.held_out + config.design.training
        stored = case.realizations
        every = [int(m) for m in equal_columns(stored, sorted(stored))] if stored else [0]
        if config.design.plan == "file":  # as many models as the columns drawn can have
            every = list(range(len(set(every))))
        labels = [every[m % len(every)] for m in range(total)]
        _refuse_models(config, model, labels[:held], labels[held:])


def _check_design_models(
    config: SurrogateConfig, case: SurrogateCase, design: StoredDesign,
    failed: Collection[int] = (),
) -> None:  # fmt: skip
    """Refuse, before its runs, a drawn design as :func:`_refuse_models` does.

    ``failed``: the ids of its runs known to have failed, which give no model.
    """
    model = _created(config)
    if model is None or not (
        _leaves_out_models(model) or config.design.fold_by == "model"
    ):  # fmt: skip
        return
    made = _model_inputs(model, case)
    if made is None:
        return
    inputs: Mapping[str, NDArray[np.float64]] = {
        k: np.concatenate([design.held_out[k], v], axis=1) for k, v in design.training.items()
    }
    if design.plan != SNAPSHOTS_PLAN:  # a snapshot file's runs hold the mapped inputs
        inputs = case.properties.ensemble(inputs)
    labels = made.labels(inputs)
    held = len(design.held_out_ids)
    lost = set(failed)
    _refuse_models(
        config, model,
        [m for i, m in zip(design.held_out_ids, labels[:held], strict=True) if i not in lost],
        [m for i, m in zip(design.training_ids, labels[held:], strict=True) if i not in lost],
    )  # fmt: skip


def _check_saved_models(
    config: SurrogateConfig, case: SurrogateCase, directory: SurrogateDirectory
) -> None:
    """Refuse as :func:`_check_design_models`, before ``directory`` changes, its own design.

    Only a folder that holds this build's runs: any other is for :func:`_open_build`.
    """
    model = _created(config)
    if model is None or not (_leaves_out_models(model) or config.design.fold_by == "model"):
        return
    design = directory.load_design()
    saved = directory.read_state().get(BUILD_FINGERPRINT)
    if design is None or saved is None or saved not in (
        _fingerprint(fingerprint_parts(config, case)),
        _fingerprint(fingerprint_parts(config, case, legacy=True)),  # upgraded when opened
    ):  # fmt: skip
        return
    coarse = SurrogateDirectory(directory.path / COARSE)  # a run needs both stacks
    lost = [m for d in (directory, coarse) for m, run in d.journal().items() if not run.ok]
    _check_design_models(config, case, design, (*design.failed_ids, *lost))


def _run_models(made: _ModelInputs, *sets: SnapshotSet) -> list[RunModels]:
    """Return the models of ``sets``' runs, labelled alike; extra runs as the last set's."""
    last = sets[-1]
    blocks: list[Mapping[str, NDArray[np.float64]]] = [s.inputs for s in sets]
    blocks += [b for b in (last.calibration_inputs, last.coarse_only_inputs) if b is not None]
    joined = {n: np.concatenate([b[n] for b in blocks], axis=1) for n in last.layout.names}
    labels = made.labels(joined)
    cuts = np.cumsum([next(iter(b.values())).shape[1] for b in blocks])[:-1]
    parts = [tuple(int(m) for m in part) for part in np.split(np.asarray(labels), cuts)]
    runs, extra = parts[: len(sets)], parts[len(sets) :]
    calibration = extra.pop(0) if last.calibration_inputs is not None else ()
    coarse_only = extra.pop(0) if last.coarse_only_inputs is not None else ()
    return [RunModels(r, calibration, coarse_only) for r in runs]


def _split_of(
    config: SurrogateConfig, case: SurrogateCase, model: object, snapshots: SnapshotSet
) -> tuple[list[tuple[int, ...]], RunModels | None]:
    """Return the build's folds and, for folds of whole models, the runs' models.

    Raises
    ------
    ConfigError
        If the successful runs have fewer models than the folds of whole models asked for.
    """
    by = _fold_by(config, model)
    folds, seed = config.design.n_folds, _fold_seed(config)
    made = _model_inputs(model, case)
    logger.info(
        "folds of %ss", by,
        extra={"event": "surrogate_fold_by", "fold_by": by,
               "model_inputs": [] if made is None else list(made.names)},
    )  # fmt: skip
    if by == "model":
        _check_validation_models(config, case)
        assert made is not None  # refused above
        (models,) = _run_models(made, snapshots)
        _refuse_models(config, model, (), models.runs)
        split = fold_split_by_model(snapshots.run_ids, models.runs, folds, seed)
        of = dict(zip(snapshots.run_ids, models.runs, strict=True))
        for k, fold in enumerate(split):
            if models.calibration and set(models.calibration) <= {of[r] for r in fold}:
                logger.warning(
                    "fold %d is fitted without calibration runs: all of them have models it "
                    "leaves out (raise [design] calibration)", k,
                    extra={"event": "surrogate_fold_without_calibration", "fold": k},
                )  # fmt: skip
        return split, models
    split = fold_split(snapshots.run_ids, folds, seed)
    if made is not None:
        (models,) = _run_models(made, snapshots)
        of = dict(zip(snapshots.run_ids, models.runs, strict=True))
        inside = [{of[r] for r in fold} for fold in split]
        shared = sum(any(of[r] in other for m, other in enumerate(inside) if m != k)
                     for k, fold in enumerate(split) for r in fold)  # fmt: skip
        hint = "; [design] fold_by = 'model' keeps them together"
        _warn_shared_models(made, shared, len(of), len(set(of.values())), snapshots.inputs,
                            snapshots.layout, hint)  # fmt: skip
    return split, None


def _repeats(values: NDArray[np.float64], variable: StateVariable) -> bool:
    """Whether runs share a variable's values ``(size, n)`` as runs of one model would.

    Not a variable constant over the runs, nor runs whose single value is clipped to a bound
    (a field's many values lie on its bounds together only if they belong there: a 0/1 one).
    """
    free = np.ones(values.shape[1], dtype=bool)
    if variable.size == 1:
        free = ~np.all((values <= variable.lower) | (values >= variable.upper), axis=0)
    labels = equal_columns({"v": values}, ["v"])
    return len(set(labels.tolist())) > 1 and len(set(labels[free].tolist())) < int(free.sum())


def _warn_shared_models(
    made: _ModelInputs, shared: int, runs: int, models: int,
    inputs: Mapping[str, NDArray[np.float64]], layout: StateLayout, hint: str,
) -> None:  # fmt: skip
    """Warn that runs are validated by a surrogate fitted on other runs of the same model.

    Not with one model for every run: there is then no other model to validate on. Where the
    controls are unknown, warn if some input repeats between runs (:func:`_repeats`): the
    sign of several runs of one model.
    """
    if made.unknown:
        repeated = [v.name for v in layout.variables if _repeats(inputs[v.name], v)]
        if repeated and len(inputs) > 1:
            logger.warning(
                "some runs have equal values of %s. If they are runs of one model under other "
                "controls (the surrogate does not say which inputs are controls), the gate "
                "does not show the error on models it has not seen; otherwise nothing is wrong",
                ", ".join(repeated),
                extra={"event": "surrogate_unknown_controls", "repeated": repeated},
            )
        return
    if shared == 0 or models < 2:
        return
    logger.warning(
        "%d of %d validated runs share their model with training runs: the gate does not show "
        "the error on models the surrogate has not seen%s",
        shared, runs, hint,
        extra={"event": "surrogate_shared_models", "runs": shared, "models": models},
    )  # fmt: skip


def _held_out_training(
    config: SurrogateConfig, case: SurrogateCase, model: object, training: SnapshotSet,
    held_out: SnapshotSet,
) -> SnapshotSet:  # fmt: skip
    """Return ``training`` checked against the held-out runs' models.

    Runs that share a model are warned of or, for a plugin that needs them apart, refused; for
    such a plugin the calibration runs and coarse-only members of the held-out models go too.

    Raises
    ------
    ConfigError
        If held-out runs share a training run's model and the plugin needs them apart.
    """
    made = _model_inputs(model, case)
    if made is None:
        return training
    if _leaves_out_models(model):
        _check_validation_models(config, case)
    first, trained = _run_models(made, held_out, training)
    _refuse_models(config, model, first.runs, trained.runs)
    if _leaves_out_models(model):
        held = set(first.runs)
        if trained.calibration and set(trained.calibration) <= held:
            logger.warning(
                "the surrogate is fitted without calibration runs: all of them have models of "
                "held-out runs (raise [design] calibration)",
                extra={"event": "surrogate_without_calibration"},
            )
        if dropped := trained.shared_extras(held):
            logger.info(
                "%d extra runs of held-out models are not used",
                dropped,
                extra={"event": "surrogate_extra_runs_left_out", "runs": dropped},
            )
        return trained.without(training, held)
    both = {n: np.concatenate([held_out.inputs[n], v], axis=1) for n, v in training.inputs.items()}
    seen = set(trained.runs)
    _warn_shared_models(made, sum(m in seen for m in first.runs), held_out.n_runs,
                        len(seen | set(first.runs)), both, training.layout, "")  # fmt: skip
    return training


def _with_gradients(config: SurrogateConfig, case: SurrogateCase) -> SurrogateCase:
    """Return ``case`` whose runs return their sensitivities.

    Raises
    ------
    ConfigError
        If the stack cannot give gradients of the surrogate's inputs: a simulator without
        ``run_with_sensitivities``, parameterizations (the derivatives would be the state's,
        not the inputs'), state fields, a coarse stack, a plan other than ``prior``, ``lhs``
        and ``file``, or more than :data:`MAX_GRADIENT_VALUES` numbers.
    """
    plugin = config.surrogate.model
    # What the build itself shapes first: a field stack or a coarse one would also hide
    # the simulator's capability, and their own reason is the one to give.
    refused = [
        reason for reason, present in (
            ("state fields ([case] fields)", bool(case.fields)),
            ("a [coarse] stack", config.coarse is not None),
            (f"the plan {config.design.plan!r} (prior, lhs or file only)",
             config.design.plan not in ("prior", "lhs", "file")),
        ) if present
    ]  # fmt: skip
    if refused:
        raise ConfigError(
            f"[surrogate] {plugin} learns from the runs' gradients, which are not made with "
            + ", ".join(refused)
        )
    if not case.properties.identity:
        raise ConfigError(
            f"[surrogate] {plugin} learns from gradients with respect to its inputs, and the "
            "case's [[parameterizations]] map the state to them: not supported"
        )
    if _also_calibrates(config):
        # Its calibration runs would be run with sensitivities never used (and outside the
        # size limit's count): no plugin has both capabilities yet, so the pair is refused.
        raise ConfigError(
            f"[surrogate] {plugin} learns from the runs' gradients and calibrates a spread on "
            "calibration runs: the two together are not supported"
        )
    if not hasattr(case.simulator, "run_with_sensitivities"):
        raise ConfigError(
            f"[surrogate] {plugin} learns from the runs' gradients, and the "
            f"{case.provenance.simulator!r} simulator gives none (no run_with_sensitivities): "
            "use a simulator with sensitivities, or another surrogate"
        )
    runs = config.design.training + config.design.held_out
    values = len(case.keys) * case.input_layout.n_state * runs
    if values > MAX_GRADIENT_VALUES:
        raise ConfigError(
            f"[surrogate] {plugin}: the gradients of {len(case.keys)} keys over "
            f"{case.input_layout.n_state} inputs for {runs} runs are {values:,} numbers, over "
            f"the limit of {MAX_GRADIENT_VALUES:,}: fewer keys, inputs or runs"
        )
    return dataclasses.replace(
        case, simulator=SensitivityRun(case.simulator, case.layout.n_state), gradients=True
    )


def _spare_columns(
    config: SurrogateConfig, case: SurrogateCase, columns: int | None = None
) -> int | None:
    """Return the columns a finite ensemble leaves after the other runs (``None``: drawn).

    Plans ``file`` (its ensemble's columns) and ``run`` (its members with finite forecasts),
    after the held-out, training and coarse-only runs; never below zero. ``columns``: the
    number of a free plan's members, where the caller has read them (a store is slow to
    read, and may have grown); other plans do not read it.
    """
    section = config.design
    if columns is not None and section.plan in FREE_PLANS:
        pass
    elif section.plan == "file" and section.ensemble_file is not None:
        layout = (
            StateLayout([v for v in case.layout.variables if v.name not in case.realizations])
            if case.optimization
            else case.layout
        )
        columns = next(iter(_ensemble_file(section.ensemble_file, layout).values())).shape[-1]
    elif section.plan in FREE_PLANS:
        _, _, finite = _free_columns(section, case)
        columns = int(np.count_nonzero(finite))
    else:
        return None
    return max(int(columns) - section.training - section.held_out - section.coarse_only, 0)


def _case_cells(case: SurrogateCase) -> tuple[int, str]:
    """Return the case's size in cells for the calibration rule, and what it was read from.

    The deck's grid (``DIMENS``/``SPECGRID``, every cell, active or not: ``ACTNUM`` often sits
    in includes); without one, the largest state variable (a field has one entry per cell).
    """
    simulator = case.config.simulator
    options = {} if simulator is None else simulator.options
    template = options.get("deck_template_file")
    if template is not None:
        case_dir = options.get("case_dir")
        try:
            found = deck_layout(
                Path(str(template)), None if case_dir is None else Path(str(case_dir))
            ).get("grid")
        except (OSError, ValueError):
            found = None
        if isinstance(found, list | tuple) and found:
            dims = [int(v) for v in found]
            return int(np.prod(dims)), "grid " + " x ".join(str(d) for d in dims) + " ="
    largest = max((v.size for v in case.layout.variables), default=1)
    return int(largest), "the largest state variable,"


def calibration_count(
    config: SurrogateConfig, case: SurrogateCase, columns: int | None = None
) -> CalibrationCount:
    """Return the build's calibration runs: ``[design] calibration``, else automatic.

    Automatic (unset) with a plugin that uses them: :data:`CALIBRATION_RUNS_SMALL` for a case
    of up to :data:`SMALL_CASE_CELLS` cells (:func:`_case_cells`), else
    :data:`CALIBRATION_RUNS_LARGE`; none for an adaptive plan (its runs are chosen by the
    surrogate; not supported yet). Without such a plugin, none. Deterministic from the
    configuration and the case, so a resume draws the same. ``columns``: as
    :func:`_spare_columns`.

    Raises
    ------
    ConfigError
        If ``calibration > 0`` is given for a plugin that does not use the runs, or with an
        adaptive plan.
    """
    given = config.design.calibration
    told = _wants_calibration(config)
    wanted = bool(told)
    if config.design.held_out_digests is not None:
        named = len(config.design.calibration_digests)
        return CalibrationCount(named, "those [design] calibration_digests names", False, wanted,
                                told is not None, True, named=True)  # fmt: skip
    if config.design.plan == SNAPSHOTS_PLAN:
        named = len(read_chosen(config.design).calibration)
        if named and told is False:
            raise ConfigError(
                f"[design] runs_file names {named} calibration runs: the surrogate "
                f"{config.surrogate.model!r} does not calibrate a spread on runs of their own "
                "with these options (uses_calibration_runs), so they would not be used"
            )
        return CalibrationCount(named, "those [design] runs_file names", False, wanted,
                                told is not None, True, named=True)  # fmt: skip
    adaptive = config.design.plan not in BUILTIN_PLANS
    if given is not None:
        if given > 0 and told is False:
            raise ConfigError(
                f"[design] calibration = {given}: the surrogate {config.surrogate.model!r} "
                "does not calibrate a spread on runs of their own with these options "
                "(uses_calibration_runs), so they would not be used: remove calibration"
            )
        if given > 0 and adaptive:
            raise ConfigError(
                f"[design] calibration = {given} with the adaptive plan "
                f"{config.design.plan!r} is not supported yet: give calibration = 0 (the "
                "spread is then calibrated on the validation runs) or a core plan"
            )
        spare = _spare_columns(config, case, columns) if given > 0 else None
        if spare is not None and given > spare:
            raise ConfigError(
                f"[design] calibration = {given}: the design's ensemble leaves {spare} "
                "column(s) after the held-out, training and coarse-only runs; give at most "
                f"{spare}, or 0"
            )
        return CalibrationCount(given, f"[design] calibration = {given}", False, wanted,
                                told is not None, config.design.plan in FREE_PLANS)  # fmt: skip
    if not wanted:
        return CalibrationCount(0, None, True, False, told is not None)
    if adaptive:
        return CalibrationCount(
            0, f"the adaptive plan {config.design.plan!r} takes none yet", True, True
        )
    cells, source = _case_cells(case)
    small = cells <= SMALL_CASE_CELLS
    runs = CALIBRATION_RUNS_SMALL if small else CALIBRATION_RUNS_LARGE
    rule = (
        f"{source} {cells:,} cells {'<=' if small else '>'} {SMALL_CASE_CELLS:,}: "
        f"{runs} runs ({'small' if small else 'large'} case)"
    )
    spare = _spare_columns(config, case, columns)
    if spare is not None and spare < runs:
        # A finite ensemble (plans file, run): the automatic count takes what it leaves, so
        # a design that fitted before still does.
        rule += f", capped at the {spare} column(s) the design's ensemble leaves"
        runs = spare
    return CalibrationCount(runs, rule, True, True, True, config.design.plan in FREE_PLANS)


def _fixed_roles(
    section: DesignSection, digests: Sequence[str], ranked: Sequence[int]
) -> list[int]:
    """Return plan ``store``'s columns in the order held-out, training, calibration.

    Each role's runs are those ``[design]`` names by digest (``apex surrogate update``), the
    training ones in their ranked order. A run no role names is not used: one another process
    stored after the roles were set does not disturb the build.

    Raises
    ------
    ValueError
        If a named run is not among the store's usable ones.
    """
    assert section.held_out_digests is not None
    assert section.training_digests is not None
    column = {digests[j]: j for j in ranked}
    named = (*section.held_out_digests, *section.training_digests, *section.calibration_digests)
    missing = [d for d in named if d not in column]
    if missing:
        raise ValueError(
            f"the store has no usable run of {len(missing)} of the {len(named)} digests "
            f"[design] names, e.g. {missing[0]}"
        )
    trained = set(section.training_digests)
    return [
        *(column[d] for d in section.held_out_digests),
        *(j for j in ranked if digests[j] in trained),
        *(column[d] for d in section.calibration_digests),
    ]


def draw_design(
    config: SurrogateConfig,
    case: SurrogateCase,
    rng: np.random.Generator,
    counted: CalibrationCount | None = None,
) -> StoredDesign:
    """Draw the design ``[design]`` describes, from the stream ``design``.

    Member ids: for drawn designs, the held-out runs are ``0..H-1``, the training runs
    ``H..H+T-1``, the coarse-only ones (``[design] coarse_only = N``) ``H+T..H+T+N-1`` and
    the calibration runs (:func:`calibration_count`, ``C``) ``H+T+N..H+T+N+C-1``; for
    ``file`` and ``run``, the ensemble's columns. The coarse-only and then the calibration
    members are drawn last, so the others are those of a design without them.

    Raises
    ------
    ConfigError
        If the design cannot be drawn (unbounded box, a stored prior, too few columns).
    """
    section = config.design
    n_train, n_held, n_only = section.training, section.held_out, section.coarse_only
    n_cal = (calibration_count(config, case) if counted is None else counted).runs
    layout = case.layout
    if case.optimization:
        return _control_design(config, case, rng, n_cal)
    try:
        if section.plan == "prior":
            design = sampled_design(_prior_draw(case, "prior"), n_train, n_held, rng, n_only, n_cal)
        elif section.plan == "lhs":
            box = {}
            for variable in layout.variables:
                lower, upper = section.box.get(variable.name, (variable.lower, variable.upper))
                if not (math.isfinite(lower) and math.isfinite(upper)):
                    raise ConfigError(
                        f"plan 'lhs' needs a bounded box: state variable {variable.name!r} has "
                        f"bounds [{lower}, {upper}]; give [design.box] {variable.name} = [lo, hi]"
                    )
                box[variable.name] = (np.full(variable.size, lower), np.full(variable.size, upper))
            design = lhs_design(box, n_train, n_held, rng, n_only, n_cal)
        elif section.plan == "file":
            assert section.ensemble_file is not None
            ensemble = _ensemble_file(section.ensemble_file, layout)
            design = ensemble_design("file", ensemble, n_held, rng, n_train, n_only, n_cal)
        else:
            digests: list[str] = []
            if section.plan == "store":
                assert section.store_dir is not None
                digests, ensemble, outputs, finite = store_table(section.store_dir, case)
            else:
                ensemble, outputs, finite = _free_columns(section, case)
            # The design chooses among the members whose forecasts are finite; ids are the
            # pooled columns, so the others are recorded as failed by theirs.
            usable = np.flatnonzero(finite)
            if section.plan == "store":
                # By a keyed hash of each run's input digest, not a permutation
                # of positions, which the order of the store's runs would change. A store that
                # grew is ranked anew: only named digests (an update's) keep every run's role.
                ranked = sorted(
                    (int(j) for j in usable),
                    key=lambda j: hashlib.sha256(
                        f"{config.surrogate.seed}:{digests[j]}".encode()
                    ).hexdigest(),
                )
                if section.held_out_digests is not None:
                    ranked = _fixed_roles(section, digests, ranked)
                if len(ranked) < n_held + n_train + n_cal:
                    raise ValueError(
                        f"the ensemble has {len(ranked)} columns, fewer than the {n_held} "
                        f"held-out and {n_train} training runs asked for"
                    )
                held = ranked[:n_held]
                train = ranked[n_held : n_held + n_train]
                calibrating = ranked[n_held + n_train : n_held + n_train + n_cal]
                held_in: Mapping[str, NDArray[np.float64]] = {
                    k: np.ascontiguousarray(v[:, held]) for k, v in ensemble.items()
                }
                train_in: Mapping[str, NDArray[np.float64]] = {
                    k: np.ascontiguousarray(v[:, train]) for k, v in ensemble.items()
                }
                calibration_in: Mapping[str, NDArray[np.float64]] | None = (
                    {k: np.ascontiguousarray(v[:, calibrating]) for k, v in ensemble.items()}
                    if calibrating
                    else None
                )
            else:
                design = ensemble_design(
                    section.plan,  # type: ignore[arg-type]
                    {k: v[:, usable] for k, v in ensemble.items()}, n_held, rng, n_train,
                    n_calibration=n_cal,
                )  # fmt: skip
                assert design.training_columns is not None
                assert design.held_out_columns is not None
                held = [int(usable[c]) for c in design.held_out_columns]
                train = [int(usable[c]) for c in design.training_columns]
                calibrating = [int(usable[c]) for c in design.calibration_columns or ()]
                held_in, train_in = design.held_out, design.training
                calibration_in = design.calibration
            return StoredDesign(
                plan=section.plan,
                held_out_ids=tuple(held),
                training_ids=tuple(train),
                held_out=held_in,
                training=train_in,
                held_out_outputs=np.ascontiguousarray(outputs[:, held]),
                training_outputs=np.ascontiguousarray(outputs[:, train]),
                failed_ids=tuple(int(i) for i in np.flatnonzero(~finite)),
                # The run's forecasts again (free): further members, none trained or gated on.
                calibration_ids=tuple(calibrating),
                calibration=calibration_in,
                calibration_outputs=np.ascontiguousarray(outputs[:, calibrating])
                if calibrating
                else None,
            )
    except ValueError as error:
        raise ConfigError(f"the design cannot be drawn: {error}") from error
    if design.held_out_columns is not None and design.training_columns is not None:
        held_ids, train_ids = design.held_out_columns, design.training_columns
    else:
        held_ids = tuple(range(n_held))
        train_ids = tuple(range(n_held, n_held + n_train))
    only_ids: tuple[int, ...] = ()
    if design.coarse_only is not None:
        only_ids = design.coarse_only_columns or tuple(
            range(n_held + n_train, n_held + n_train + n_only)
        )
    calibration_ids: tuple[int, ...] = ()
    if design.calibration is not None:
        first = n_held + n_train + n_only
        calibration_ids = design.calibration_columns or tuple(range(first, first + n_cal))
    return StoredDesign(
        plan=section.plan,
        held_out_ids=held_ids,
        training_ids=train_ids,
        held_out=design.held_out,
        training=design.training,
        coarse_only_ids=only_ids,
        coarse_only=design.coarse_only,
        calibration_ids=calibration_ids,
        calibration=design.calibration,
    )


def _control_design(
    config: SurrogateConfig, case: SurrogateCase, rng: np.random.Generator, n_cal: int = 0
) -> StoredDesign:
    """Draw an optimization's design over its controls, from the stream ``design``.

    ``lhs``: a Latin hypercube over the controls' bounds (or ``[design.box]``); ``file``: the
    columns of a stored ensemble of controls. With ``[model]`` arrays each member is then
    given its realization (:meth:`SurrogateCase.with_realizations`). Member ids as for any
    drawn design: held-out ``0..H-1``, training ``H..H+T-1``.

    Raises
    ------
    ConfigError
        If the plan does not suit an optimization, or a control is unbounded.
    """
    section = config.design
    controls = [v for v in case.layout.variables if v.name not in case.realizations]
    if section.plan not in ("lhs", "file"):
        raise ConfigError(
            f"[design] plan = {section.plan!r} does not suit an optimization, which has no "
            "prior and no history-matching run: use 'lhs' over the controls' bounds, or "
            "'file' with an ensemble of controls"
        )
    unknown = sorted(set(section.box) - {v.name for v in controls})
    if unknown:
        raise ConfigError(f"[design.box] names no control: {unknown}")
    try:
        if section.plan == "lhs":
            box = {}
            for variable in controls:
                lower, upper = section.box.get(variable.name, (variable.lower, variable.upper))
                if not (math.isfinite(lower) and math.isfinite(upper)):
                    raise ConfigError(
                        f"plan 'lhs' needs bounded controls: {variable.name!r} has bounds "
                        f"[{lower}, {upper}]; give it lower and upper, or [design.box] "
                        f"{variable.name} = [lo, hi]"
                    )
                box[variable.name] = (np.full(variable.size, lower), np.full(variable.size, upper))
            design = lhs_design(box, section.training, section.held_out, rng, n_calibration=n_cal)
        else:
            assert section.ensemble_file is not None
            ensemble = _ensemble_file(section.ensemble_file, StateLayout(controls))
            design = ensemble_design(
                "file", ensemble, section.held_out, rng, section.training, n_calibration=n_cal
            )
    except ValueError as error:
        raise ConfigError(f"the design cannot be drawn: {error}") from error
    if design.held_out_columns is not None and design.training_columns is not None:
        held_ids, train_ids = design.held_out_columns, design.training_columns
    else:
        held_ids = tuple(range(section.held_out))
        train_ids = tuple(range(section.held_out, section.held_out + section.training))
    calibration_ids: tuple[int, ...] = ()
    if design.calibration is not None:
        first = section.held_out + section.training
        calibration_ids = design.calibration_columns or tuple(range(first, first + n_cal))
    return StoredDesign(
        plan=section.plan,
        held_out_ids=held_ids,
        training_ids=train_ids,
        held_out=case.with_realizations(held_ids, design.held_out),
        training=case.with_realizations(train_ids, design.training),
        calibration_ids=calibration_ids,
        calibration=None
        if design.calibration is None
        else case.with_realizations(calibration_ids, design.calibration),
    )


# ------------------------------------------------------------------------------ building


#: The case's sections that fix its runs (the method, the observations' values, the run's
#: name and executor do not).
_RUN_SECTIONS = ("state", "prior", "parameterizations", "simulator", "geophysics", "model_error")


def fingerprint_parts(
    config: SurrogateConfig, case: SurrogateCase, *, legacy: bool = False
) -> dict[str, str]:
    """Return what fixes a build's runs, part by part (a digest or a value each).

    The case's sections that shape its runs (``case.<section>``, files by content), the
    stack's provenance (``stack.<field>``: simulator, its version, its options' and deck's
    digests), the keys, the design and the seed. The plugin, its options, the gate and the
    domain's extent are left out: changing them refits on the runs already made (the runs are
    the cost). The exception: a plugin that learns from the runs' gradients
    (``uses_gradients``) adds the part ``gradients``, so switching between it and one without
    the capability is refused in the same folder (its runs were made with sensitivities, or
    not). A resume refused names the parts that differ.

    The design's files (``ensemble_file``, files its plan's options name) count by their
    content, as the stack's, so a build moved or copied with its files is the same build
    (2026-11-03; the variant smoke's cluster builds had to restamp it). A run directory
    (plan ``run``) stays by its path, as does a folder a plan's option names: their content is
    mostly outputs, which a folder's digest leaves out. ``legacy``: the design by its paths, as
    builds made before were fingerprinted (:func:`_open_build` upgrades them).
    """
    sections = case.run_sections or _RUN_SECTIONS
    document = json.loads(case.config.model_dump_json(include=set(sections)))
    parts = {f"case.{name}": _digest(_with_contents(document.get(name))) for name in sections}
    stack = case.provenance.model_dump(
        include={"simulator", "simulator_version", "options_digest", "deck_digest", "case_digest"}
    )
    parts |= {f"stack.{name}": str(value) for name, value in sorted(stack.items())}
    parts["keys"] = _digest([key_document(k) for k in case.keys])
    design = json.loads(config.design.model_dump_json())
    # The calibration runs are never in the fingerprint: drawn after every other run, they
    # change none of them, and the build reconciles its saved design with the count instead
    # (:func:`_reconciled_design`), so the fingerprint needs no plugin (a complete build is
    # found without it) and builds without calibration runs keep theirs.
    design.pop("calibration", None)
    # A validation by folds changes no run: its K and split's seed are the fit's
    # (:func:`_fit_fingerprint`), so changing them refits on the runs made. (Absent for a
    # build gated on held-out runs; the mode itself stays, with its held_out = 0.)
    design.pop("folds", None)
    design.pop("fold_seed", None)
    design.pop("fold_by", None)
    if not design.get("options"):
        # Absent before the plans' options existed: builds keep their digest.
        design.pop("options", None)
    if design.get("store_dir") is not None:
        # A store by the case's runs it holds, not its path: once they grew, another build.
        named = (
            None
            if design.get("held_out_digests") is None
            else {*design["held_out_digests"], *design["training_digests"],
                  *design.get("calibration_digests", ())}
        )  # fmt: skip
        design["store_dir"] = store_runs_digest(Path(design["store_dir"]), case, named)
    if config.design.snapshots_file is not None:
        # The file by its content and the runs by their ids, never by path.
        design["snapshots_file"] = snapshots_digest(config.design.snapshots_file)
        design["runs_file"] = json.loads(read_chosen(config.design).model_dump_json())
    if not legacy:
        if design.get("ensemble_file") is not None:
            design["ensemble_file"] = _file_contents(design["ensemble_file"])
        if design.get("options"):
            # Only options naming files (resolved against the configuration); a folder stays
            # by its path, as a run directory: a folder's digest leaves its outputs out.
            design["options"] = {
                k: _file_contents(v) if _is_path_option(k, v) else v
                for k, v in sorted(design["options"].items())
            }
    # coarse_only enters with the design only when > 0 (DesignSection's serializer leaves
    # it out otherwise), so builds without coarse-only members keep their fingerprints.
    parts["design"] = _digest(design)
    parts["seed"] = str(config.surrogate.seed)
    if case.fields:
        # The runs save the fields too: absent without them.
        snapshot: dict[str, object] = {
            "fields": list(case.fields),
            "times": list(case.field_times),
            "cells": case.field_cells,
        }
        if case.provenance.field_region is not None:
            snapshot["region"] = case.provenance.field_region  # absent before: same digests
        parts["fields"] = _digest(snapshot)  # fmt: skip
    if config.coarse is not None and case.provenance.coarse is not None:
        # The coarse stack's runs are runs too: what shapes them (absent without one).
        coarse = case.provenance.coarse.model_dump(
            include={"simulator", "simulator_version", "options_digest", "deck_digest",
                     "case_digest"}
        )  # fmt: skip
        parts["coarse"] = _digest({
            "section": _with_contents(json.loads(config.coarse.model_dump_json())),
            "stack": coarse,
        })  # fmt: skip
    if case.gradients:
        # Every run also returns its sensitivities (absent otherwise: builds keep theirs).
        parts["gradients"] = "sensitivities"
    if case.provenance.model_error_left_out:
        # The case's model error was left out: the runs are the deck's alone. Absent
        # otherwise, so such a build and the same case's without
        # [model_error] neither resume nor are confused with each other.
        parts["model_error"] = "left out: the deck alone"
    if config.design.plan not in BUILTIN_PLANS:
        # An adaptive plan's runs are chosen by the surrogate (the user,
        # 2026-11-02): its plugin and options are part of what the runs are.
        parts["surrogate"] = _digest({
            "model": config.surrogate.model,
            "options": _with_contents(config.surrogate.options),
        })  # fmt: skip
    return parts


def _file_contents(value: object) -> object:
    """Return a file's content digest for a path naming an existing file; else the value."""
    if isinstance(value, str) and Path(value).is_file():
        return {"file_sha256": provenance.file_hash(Path(value))}
    return value


def _open_build(
    directory: SurrogateDirectory, config: SurrogateConfig, case: SurrogateCase
) -> dict[str, str]:
    """Open (or resume) a build's directory; return its fingerprint's parts.

    A build fingerprinted by its design's paths (before 2026-11-03) resumes when it matches
    them, and its state is upgraded to the content fingerprint, so it is found again from
    any copy of its files. (A file changed in place at its old path cannot be told from the
    one the runs used: the upgrade takes the file as it is now.)

    A build resumed from moved design files records their new paths in its ``config.json``
    (the design section only), so that a later ``--resume`` of the directory reads them there.

    Raises
    ------
    ConfigError
        If the directory holds another build, or anything else.
    """
    parts = fingerprint_parts(config, case)
    fingerprint = _fingerprint(parts)
    saved = directory.read_state().get(BUILD_FINGERPRINT)
    if saved is not None and saved != fingerprint:
        legacy = fingerprint_parts(config, case, legacy=True)
        if saved == _fingerprint(legacy):
            directory.write_state(**{BUILD_FINGERPRINT: fingerprint}, fingerprint_parts=parts)
            logger.info(
                "build fingerprint upgraded",
                extra={"event": "surrogate_fingerprint_upgraded", "part": "design"},
            )
        else:
            before = _grown_training(directory, config, case, parts)
            saved_design = directory.load_design() if before is not None else None
            if before is not None and saved_design is not None:
                # Drawn and checked now, before the folder changes: a larger count the
                # ensemble cannot give (or anything else that refuses the design) leaves the
                # build as it was. The build draws it again (the same draws) and saves it.
                _grown_design(config, case, directory, saved_design,
                              build_streams(config.surrogate.seed)["design"],
                              calibration_count(config, case))  # fmt: skip
            if before is not None:
                # More training runs on the same columns: the build goes on with the runs
                # made, its design drawn again (and checked) at the start of the build.
                directory.write_state(
                    **{BUILD_FINGERPRINT: fingerprint}, fingerprint_parts=parts,
                    complete=False, design_grown_from=before,
                )  # fmt: skip
                logger.info(
                    "design grown",
                    extra={"event": "surrogate_design_grown", "training_before": before,
                           "training": config.design.training},
                )  # fmt: skip
    resumed = directory.open(
        kind=BUILD_FINGERPRINT,
        config_text=config.model_dump_json(indent=2),
        fingerprint=fingerprint,
        parts=parts,
    )
    if case.fields and config.design.plan != SNAPSHOTS_PLAN and not directory.journal():
        begin_activity(directory.path / ACTIVE_CELLS)  # a bank's record is copied instead
    if resumed:
        stored = json.loads((directory.path / "config.json").read_text())
        design = json.loads(config.design.model_dump_json())
        if stored.get("design") != design:
            # The same build (its fingerprint matched), its design's files elsewhere now.
            directory.write_config(json.dumps({**stored, "design": design}, indent=2))
    return parts


def _grown_training(
    directory: SurrogateDirectory,
    config: SurrogateConfig,
    case: SurrogateCase,
    parts: Mapping[str, str],
) -> int | None:
    """Return the saved build's training count if this configuration only raises it.

    A design of plan ``file`` or ``run`` permutes its ensemble's columns once by the seed:
    the held-out runs are the first, then the training runs, then the coarse-only and the
    calibration runs (:func:`apex.algorithms.surrogates.designs.ensemble_design`), and a
    member's id is its column. Raising ``training`` (nothing else) therefore keeps every
    held-out run and every training run made, and the new training runs include the old
    calibration runs (full runs, so their outputs serve): the runs are reused by id. ``None``
    when anything else differs (the directory then refuses, naming the parts).

    Raises
    ------
    ConfigError
        If only ``training`` was raised, on a plan whose ids would name other inputs
        (``prior``, ``lhs``: drawn, not columns; adaptive plans), or with coarse-only runs
        (their runs are on the coarse stack only, and would become training runs).
    """
    if config.design.plan == SNAPSHOTS_PLAN:
        return None  # its runs are named, so a longer list is another build
    state = directory.read_state()
    saved_parts = state.get("fingerprint_parts") or {}
    differ = {k for k in set(saved_parts) | set(parts) if saved_parts.get(k) != parts.get(k)}
    stored_path = directory.path / "config.json"
    if differ != {"design"} or not stored_path.is_file():
        return None
    before = json.loads(stored_path.read_text()).get("design", {}).get("training")
    if not isinstance(before, int) or before >= config.design.training:
        return None
    earlier = config.model_copy(
        update={"design": config.design.model_copy(update={"training": before})}
    )
    if fingerprint_parts(earlier, case).get("design") != saved_parts.get("design"):
        return None  # more than the training count changed
    if config.design.plan not in ("file", *FREE_PLANS):
        raise ConfigError(
            f"{directory.path} holds a surrogate build of other runs (design differ): "
            f"raising [design] training from {before} to {config.design.training} reuses the "
            "runs only with plan 'file', 'run' or 'store' (a "
            f"member is its ensemble's column); plan {config.design.plan!r} draws other "
            "inputs for the same ids: build in another output_dir"
        )
    if config.design.coarse_only > 0:
        raise ConfigError(
            f"{directory.path} holds a surrogate build of other runs (design differ): "
            "raising [design] training with coarse-only runs would make "
            "runs of the coarse stack alone training runs: build in another output_dir"
        )
    return before


def _grown_design(
    config: SurrogateConfig,
    case: SurrogateCase,
    directory: SurrogateDirectory,
    saved: StoredDesign,
    rng: np.random.Generator,
    counted: CalibrationCount,
) -> StoredDesign:
    """Return the design drawn again with more training runs, checked against the saved one.

    The held-out runs must be the same, with the same inputs, every saved training run must
    stay a training run with its inputs, and a saved calibration run the new design makes a
    training run must have its inputs too (:func:`_grown_training` says why they do).

    Raises
    ------
    ConfigError
        If the design drawn again does not keep the saved runs (or cannot be drawn).
    """
    drawn = draw_design(config, case, rng, counted)
    position = {m: j for j, m in enumerate(drawn.training_ids)}
    calibrating = [
        (j, position[m]) for j, m in enumerate(saved.calibration_ids) if m in position
    ]  # fmt: skip
    kept = drawn.held_out_ids == saved.held_out_ids and all(
        m in position for m in saved.training_ids
    ) and all(
        np.array_equal(drawn.held_out[k], saved.held_out[k])
        and np.array_equal(
            drawn.training[k][:, [position[m] for m in saved.training_ids]], saved.training[k]
        )
        and (
            not calibrating or saved.calibration is None or np.array_equal(
                drawn.training[k][:, [p for _, p in calibrating]],
                saved.calibration[k][:, [j for j, _ in calibrating]],
            )
        )
        for k in saved.held_out
    )  # fmt: skip
    if not kept:
        raise ConfigError(
            f"{directory.path}: the design drawn again with more training runs does not keep "
            "its saved runs; build in another output_dir"
        )
    return drawn


def _fingerprint(parts: Mapping[str, str]) -> str:
    return _digest(dict(parts))


def _fit_fingerprint(config: SurrogateConfig) -> str:
    # Files the options name count by their content (an edited case file refits); options
    # naming no file are unchanged, so existing builds keep their fingerprints.
    document: dict[str, object] = {
        "model": config.surrogate.model, "options": _with_contents(config.surrogate.options),
        "extent": config.surrogate.extent, "gate": json.loads(config.gate.model_dump_json()),
    }  # fmt: skip
    if config.design.validation == "folds":
        # The folds: absent for a build gated on held-out runs, whose
        # fingerprint keeps its bytes.
        validation: dict[str, object] = {
            "folds": config.design.n_folds, "fold_seed": _fold_seed(config)
        }  # fmt: skip
        # What the folds leave out may follow from the plugin: compared with the build's own
        # record instead (:func:`_same_models`).
        document["validation"] = validation
    if _has_responses(config):
        # The gate's derived data, by the groups' content: other groups are
        # another gate on the same runs.
        document["field_responses"] = _response_document(
            _case_config(config.case.config_file), config.case.outputs
        )
    document |= _cell_graph_part(config)
    document |= _pack_record_part(config)
    return _digest(document)


def _cell_graph_part(config: SurrogateConfig) -> dict[str, object]:
    """Return the digest of the cell graph a build of chosen runs fits on, or nothing.

    The graph beside the snapshot file or, once that is gone, the build's own copy: changed,
    the model and its folds are fitted again. It counts for a plugin that takes it and for a
    build that holds a copy, so a complete build is found without its plugin. Nothing for the
    other plans, whose fingerprints keep their bytes.

    Raises
    ------
    ConfigError
        If the graph beside the file is there but cannot be read, even where the build holds a
        copy: it may be another graph, and the copy would then hide it.
    """
    if config.design.snapshots_file is None:
        return {}
    beside = config.design.snapshots_file.parent / FIELDS_CONNECTIVITY
    output = config.surrogate.output_dir
    own = None if output is None else output / FIELDS_CONNECTIVITY
    copied = own is not None and own.is_file()
    if not copied and not _wants_connectivity(config.surrogate.model, config.surrogate.options):
        return {}
    for graph in (beside, own):
        if graph is None:
            continue
        try:
            with graph.open("rb") as stream:
                return {"cell_graph": hashlib.file_digest(stream, "sha256").hexdigest()}
        except FileNotFoundError:
            continue
        except OSError as error:
            raise ConfigError(f"cannot read the cell graph {graph}: {error}") from error
    return {}


def _fold_seed(config: SurrogateConfig) -> int:
    """Return the seed of a validation by folds' split (else ``[surrogate] seed``)."""
    seed = config.design.fold_seed
    return config.surrogate.seed if seed is None else seed


def _fold_key(
    config: SurrogateConfig,
    snapshots: SnapshotSet,
    fold: int,
    runs: Sequence[int],
    cell_graph: Mapping[str, object],
) -> str:
    """Return what a fold's saved predictions were made of, as a digest.

    The plugin and its options (files by content), the snapshots, the fold's runs, its
    generator's seed and the cell graph of chosen runs (:func:`_cell_graph_part`): a fold
    saved under another key is fitted again.
    """
    return _digest({
        "model": config.surrogate.model, "options": _with_contents(config.surrogate.options),
        "snapshots": snapshots.digest(), "fold": fold, "runs": [int(r) for r in runs],
        "seed": config.surrogate.seed, **cell_graph,
    })  # fmt: skip


@dataclass(frozen=True)
class BuildResult:
    """A build's outcome: its directory and summary."""

    path: Path
    summary: SurrogateBuildSummary

    @property
    def complete(self) -> bool:
        """Whether every run was made and the model written."""
        return self.summary.status == "complete"


def plan_build(config: SurrogateConfig) -> SurrogateBuildPlan:
    """Return what a build will cost (``apex validate``); nothing runs.

    Raises
    ------
    ConfigError
        If the configuration, its case or its plugin is invalid.
    """
    problems = _model_problems(config)
    # The case's keys and the design plan are checked whether or not the plugin is
    # installed, so that validation says everything a build would refuse, not only the first.
    loaded = None
    try:
        case_config = _case_config(config.case.config_file)
        keys, variances = case_keys(case_config, config.case.outputs)
        loaded = (case_config, keys, variances)
        purpose = _purpose_problem(config, case_config)
        if purpose is not None:
            problems.append(purpose)
        fields = _fields_problem(config)
        if fields is not None:
            problems.append(fields)
    except (ConfigError, PluginError) as error:
        problems.append(str(error))
    except (TypeError, ValueError) as error:  # e.g. a response objective's options
        problems.append(f"invalid case for a surrogate: {error}")
    try:
        design_plan(config)  # an unknown plan, its options, the surrogate it needs
    except ConfigError as error:
        problems.append(str(error))
    if problems or loaded is None:
        raise ConfigError("\n".join(problems))
    assert config.surrogate.output_dir is not None
    case = _build_case(config, loaded)
    counted = calibration_count(config, case)
    _check_validation_models(config, case)
    _check_fit(config, case)
    fold_by = _planned_fold_by(config)
    warnings = []
    notice = counted.notice()
    if notice is not None:
        # The extra runs' cost (or the calibration without them), stated wherever the plan is
        # read: apex validate, REST, the web UI, the assistant's tools and the planner.
        warnings.append(notice)
    if case.derived is not None and case.derived.reported:
        warnings.append(
            f"the runs save {', '.join(sorted(case.derived.reported))} at "
            f"{', '.join(case.field_times)} for the [[field_responses]] "
            f"({', '.join(sorted(case.derived.operators))}), which are gated; the field itself "
            "is measured, not required to pass (list it in [case] fields to require it)"
        )
    if config.design.validation == "folds":
        # Stated wherever the plan is read: the verdict will be on the procedure.
        warnings.append(
            f"[design] validation = 'folds' ({config.design.n_folds} folds): {FOLDS_NOTE}"
            + (FOLDS_BY_MODEL_NOTE if fold_by == "model" else "")
        )
    if config.design.plan == "lhs" and case.layout.n_state > 50:
        warnings.append(
            f"a Latin hypercube over {case.layout.n_state} state entries spreads few runs over "
            "many coordinates; a field's design is better drawn from its prior (plan 'prior')"
        )
    if config.design.plan in FREE_PLANS:
        _, _, finite = _free_columns(config.design, case)
        available = int(np.count_nonzero(finite))
        wanted = config.design.training + config.design.held_out + counted.runs
        if available < wanted:
            source = config.design.run_dir or config.design.store_dir
            raise ConfigError(
                f"{source} holds {available} members with finite forecasts, "
                f"fewer than the {wanted} the design asks for"
                + (f" (with {counted.runs} calibration runs)" if counted.runs else "")
            )
    if config.design.plan == SNAPSHOTS_PLAN:
        check_chosen(config.design, case)  # every id, key and field the build would refuse
    runs = (
        0
        if config.design.plan in STORED_PLANS
        else config.design.training + config.design.held_out + counted.runs
    )
    fine_runs = runs
    if config.coarse is not None and config.design.plan not in STORED_PLANS:
        # Every run also on the coarse stack, the calibration runs excepted
        # (their spread is the fine model's), and the members run on it only.
        runs = 2 * runs - counted.runs + config.design.coarse_only
    # No new fine runs (plan 'run'; refused with fields today): no state files to state.
    per_run = (
        None
        if not case.fields or case.field_bytes_per_value is None or fine_runs == 0
        else state_output_bytes(
            case.field_cells, len(case.fields), len(case.field_times), case.field_bytes_per_value
        )
    )
    return SurrogateBuildPlan(
        name=config.surrogate.name,
        model=config.surrogate.model,
        plan=config.design.plan,
        training=config.design.training,
        held_out=config.design.held_out,
        folds=config.design.n_folds if config.design.validation == "folds" else None,
        fold_by=fold_by,
        simulator_runs=runs,
        coarse_only=config.design.coarse_only,
        calibration=counted.runs,
        calibration_rule=counted.rule,
        keys=len(_gated_keys(case)),
        datatypes=sorted({k.datatype for k in _gated_keys(case)}),
        measure="relative" if case.variances is None else "sigma_ratio",
        simulator=case.provenance.simulator,
        executor=case.config.execution.name,
        inputs=case.input_layout.n_state,
        output_dir=str(config.surrogate.output_dir),
        warnings=warnings,
        state_bytes_per_run=per_run,
        # The fine runs only: the coarse stack saves no fields.
        state_bytes=None if per_run is None else per_run * fine_runs,
        state_bytes_per_value=None if per_run is None else case.field_bytes_per_value,
    )


def build(
    path: Path,
    *,
    progress: ProgressReporter | None = None,
    max_runs: int | None = None,
    runs_only: bool = False,
) -> BuildResult:
    """Start or resume the build ``path`` describes (``apex surrogate build CONFIG``)."""
    return build_config(
        load_surrogate_config(path), progress=progress, max_runs=max_runs, runs_only=runs_only
    )


def resume_build(
    path: Path,
    *,
    progress: ProgressReporter | None = None,
    max_runs: int | None = None,
    stopped: Callable[[], bool] | None = None,
    runs_only: bool = False,
) -> BuildResult:
    """Continue the build in the directory ``path`` from its saved configuration.

    Raises
    ------
    ConfigError
        If ``path`` holds no surrogate build.
    """
    directory = SurrogateDirectory(path)
    if not SurrogateDirectory.holds_build(path):
        raise ConfigError(f"{path} holds no surrogate build")
    config = SurrogateConfig.model_validate_json((directory.path / "config.json").read_text())
    return build_config(
        config, progress=progress, max_runs=max_runs, stopped=stopped, runs_only=runs_only
    )


@once_per_operation()
def build_config(
    config: SurrogateConfig,
    *,
    progress: ProgressReporter | None = None,
    max_runs: int | None = None,
    stopped: Callable[[], bool] | None = None,
    own_logging: bool = True,
    runs_only: bool = False,
) -> BuildResult:
    """Start or resume a build from a resolved configuration (one process per directory).

    ``own_logging = False`` keeps the caller's logging (a model updated at a run's end logs
    into that run's events), instead of pointing it at the build's folder.

    ``stopped`` (a job's stop decision 4) is checked between waves of
    member runs; once true the build ends as stopped, its finished members kept.

    ``runs_only`` (``--runs-only``) makes the design's runs, writes
    ``snapshots.npz`` and stops: nothing is fitted or gated, and the folder is marked so
    (``summary.json``'s ``runs_only``). The same build without it fits on those runs. A
    complete build is returned as it is.

    Raises
    ------
    ConfigError
        If the configuration, its case or its plugin is invalid, or the directory holds a
        build of other runs; ``runs_only`` with a plan that simulates nothing, or one whose
        runs the surrogate's fits choose.
    WorkflowError
        If too many runs fail.
    """
    assert config.surrogate.output_dir is not None
    with exclusive(config.surrogate.output_dir, "surrogate build"):
        return _build(
            config,
            progress,
            max_runs,
            _with_stop_file(config.surrogate.output_dir, stopped),
            own_logging=own_logging,
            runs_only=runs_only,
        )


#: The file ``apex stop`` and a job's stop write in the folder of what they stop.
STOP_FILE = "stop_requested"


def _with_stop_file(folder: Path, stopped: Callable[[], bool] | None) -> Callable[[], bool] | None:
    """Return ``stopped`` that also reads ``folder``'s stop file, cleared first (a job's).

    A stop asked before this start (it ended an earlier job, or was never read) is not one
    for it, so the file is removed; the caller holds the folder's lock. Without ``stopped``
    (the CLI) nothing changes: one batch, as before.
    """
    if stopped is None:
        return None
    stop_file = Path(folder) / STOP_FILE
    stop_file.unlink(missing_ok=True)
    return lambda: stopped() or stop_file.exists()


def _model_problems(config: SurrogateConfig) -> list[str]:
    """Return what is wrong with ``[surrogate] model`` and its options (empty when valid)."""
    plugin = check_options("surrogate_models", config.surrogate.model, config.surrogate.options)
    return ["[surrogate]: " + "; ".join(plugin)] if plugin else []


def _purpose_problem(
    config: SurrogateConfig, case: HistoryMatchConfig | OptimizationConfig
) -> str | None:
    """Return why the plugin cannot serve what the build is for, or ``None``.

    A build over an optimization's controls whose outputs are its objective's response keys
    (``outputs = "responses"``) is for that optimization: the plugin, as its options make
    it, must meet the optimization's requirement (the user,
    2026-11-21: it takes the controls), refused before any run. Other builds are not: a
    history-matching case's model may serve predictions, and an optimization's listed
    series a prediction's control scenario, which do not need the state or the controls.
    A plugin that is not installed, or refuses its options, is left to the checks that say
    so (:func:`_model_problems`, the fit).
    """
    if not (isinstance(case, OptimizationConfig) and config.case.outputs == "responses"):
        return None
    try:
        model = surrogate_models.create(config.surrogate.model, **config.surrogate.options)
    except (PluginError, ImportError, TypeError, ValueError, ConfigError, OSError):
        return None
    problem = workflow_refusal("optimization", model, config.surrogate.model)
    if problem is None:
        return None
    return (
        f"[surrogate]: {problem}: the case is an optimization's and its outputs are the "
        "objective's responses, so the model would serve that optimization"
    )


def _fields_problem(config: SurrogateConfig) -> str | None:
    """Return why the plugin, as its options make it, cannot predict the build's fields.

    Asked before any run, for the fit would refuse them after. A class without
    ``predict_fields`` is :func:`design_plan`'s to refuse; a plugin that is not installed, or
    refuses its options, is left to the checks that say so (as :func:`_purpose_problem`).
    """
    if not (config.case.fields or _has_responses(config)):
        return None
    try:
        factory = surrogate_models.factory(config.surrogate.model)
        model = surrogate_models.create(config.surrogate.model, **config.surrogate.options)
    except (PluginError, ImportError, TypeError, ValueError, ConfigError, OSError):
        return None
    if not callable(getattr(factory, "predict_fields", None)) or predicts_fields(model):
        return None
    if not _has_responses(config) and set(config.case.fields) <= set(fit_fields_of(model)):
        return None  # saved for its fit only
    return (
        f"[case] fields{_RESPONSES_TOO if _has_responses(config) else ''}: the surrogate "
        f"{config.surrogate.model!r} predicts no fields with its [surrogate] options: "
        "change them (an option such as outputs), or remove fields"
    )


def _build_case(
    config: SurrogateConfig,
    loaded: tuple[
        HistoryMatchConfig | OptimizationConfig,
        tuple[DataKey, ...],
        NDArray[np.float64] | None,
    ]
    | None = None,
    *,
    cell_graph: bool = False,
) -> SurrogateCase:
    """Compose a build's stack; ``loaded`` is its case and keys when already read.

    ``cell_graph`` records the first run's mesh and cell graph, whatever the plugin, for the
    models later built from the runs (``--runs-only``).
    """
    if loaded is None:
        case_config = _case_config(config.case.config_file)
        keys, variances = case_keys(case_config, config.case.outputs)
    else:
        case_config, keys, variances = loaded
    assert config.surrogate.output_dir is not None
    outputs = derived_data(
        case_config, keys, variances, config.case.fields, config.case.field_times
    )
    case = surrogate_case(
        case_config, outputs.keys, outputs.variances, execution=config.execution,
        output_dir=config.surrogate.output_dir, coarse=config.coarse,
        fields=outputs.fields, field_times=outputs.field_times, derived=outputs.derived,
        field_cells=config.case.field_cells, field_plugin=config.surrogate.model,
        field_region=config.case.field_region, reference_pack=config.case.reference_pack,
        # the first run's cells and faces, for a plugin that takes them
        # (chosen runs have theirs beside their file: _copy_connectivity).
        connectivity_file=(
            config.surrogate.output_dir / FIELDS_CONNECTIVITY
            if config.design.plan != SNAPSHOTS_PLAN and (cell_graph
                or _wants_connectivity(config.surrogate.model, config.surrogate.options))
            and (outputs.fields or not _wants_gradients(config)) else None
        ),
    )  # fmt: skip
    series = config.case.fit_only
    if series is not None:
        # Responses for the plugin's fit only, after the keys and fields.
        extra = tuple(DataKey(t, v) for v in series.vectors for t in series.times)
        check_key_times(extra)
        both = sorted({str(k) for k in extra} & {str(k) for k in case.keys})
        if both:
            raise ConfigError(f"[case] fit_only lists the surrogate's own outputs: {both[:3]}")
        if _wants_gradients(config):
            raise ConfigError("[case] fit_only is not taken with a plugin that uses gradients")
        case = dataclasses.replace(case, fit_only_keys=extra)
    return _with_gradients(config, case) if _wants_gradients(config) else case


def _members(
    ids: Sequence[int], blocks: Mapping[str, NDArray[np.float64]]
) -> list[tuple[int, dict[str, NDArray[np.float64]]]]:
    return [(int(m), {k: v[:, j] for k, v in blocks.items()}) for j, m in enumerate(ids)]


def _snapshot_set(
    case: SurrogateCase,
    ids: Sequence[int],
    blocks: Mapping[str, NDArray[np.float64]],
    outputs: Mapping[int, NDArray[np.float64]],
    provenance_: SnapshotProvenance,
    failed: Sequence[int],
    coarse: Mapping[int, NDArray[np.float64]] | None = None,
    coarse_only: tuple[Mapping[str, NDArray[np.float64]], NDArray[np.float64]] | None = None,
    calibration: tuple[Mapping[str, NDArray[np.float64]], NDArray[np.float64], tuple[int, ...]]
    | None = None,
) -> SnapshotSet:
    """Return the successful members of ``ids`` as snapshots of the surrogate's inputs.

    With ``coarse`` (a coarse stack's values by member), only members with both, and the
    coarse values as the set's ``coarse_outputs``; ``coarse_only`` (the coarse-only
    members' inputs and outputs, :func:`_coarse_only_snapshots`) and ``calibration`` (the
    calibration runs', :func:`_calibration_snapshots`) go with the set whole.
    """
    columns = [
        j for j, m in enumerate(ids)
        if int(m) in outputs and (coarse is None or int(m) in coarse)
    ]  # fmt: skip
    state = {k: np.ascontiguousarray(v[:, columns]) for k, v in blocks.items()}
    inputs = case.properties.ensemble(state)
    n_keys = len(case.keys)
    stacked = np.stack([outputs[int(ids[j])] for j in columns], axis=-1)
    gradients = None
    if case.gradients:
        # Each run's output is [values, Jacobian.ravel()] (SensitivityRun); no fields here.
        n_state = case.layout.n_state
        if stacked.shape[0] != n_keys * (1 + n_state):
            raise WorkflowError(
                f"the runs' outputs hold {stacked.shape[0]} numbers, not {n_keys} values and "
                f"their {n_keys} x {n_state} gradients: runs made without sensitivities"
            )
        gradients = np.ascontiguousarray(stacked[n_keys:].reshape(n_keys, n_state, len(columns)))
        stacked = stacked[:n_keys]
    values = stacked.reshape(len(case.run_keys), len(columns))
    n_fit = len(case.fit_only_keys)
    fit_only = np.ascontiguousarray(values[len(values) - n_fit :]) if n_fit else None
    values = values[: len(values) - n_fit]
    return SnapshotSet(
        layout=case.input_layout,
        inputs={k: np.ascontiguousarray(v) for k, v in inputs.items()},
        keys=case.keys,
        outputs=np.ascontiguousarray(values[:n_keys]),
        fit_only_keys=case.fit_only_keys,
        fit_only_outputs=fit_only,
        fields=split_fields(values[n_keys:], case.fields, case.field_times, case.field_cells)
        if case.fields
        else {},
        field_times=case.field_times,
        run_ids=tuple(int(ids[j]) for j in columns),
        provenance=provenance_,
        failed=tuple(int(m) for m in failed),
        coarse_outputs=None
        if coarse is None
        else np.stack([coarse[int(ids[j])] for j in columns], axis=-1).reshape(
            len(case.keys), len(columns)
        ),
        coarse_only_inputs=None if coarse_only is None else coarse_only[0],
        coarse_only_outputs=None if coarse_only is None else coarse_only[1],
        gradients=gradients,
        calibration_inputs=None if calibration is None else calibration[0],
        calibration_outputs=None if calibration is None else calibration[1],
        calibration_ids=() if calibration is None else calibration[2],
    )


def _calibration_snapshots(
    case: SurrogateCase, design: StoredDesign, values: Mapping[int, NDArray[np.float64]]
) -> tuple[dict[str, NDArray[np.float64]], NDArray[np.float64], tuple[int, ...]] | None:
    """Return the successful calibration runs as the surrogate's inputs, outputs and ids.

    ``({variable: (size, n)}, (n_keys, n), (n,))`` in the design's order, the inputs mapped
    by the case's parameterizations (the scalar keys only: no fields); ``None`` if none
    succeeded or there are none.
    """
    if design.calibration is None:
        return None
    columns = [j for j, m in enumerate(design.calibration_ids) if int(m) in values]
    if not columns:
        return None
    state = {k: np.ascontiguousarray(v[:, columns]) for k, v in design.calibration.items()}
    inputs = case.properties.ensemble(state)
    ids = tuple(int(design.calibration_ids[j]) for j in columns)
    n_keys = len(case.keys)
    # A run's values cover the run keys (fields after the scalar keys): the scalar ones only.
    outputs = np.stack([np.asarray(values[m])[:n_keys] for m in ids], axis=-1)
    return (
        {k: np.ascontiguousarray(v) for k, v in inputs.items()},
        np.ascontiguousarray(outputs),
        ids,
    )


def _coarse_only_snapshots(
    case: SurrogateCase, design: StoredDesign, values: Mapping[int, NDArray[np.float64]]
) -> tuple[dict[str, NDArray[np.float64]], NDArray[np.float64]] | None:
    """Return the successful coarse-only members as the surrogate's inputs and outputs.

    ``({variable: (size, n)}, (n_keys, n))`` in the design's order, the inputs mapped by
    the case's parameterizations (not the coarse stack's: the surrogate's inputs are the
    fine stack's); ``None`` if none succeeded.
    """
    if design.coarse_only is None:
        return None
    columns = [j for j, m in enumerate(design.coarse_only_ids) if int(m) in values]
    if not columns:
        return None
    state = {k: np.ascontiguousarray(v[:, columns]) for k, v in design.coarse_only.items()}
    inputs = case.properties.ensemble(state)
    outputs = np.stack([values[int(design.coarse_only_ids[j])] for j in columns], axis=-1).reshape(
        len(case.keys), len(columns)
    )
    return (
        {k: np.ascontiguousarray(v) for k, v in inputs.items()},
        np.ascontiguousarray(outputs),
    )


def _initial_adaptive_design(
    config: SurrogateConfig, case: SurrogateCase, plan: AdaptiveDesign, rng: np.random.Generator
) -> StoredDesign:
    """Return an adaptive plan's first design: the held-out runs, then the initial ones."""
    n_train, n_held = config.design.training, config.design.held_out
    n_initial = int(plan.initial_runs(n_train))
    if not 2 <= n_initial <= n_train:
        raise ConfigError(
            f"the design plan {config.design.plan!r} starts with {n_initial} runs: it needs "
            f"2 to training = {n_train}"
        )
    try:
        drawn = sampled_design(_prior_draw(case, config.design.plan), n_initial, n_held, rng)
    except ValueError as error:
        raise ConfigError(f"the design cannot be drawn: {error}") from error
    return StoredDesign(
        plan=config.design.plan,
        held_out_ids=tuple(range(n_held)),
        training_ids=tuple(range(n_held, n_held + n_initial)),
        held_out=drawn.held_out,
        training=drawn.training,
    )


def _adaptive_design(
    design: StoredDesign,
    initial: int,
    pool: Mapping[str, NDArray[np.float64]],
    batches: Sequence[Sequence[int]],
) -> StoredDesign:
    """Return the design of the initial training runs and the pool's chosen columns.

    Member ids: the held-out runs', then the training runs' in order, contiguous.
    """
    chosen = [i for batch in batches for i in batch]
    start = design.training_ids[0]
    return StoredDesign(
        plan=design.plan,
        held_out_ids=design.held_out_ids,
        training_ids=tuple(range(start, start + initial + len(chosen))),
        held_out=design.held_out,
        training={
            k: np.ascontiguousarray(np.concatenate(
                [np.asarray(design.training[k])[:, :initial], pool[k][:, chosen]], axis=1
            ))
            for k in design.training
        },
    )  # fmt: skip


def _run_adaptive(
    config: SurrogateConfig,
    case: SurrogateCase,
    directory: SurrogateDirectory,
    plan: AdaptiveDesign,
    design: StoredDesign,
    plan_provenance: SnapshotProvenance,
    *,
    keep: str,
    max_runs: int | None,
    progress: ProgressReporter | None,
    stopped: Callable[[], bool] | None = None,
) -> tuple[StoredDesign, MembersOutcome]:
    """Run an adaptive design's batches until ``training`` runs are made.

    Each round runs the members not finished, fits the surrogate on the training runs so far
    (stream ``design_fit``, its state checkpointed per batch) and asks the plan for the next
    batch from the pool (prior draws from the ``design`` stream's state after the first
    design, so a resume redraws the same pool). The batches chosen are in ``state.json``;
    a resume reruns no choice already made. Returns the design and the last outcome (not
    complete when ``max_runs`` stopped it).
    """
    n_train = config.design.training
    saved = dict(directory.read_state()["adaptive"])
    pool_rng = np.random.default_rng()
    pool_rng.bit_generator.state = saved["pool_stream"]
    pool = _prior_draw(case, config.design.plan)(int(plan.candidate_runs()), pool_rng)
    pool_inputs = case.properties.ensemble(pool)
    n_pool = next(iter(pool.values())).shape[1]
    batches = [[int(i) for i in batch] for batch in saved.get("batches", [])]
    taken = {i for batch in batches for i in batch}
    # The state is the record: the training runs are the initial ones and the pool's columns
    # of the batches chosen (a design saved behind its state is rebuilt from it).
    design = _adaptive_design(design, int(saved["initial"]), pool, batches)
    directory.save_design(design, case.layout)
    budget = max_runs
    while True:
        members = _members(design.held_out_ids, design.held_out) + _members(
            design.training_ids, design.training
        )
        before = len(directory.journal())
        outcome = run_members(
            directory, case.simulator, case.executor, members, case.run_keys, label="design",
            keep_simulations=keep, max_runs=budget, progress=progress,
            stopped=stopped,
        )  # fmt: skip
        if budget is not None:
            budget = max(budget - (len(directory.journal()) - before), 0)
        if not outcome.complete or len(design.training_ids) >= n_train:
            return design, outcome
        if stopped is not None and stopped():
            # Before the next fit and batch (a fit may take hours): the resume continues.
            return design, dataclasses.replace(outcome, stopped=True)
        for label, ids in (("held-out", design.held_out_ids), ("training", design.training_ids)):
            check_success(label, len(ids), sum(int(m) in outcome.failed for m in ids),
                          config.design.min_success_fraction)  # fmt: skip
        failed_ids = sorted(outcome.failed)
        training = _snapshot_set(case, design.training_ids, design.training, dict(outcome.values),
                                 plan_provenance, failed_ids)  # fmt: skip
        fit_rng = np.random.default_rng()
        fit_rng.bit_generator.state = saved["fit_stream"]
        section = config.surrogate
        try:
            model = surrogate_models.create(section.model, **section.options)
            model.fit(training, fit_rng)
        except (TypeError, ValueError, ArithmeticError, LookupError, AttributeError) as error:
            raise ConfigError(
                f"the surrogate {section.model!r} cannot be fitted between the design's "
                f"batches: {type(error).__name__}: {error}"
            ) from error
        remaining = [i for i in range(n_pool) if i not in taken]
        count = min(int(plan.batch_runs()), n_train - len(design.training_ids), len(remaining))
        if count < 1:
            raise ConfigError(
                f"the design plan {config.design.plan!r}'s pool is used up before {n_train} "
                "training runs: raise its candidates"
            )
        candidates = {k: np.ascontiguousarray(v[:, remaining]) for k, v in pool_inputs.items()}
        try:
            picks = [int(p) for p in plan.choose(
                model, training.inputs, candidates, count, keys=case.keys,
                variances=case.variances,
            )]  # fmt: skip
        except (TypeError, ValueError) as error:
            raise ConfigError(f"the design plan {config.design.plan!r}: {error}") from error
        if (
            len(picks) != count
            or len(set(picks)) != count
            or not all(0 <= p < len(remaining) for p in picks)
        ):
            raise PluginError(
                f"the design plan {config.design.plan!r} chose {picks}, not {count} distinct "
                f"candidates of {len(remaining)}"
            )
        chosen = [remaining[p] for p in picks]
        taken.update(chosen)
        batches.append(chosen)
        saved["batches"] = batches
        saved["fit_stream"] = fit_rng.bit_generator.state
        directory.write_state(adaptive=saved)  # the record first, then the design from it
        design = _adaptive_design(design, int(saved["initial"]), pool, batches)
        directory.save_design(design, case.layout)
        logger.info(
            "design batch chosen",
            extra={"event": "surrogate_design_batch", "batch": len(saved["batches"]),
                   "runs": count, "training": len(design.training_ids)},
        )  # fmt: skip


def _model_files(directory: SurrogateDirectory) -> tuple[Path, ...]:
    """Return the files a build's model needs: without one of them it is fitted again."""
    files = (directory.model, directory.model.with_suffix(".npz"))
    try:
        pack = json.loads(directory.model.read_bytes()).get("reference_pack")
    except (OSError, ValueError):  # no model yet, or a damaged one, which its reader refuses
        return files
    return files if not pack else (*files, directory.model.with_name(Path(pack["file"]).name))


def _model_intact(directory: SurrogateDirectory) -> bool:
    """Whether a build's model has all its files, its reference pack unchanged.

    The pack is read only when a run needs it, so a changed one would otherwise be found
    there, and building again would not mend it.
    """
    if not all(f.is_file() for f in _model_files(directory)):
        return False
    try:
        pack = json.loads(directory.model.read_bytes()).get("reference_pack")
    except (OSError, ValueError):  # a damaged manifest: its reader refuses it
        return True
    if not pack:
        return True
    stored = directory.model.with_name(Path(pack["file"]).name)
    return bool(provenance.file_hash(stored) == pack["sha256"])


def _calibration_digest(design: StoredDesign) -> str:
    """Return a digest of a design's calibration runs: their ids and inputs, in order."""
    digest = hashlib.sha256(b"apex-calibration-runs-1\n")
    digest.update(np.asarray(design.calibration_ids, dtype="<i8").tobytes())
    for name in sorted(design.calibration or {}):
        value = np.ascontiguousarray((design.calibration or {})[name], dtype="<f8")
        digest.update(name.encode() + repr(value.shape).encode() + value.tobytes())
    return digest.hexdigest()


def _reconciled_design(
    config: SurrogateConfig,
    case: SurrogateCase,
    directory: SurrogateDirectory,
    design: StoredDesign,
    counted: CalibrationCount,
) -> StoredDesign:
    """Return the saved design with ``counted.runs`` calibration runs (saved if it changed).

    The calibration runs are drawn last, so a design with another count has the same other
    runs: the design is drawn again from the seed (checked to give the same other runs) with
    the new count, or its calibration runs are dropped (``0``). Members are reused by id, so
    a drawn plan (``prior``, ``lhs``) refuses the change once a member of the old or the new
    calibration ids was made (journalled, or saved by a worker before a stop): the id would
    name other inputs. With ``file`` and ``run`` an id is its ensemble's column, so the
    change is safe.

    Raises
    ------
    ConfigError
        If the count changes on a drawn plan after calibration runs were made there, or the
        design drawn again does not give the saved runs.
    """
    runs = counted.runs
    have = len(design.calibration_ids)
    if have == runs:
        return design
    if runs == 0:
        changed = dataclasses.replace(
            design, calibration_ids=(), calibration=None, calibration_outputs=None
        )
        if have:
            # What was made, so that drawing the same runs again later is known to be safe.
            directory.write_state(calibration_dropped=_calibration_digest(design))
    else:
        drawn = draw_design(config, case, build_streams(config.surrogate.seed)["design"], counted)
        same = drawn.held_out_ids == design.held_out_ids and drawn.training_ids == (
            design.training_ids
        ) and drawn.coarse_only_ids == design.coarse_only_ids and all(
            np.array_equal(drawn.held_out[k], design.held_out[k])
            and np.array_equal(drawn.training[k], design.training[k])
            for k in design.held_out
        )  # fmt: skip
        if not same:
            raise ConfigError(
                f"{directory.path}: the design drawn again does not give its saved runs; "
                "build in another output_dir"
            )
        if config.design.plan not in ("file", *FREE_PLANS):
            journal = directory.journal()
            ids = set(design.calibration_ids) | set(drawn.calibration_ids)
            made = sorted(
                m for m in ids if m in journal or directory.member_file(m).is_file()
            )  # fmt: skip
            # The runs dropped before, drawn again exactly (the count they were made with):
            # their ids name the same inputs.
            again = not have and directory.read_state().get(
                "calibration_dropped"
            ) == _calibration_digest(drawn)
            if made and not again:
                raise ConfigError(
                    f"{directory.path}: calibration runs of another count were made here "
                    f"(members {', '.join(map(str, made[:5]))}"
                    + (", ..." if len(made) > 5 else "")
                    + f"); {runs} would reuse their outputs for other inputs: keep the count "
                    "they were made with, give [design] calibration = 0, or build in another "
                    "output_dir"
                )
        changed = dataclasses.replace(
            design, calibration_ids=drawn.calibration_ids, calibration=drawn.calibration,
            calibration_outputs=drawn.calibration_outputs,
        )  # fmt: skip
    directory.save_design(changed, case.layout)
    logger.info(
        "the design's calibration runs changed",
        extra={"event": "surrogate_design_calibration", "before": have, "after": runs},
    )
    return changed


def _lenient_count(config: SurrogateConfig, case: SurrogateCase) -> CalibrationCount:
    """Return the calibration count for a completion check, never failing on the plugin.

    A plugin that refuses its options (since the build: say, an update) or a design source
    that cannot be read (a moved ensemble) leaves the count unknown, so a complete build is
    still found; a build that has to run reports those failures itself. Any other exception
    from the plugin's constructor (a ``RuntimeError``, ``KeyError``: a bug) propagates, loudly,
    as it would in the build. It fails open: a
    complete build of plan ``run`` whose run directory is gone is returned as made, even one
    that, read, would now be given calibration runs (``plan_build`` refuses it).
    """
    try:
        return calibration_count(config, case)
    except (ConfigError, OSError):
        return CalibrationCount(0, None, True, False, known=False)


def _same_calibration(
    config: SurrogateConfig, directory: SurrogateDirectory, counted: CalibrationCount
) -> bool:
    """Whether a complete build's saved design has the calibration runs ``counted`` asks for.

    A plugin that is not installed cannot be asked: a complete build is then taken as made
    (unless ``[design] calibration`` gives another count than it has). So a Laplace build
    made before calibration runs existed is not complete once it would get them: its next
    build adds them and refits, as its plan and charge count them.
    """
    design = directory.load_design()
    have = 0 if design is None else len(design.calibration_ids)
    if not counted.known:
        given = config.design.calibration
        return given is None or given == have
    return have == counted.runs


def runs_made(build_dir: Path) -> int:
    """Return the simulator runs a build has made of its current design (resume's charge).

    Members journalled whose ids are the saved design's (held-out, training, calibration;
    the coarse stack's, coarse-only too): runs of a design changed since (calibration runs
    dropped) are not left to pay for.
    """
    directory = SurrogateDirectory(build_dir)
    design = directory.load_design()
    if design is None:
        return 0
    fine = {*design.held_out_ids, *design.training_ids, *design.calibration_ids}
    made = sum(1 for m in directory.journal() if m in fine)
    if (build_dir / COARSE).is_dir():
        coarse = {*design.held_out_ids, *design.training_ids, *design.coarse_only_ids}
        made += sum(1 for m in SurrogateDirectory(build_dir / COARSE).journal() if m in coarse)
    return made


def _completed_build(directory: SurrogateDirectory, config: SurrogateConfig) -> BuildResult | None:
    """Return the complete build of ``config`` in ``directory``, read only; else ``None``.

    The marker of :func:`_build`'s early return (complete, the same fit, its summary and
    model files), and the same runs as :func:`_open_build` would accept: their fingerprint,
    computed only once the marker is there (it composes the case's stack).
    """
    state = directory.read_state()
    if not (state.get("complete") and state.get("fit_fingerprint") == _fit_fingerprint(config)):
        return None
    saved = directory.read_json(SUMMARY)
    if saved is None or not all(f.is_file() for f in _model_files(directory)):
        return None
    case = _build_case(config)
    if not _same_models(config, case, state):
        return None
    if not _same_calibration(config, directory, _lenient_count(config, case)):
        return None
    parts = fingerprint_parts(config, case)
    if state.get(BUILD_FINGERPRINT) != _fingerprint(parts):
        return None
    return BuildResult(directory.path, SurrogateBuildSummary.model_validate(saved))


def _build(
    config: SurrogateConfig,
    progress: ProgressReporter | None,
    max_runs: int | None,
    stopped: Callable[[], bool] | None = None,
    *,
    own_logging: bool = True,
    runs_only: bool = False,
) -> BuildResult:
    section = config.surrogate
    assert section.output_dir is not None
    directory = SurrogateDirectory(section.output_dir)
    # The model is created only at the fit: an unknown plugin or a misspelt option is
    # refused here, before the design's runs (and on resume, before the rest of them).
    # A complete build needs no plugin: its saved summary is returned as before, though
    # the plugin has since been uninstalled.
    problems = _model_problems(config)
    if not problems and config.case.outputs == "responses":
        # Only an optimization's responses are a build for a workflow (_purpose_problem).
        purpose = _purpose_problem(config, _case_config(config.case.config_file))
        problems = [] if purpose is None else [purpose]
    if not problems and not runs_only:  # a bank of runs is fitted by others
        fields = _fields_problem(config)
        problems = [] if fields is None else [fields]
    if problems:
        done = _completed_build(directory, config)
        if done is not None:
            return done
        raise ConfigError("\n".join(problems))
    if runs_only and config.design.plan in STORED_PLANS:
        raise ConfigError(f"--runs-only: plan {config.design.plan!r} makes no runs")
    if runs_only and config.design.plan not in BUILTIN_PLANS:
        raise ConfigError(
            f"--runs-only: the plan {config.design.plan!r} chooses its runs by fitting the "
            "surrogate on those made so far"
        )
    if runs_only and all(f.is_file() for f in _model_files(directory)):
        # Before the folder changes: its summary, gate and snapshots are the model's.
        done = _completed_build(directory, config)
        if done is not None:
            return done
        raise ConfigError(
            f"{directory.path} holds a fitted model, whose summary and runs --runs-only would "
            "replace: give the runs another name, or build without it to fit again"
        )
    case = _build_case(config, cell_graph=runs_only)
    if not runs_only:  # a bank of runs is fitted by others
        _check_validation_models(config, case)
        try:
            _check_fit(config, case)
        except ConfigError:
            # As above: a complete build is returned, though the plugin would refuse it here
            # (a package it trains with is not installed on this host, say).
            done = _completed_build(directory, config)
            if done is not None:
                return done
            raise
        _check_saved_models(config, case, directory)  # its plugin may need models since
    picked: ChosenSnapshots | None = None
    if config.design.plan == SNAPSHOTS_PLAN and not directory.read_state():
        # Before the folder is claimed: refused runs leave it free for a corrected list.
        picked = choose(config.design, case)
    _open_build(directory, config, case)
    if own_logging:
        composition.configure_logging(directory.path)
    directory.write_json(
        "provenance.json",
        provenance.collect(
            {"case_config": config.case.config_file, **_simulator_files(case.config)},
            simulator={"name": case.provenance.simulator,
                       "version": case.provenance.simulator_version},
        ),
    )  # fmt: skip
    state = directory.read_state()
    fit_key = _fit_fingerprint(config)
    lenient = _lenient_count(config, case)
    if (
        state.get("complete")
        and state.get("fit_fingerprint") == fit_key
        and _same_calibration(config, directory, lenient)
    ):
        saved = directory.read_json(SUMMARY)
        same = _same_models(config, case, state)
        # A complete build whose model files are gone (deleted, say, to drop a model a
        # changed format cannot read) is fitted again on the runs it made.
        if saved is not None and same and _model_intact(directory):
            return BuildResult(directory.path, SurrogateBuildSummary.model_validate(saved))
        if saved is not None:
            logger.info(
                "surrogate model files missing or changed; refitting on the runs made"
                if same
                else "the folds leave out something else now; refitting on the runs made",
                extra={"event": "surrogate_refit_missing_model"},
            )
    plan = design_plan(config)
    adaptive = not isinstance(plan, BuiltinDesign)
    # Once for the build (it may read a run's or an ensemble's columns: plans run, file):
    # the completion check's, unless it could not ask the plugin (then strictly, to say why).
    counted = lenient if lenient.known else calibration_count(config, case)
    streams = build_streams(section.seed)
    design = directory.load_design()
    if design is not None and adaptive and "adaptive" not in directory.read_state():
        design = None  # saved, but its state was never written: draw it again (same draws)
    # Read again on a resume: the fingerprint holds the file's digest and the ids.
    if config.design.plan == SNAPSHOTS_PLAN:
        picked = picked or choose(config.design, case)
        design = picked.design()
        directory.save_design(design, case.input_layout)
        _copy_connectivity(config, directory)
        _copy_activity(config, directory)
        assert config.design.snapshots_file is not None
        _copy_pack_record(
            config.design.snapshots_file.parent / PACK_RECORD, directory.path / PACK_RECORD
        )
    # Known before any other run: a chosen bank has no record, or this folder's successful
    # runs more than it.
    needed = (
        1
        if config.design.plan == SNAPSHOTS_PLAN
        else sum(run.ok for run in directory.journal().values())
    )
    if config.case.reference_pack and recorded_runs(directory.path / PACK_RECORD) < needed:
        raise ConfigError(
            f"{_NO_PACK}: the runs of {config.design.snapshots_file or directory.path} were "
            "made without a record for it (by an earlier version, or with reference_pack = "
            "false), or two of them are identical: make them again in another folder"
        )
    if design is None:
        if isinstance(plan, BuiltinDesign):
            design = draw_design(config, case, streams["design"], counted)
        else:
            design = _initial_adaptive_design(config, case, plan, streams["design"])
            # The state first: it is the record (a design saved without it is drawn again,
            # identically, from the seed). The pool is drawn from here on, redrawn identically
            # on resume; the fits between batches draw from their own stream.
            directory.write_state(adaptive={
                "initial": len(design.training_ids),
                "pool_stream": streams["design"].bit_generator.state,
                "fit_stream": streams["design_fit"].bit_generator.state, "batches": [],
            })  # fmt: skip
        directory.save_design(design, case.layout)
        directory.write_state(design_stream=streams["design"].bit_generator.state)
        logger.info(
            "design drawn",
            extra={"event": "surrogate_design", "plan": design.plan,
                   "training": len(design.training_ids), "held_out": len(design.held_out_ids)},
        )  # fmt: skip
    elif directory.read_state().get("design_grown_from") is not None:
        # [design] training raised in this folder (_grown_training): the design is drawn
        # again from the seed, as it was first, keeping the runs made.
        design = _grown_design(config, case, directory, design, streams["design"], counted)
        directory.save_design(design, case.layout)
        directory.write_state(
            design_stream=streams["design"].bit_generator.state, design_grown_from=None
        )
        logger.info(
            "design drawn again with more training runs",
            extra={"event": "surrogate_design", "plan": design.plan,
                   "training": len(design.training_ids), "held_out": len(design.held_out_ids)},
        )  # fmt: skip
    if isinstance(plan, BuiltinDesign) and picked is None:
        design = _reconciled_design(config, case, directory, design, counted)
    if not runs_only:
        _check_design_models(config, case, design)
        if design.plan not in FREE_PLANS and picked is None:  # their runs are made
            _check_fit(config, case, design)
    notice = counted.notice()
    if notice is not None:
        logger.info(
            notice,
            extra={"event": "surrogate_calibration_runs", "runs": len(design.calibration_ids),
                   "rule": counted.rule, "automatic": counted.automatic},
        )  # fmt: skip
    source = config.design.run_dir or config.design.store_dir
    plan_provenance = case.provenance.model_copy(update={
        "plan": design.plan, "seed": section.seed,
        "source": None if source is None else str(source),
    })  # fmt: skip
    if picked is not None:
        # The runs' own versions, and the file by its content (a copied file is the same one).
        made = picked.snapshots.provenance
        plan_provenance = plan_provenance.model_copy(update={
            "source": f"snapshots {picked.digest}",
            "simulator_version": made.simulator_version,
            "coarse": None if config.coarse is None else made.coarse,
        })  # fmt: skip
    keep = config.output.keep_simulations
    calibration_values: dict[int, NDArray[np.float64]] = {}
    calibration_failed: dict[int, str] = {}
    fallback: str | None = None
    coarse_values: dict[int, NDArray[np.float64]] | None = None
    coarse_only: tuple[dict[str, NDArray[np.float64]], NDArray[np.float64]] | None = None
    coarse_only_failed: dict[int, str] = {}
    failed: dict[int, str] = {}
    seconds: Mapping[int, float] = {}
    simulator_runs = 0
    if picked is not None:
        values: dict[int, NDArray[np.float64]] = {}  # in picked.snapshots
    elif design.plan in FREE_PLANS:
        assert design.held_out_outputs is not None
        assert design.training_outputs is not None
        values = {int(m): design.held_out_outputs[:, j] for j, m in enumerate(design.held_out_ids)}
        values |= {int(m): design.training_outputs[:, j] for j, m in enumerate(design.training_ids)}
        if design.calibration_outputs is not None:
            calibration_values = {
                int(m): design.calibration_outputs[:, j]
                for j, m in enumerate(design.calibration_ids)
            }
        failed = dict.fromkeys(design.failed_ids, "its stored forecast is not finite at every key")
    else:
        journal_before = len(directory.journal())
        if isinstance(plan, BuiltinDesign):
            members = _members(design.held_out_ids, design.held_out) + _members(
                design.training_ids, design.training
            )
            if design.calibration is not None:
                # Full runs like the others, last (a resume reuses them as the others).
                members += _members(design.calibration_ids, design.calibration)
            outcome = run_members(
                directory, case.simulator, case.executor, members, case.run_keys, label="design",
                keep_simulations=keep, max_runs=max_runs, progress=progress, stopped=stopped,
            )  # fmt: skip
        else:
            design, outcome = _run_adaptive(
                config, case, directory, plan, design, plan_provenance,
                keep=keep, max_runs=max_runs, progress=progress, stopped=stopped,
            )  # fmt: skip
        if not outcome.complete:
            # An adaptive design's later batches are pending too (not drawn yet).
            later = max(config.design.training - len(design.training_ids), 0)
            lost = {m: v for m, v in outcome.failed.items() if m not in design.calibration_ids}
            summary = _summary(config, design, case, lost, len(outcome.pending) + later,
                               len(outcome.values) + len(outcome.failed))  # fmt: skip
            directory.write_json(SUMMARY, json.loads(summary.model_dump_json()))
            directory.write_state(complete=False)
            logger.info(
                "build stopped",
                extra={"event": "surrogate_stopped", "pending": len(outcome.pending)},
            )
            return BuildResult(directory.path, summary)
        values, seconds, failed = dict(outcome.values), outcome.seconds, dict(outcome.failed)
        simulator_runs = len(values) + len(failed)
        # The calibration runs apart: never trained or gated on, their failures recorded
        # apart from the runs' (as the coarse-only members').
        for member in design.calibration_ids:
            if member in values:
                calibration_values[member] = values.pop(member)
            elif member in failed:
                calibration_failed[member] = failed.pop(member)
                logger.warning(
                    "a calibration run failed",
                    extra={"event": "surrogate_calibration_failed", "member": member,
                           "reason": calibration_failed[member]},
                )  # fmt: skip
        if case.coarse_simulator is not None:
            # Every design run on the coarse stack too, in a folder of its own,
            # within what is left of max_runs; then the coarse-only members ([design]
            # coarse_only), in the same folder, so a resume reuses them as the others.
            budget = (
                None if max_runs is None
                else max(max_runs - (len(directory.journal()) - journal_before), 0)
            )  # fmt: skip
            only_members = (
                [] if design.coarse_only is None
                else _members(design.coarse_only_ids, design.coarse_only)
            )  # fmt: skip
            coarse_outcome = run_members(
                SurrogateDirectory(directory.path / COARSE),
                case.coarse_simulator, case.executor,
                # Only the members whose fine run succeeded: a pair needs both.
                [m for m in _members(design.held_out_ids, design.held_out)
                 + _members(design.training_ids, design.training) if m[0] in values]
                + only_members,
                case.keys, label="coarse", keep_simulations=keep, max_runs=budget,
                progress=progress, stopped=stopped,
            )  # fmt: skip
            if not coarse_outcome.complete:
                summary = _summary(
                    config, design, case, failed, len(coarse_outcome.pending),
                    simulator_runs + len(coarse_outcome.values) + len(coarse_outcome.failed),
                )  # fmt: skip
                directory.write_json(SUMMARY, json.loads(summary.model_dump_json()))
                directory.write_state(complete=False)
                logger.info(
                    "build stopped",
                    extra={"event": "surrogate_stopped", "pending": len(coarse_outcome.pending)},
                )  # fmt: skip
                return BuildResult(directory.path, summary)
            only_ids = set(design.coarse_only_ids)
            coarse_values = {m: v for m, v in coarse_outcome.values.items() if m not in only_ids}
            for member, message in coarse_outcome.failed.items():
                if member in only_ids:
                    # Recorded apart from the runs' failures (``failed`` are fine runs lost to
                    # the fit or the gate), never silently dropped.
                    coarse_only_failed[member] = message
                    logger.warning(
                        "a coarse-only run failed",
                        extra={"event": "surrogate_coarse_only_failed", "member": member,
                               "reason": message},
                    )  # fmt: skip
                    continue
                # A run is a training or held-out pair: without its coarse run it is lost.
                failed.setdefault(member, f"its coarse run failed: {message}")
                values.pop(member, None)
            simulator_runs += len(coarse_outcome.values) + len(coarse_outcome.failed)
            if design.coarse_only is not None:
                check_success("coarse-only", len(only_ids), len(coarse_only_failed),
                              config.design.min_success_fraction)  # fmt: skip
                coarse_only = _coarse_only_snapshots(case, design, coarse_outcome.values)
        for label, ids in (("held-out", design.held_out_ids), ("training", design.training_ids)):
            check_success(label, len(ids), sum(int(m) in failed for m in ids),
                          config.design.min_success_fraction)  # fmt: skip
        total = len(design.calibration_ids)
        if total and (total - len(calibration_failed)) / total < config.design.min_success_fraction:
            # Not the build's runs: a spread calibrated on the validation runs (the plugin
            # warns) rather than a build lost after all its good runs.
            logger.warning(
                "%d of the %d calibration runs failed: fewer than %.0f%% succeeded; the "
                "spread is calibrated on the validation runs instead",
                len(calibration_failed), total, 100 * config.design.min_success_fraction,
                extra={"event": "surrogate_calibration_runs_failed",
                       "failed": sorted(calibration_failed)},
            )  # fmt: skip
            calibration_values = {}
            fallback = (
                f"{len(calibration_failed)} of the {total} calibration runs failed: the spread "
                "is calibrated on the validation runs"
            )
    if stopped is not None and stopped():
        # Every run made, the fit not started (it may take hours): ended as stopped, nothing
        # pending; the resume fits.
        summary = _summary(config, design, case, failed, 0, simulator_runs).model_copy(
            update={"calibration_fallback": fallback}
        )
        directory.write_json(SUMMARY, json.loads(summary.model_dump_json()))
        directory.write_state(complete=False)
        logger.info("build stopped", extra={"event": "surrogate_stopped", "pending": 0})
        return BuildResult(directory.path, summary)
    failed_ids = sorted(failed)
    held_out: SnapshotSet | None = None
    training: SnapshotSet | None = None
    if picked is not None:
        if config.design.validation != "folds":
            held_out = picked.runs(design.held_out_ids, plan_provenance)
            training = picked.runs(design.training_ids, plan_provenance)
        everything = picked.runs((*design.held_out_ids, *design.training_ids), plan_provenance)
        if picked.calibration is not None:
            calibration_values = dict(
                zip(design.calibration_ids, picked.calibration[1].T, strict=True)
            )
        coarse_only = picked.coarse_only
    else:
        calibration = _calibration_snapshots(case, design, calibration_values)
    if picked is None and config.design.validation != "folds":
        # folds: every run trains, none is held out
        held_out = _snapshot_set(case, design.held_out_ids, design.held_out, values,
                                 plan_provenance, failed_ids, coarse_values, coarse_only,
                                 calibration)  # fmt: skip
        training = _snapshot_set(case, design.training_ids, design.training, values,
                                 plan_provenance, failed_ids, coarse_values, coarse_only,
                                 calibration)  # fmt: skip
    if picked is None:
        # Every successful run, in id order: the snapshot set a refit starts from (phase 3).
        everything = _snapshot_set(
            case,
            list(design.held_out_ids) + list(design.training_ids),
            {k: np.concatenate([design.held_out[k], design.training[k]], axis=1)
             for k in design.held_out},
            values, plan_provenance, failed_ids, coarse_values, coarse_only, calibration,
        )  # fmt: skip
    directory.save_snapshots(everything)
    pack = None
    if not runs_only or config.case.reference_pack:  # before the fit, which may take hours
        pack = _collected_pack(config, directory, case, everything)
    if runs_only:
        summary = _summary(config, design, case, failed, 0, simulator_runs).model_copy(update={
            "runs_only": True, "calibration_fallback": fallback,
            "calibration_runs": len(calibration_values),
            "calibration_failed": sorted(calibration_failed),
            "coarse_only_runs": 0 if coarse_only is None else coarse_only[1].shape[1],
            "coarse_only_failed": sorted(coarse_only_failed),
        })  # fmt: skip
        directory.write_json(SUMMARY, json.loads(summary.model_dump_json()))
        directory.write_state(complete=False)
        logger.info("runs made, no fit asked for",
                    extra={"event": "surrogate_runs_only", "runs": simulator_runs})  # fmt: skip
        return BuildResult(directory.path, summary)
    _refuse_inactive(directory.path, case.derived)
    # Those the shipped model is fitted with; a held-out build may leave some out.
    used_calibration = len(calibration_values)
    used_coarse_only = 0 if coarse_only is None else coarse_only[1].shape[1]
    try:
        model = surrogate_models.create(section.model, **section.options)
    except (TypeError, ValueError) as error:
        raise ConfigError(f"[surrogate] {section.model}: {error}") from error
    try:
        _hand_connectivity(model, directory)
        if config.design.validation == "folds":
            folded = _fit_by_folds(config, directory, everything, model, streams["surrogate"],
                                   case, failed_ids, stopped)  # fmt: skip
            if folded is None:
                # Stopped between folds: the folds done are saved, the resume fits the rest.
                summary = _summary(config, design, case, failed, 0, simulator_runs).model_copy(
                    update={"calibration_fallback": fallback}
                )
                directory.write_json(SUMMARY, json.loads(summary.model_dump_json()))
                directory.write_state(complete=False)
                logger.info("build stopped", extra={"event": "surrogate_stopped", "pending": 0})
                return BuildResult(directory.path, summary)
            fitted = folded
        else:
            assert held_out is not None
            assert training is not None
            training = _held_out_training(config, case, model, training, held_out)
            used_calibration = len(training.calibration_ids)
            used_coarse_only = training.n_coarse_only
            fitted = fit_and_gate(
                model, training, held_out, streams["surrogate"],
                tolerances=config.gate.tolerances(), variances=case.variances,
                kinds=config.gate.kinds, extent=section.extent, failed=failed_ids,
                objective=case.objective_of(), derived=case.derived,
            )  # fmt: skip
    except (TypeError, ValueError, ArithmeticError, LookupError, AttributeError,
            ImportError) as error:  # fmt: skip
        # A plugin's own failure (an option of the wrong type, a shape it cannot take, a package
        # it trains with that is not installed; the runs are kept), named
        # with its options, never a traceback from inside the plugin.
        given = ", ".join(f"{k} = {v!r}" for k, v in section.options.items()) or "no options"
        raise ConfigError(
            f"the surrogate {section.model!r} ({given}) cannot be fitted: "
            f"{type(error).__name__}: {error}"
        ) from error
    if directory.read_state().get("complete"):
        # Until its summary is written, a build killed here is neither the last one, whose
        # summary is still there, nor this one: the next start fits it again.
        directory.write_state(complete=False)
    stored = write_surrogate(
        directory.model,
        plugin=section.model,
        model=fitted.model,
        domain=fitted.domain,
        provenance=plan_provenance,
        options=options_relative_to(section.options, directory.model.parent),
        gate=fitted.gate,
        snapshots=SnapshotReference(path=f"../{SNAPSHOTS}", digest=everything.digest()),
        fit=FitRecord(seed=section.seed, stream_state=fitted.stream_state),
        apex_commit=plan_provenance.apex_commit,
        coarse=None
        if config.coarse is None
        else coarse_relative_to(config.coarse, directory.model.parent),
        # An optimization's: the box its checks draw within, kept with the
        # model so that a copied model can be checked without its build directory.
        control_box=_box_of(design if picked is None else picked.control_design(), case)
        if case.optimization
        else None,
        # And the inputs the model saw (decision 6): a prediction's scenario is checked
        # against them without the build's snapshots.
        input_sizes=None
        if not case.optimization
        else {v.name: v.size for v in everything.layout.variables},
        control_inputs=None
        if not case.optimization
        else {
            name: (np.min(values, axis=1), np.max(values, axis=1))
            for name, values in everything.inputs.items()
            if name in _control_inputs(case)
        },
        # Not recorded for an optimization's build (revision 13): earlier code refuses the
        # field, and one realization is a constant input of most of them. A prediction with
        # such a model reads them from its snapshots (revision 14).
        inputs=None if case.optimization else everything.inputs,
        validation=fitted.validation,
        reference_pack=pack,
    )
    directory.write_json(GATE, json.loads(fitted.gate.model_dump_json()))
    if fitted.validation is not None:
        directory.write_json(FOLDS_RECORD, json.loads(fitted.validation.model_dump_json()))
        directory.prune_folds(fitted.validation.folds)
    # A changed plugin or gate refits on the runs made: the configuration follows the model
    # once it is written (a refit that fails leaves the last model's configuration).
    directory.write_config(config.model_dump_json(indent=2))
    times = [s for s in seconds.values() if math.isfinite(s)]
    if times:
        # Beside the model, outside its identity: what a run with it saves (decision 14).
        write_cost(stored.path, BuildCost(
            identity=stored.identity, runs=len(times), mean_seconds=float(np.mean(times)),
            median_seconds=float(np.median(times)), total_seconds=float(np.sum(times)),
            fit_seconds=fitted.fit_seconds,
        ))  # fmt: skip
    else:
        cost_path(stored.path).unlink(missing_ok=True)  # never an earlier build's
        if seconds:
            # Members run whole on other hosts come back untimed.
            logger.warning(
                "the build's full runs are not timed: runs with the model report no speed-up",
                extra={"event": "surrogate_untimed", "runs": len(seconds)},
            )
    summary = _summary(config, design, case, failed, 0, simulator_runs).model_copy(update={
        "status": "complete",
        "gate": fitted.gate, "identity": stored.identity,
        "coarse_only_runs": used_coarse_only,
        "coarse_only_failed": sorted(coarse_only_failed),
        "calibration_runs": used_calibration,
        "calibration_failed": sorted(calibration_failed),
        "calibration_fallback": fallback,
        "model": str(MODEL),
        "domain": DomainSummary(
            coordinates=fitted.domain.n_coordinates, points=fitted.domain.n_points,
            extent=fitted.domain.extent, residual_bound=fitted.domain.residual_bound),
        "fit_seconds": fitted.fit_seconds, "prediction_seconds": fitted.prediction_seconds,
        "simulator_median_seconds": float(np.median(times)) if times else None,
        "validation": fitted.validation,
    })  # fmt: skip
    directory.write_json(SUMMARY, json.loads(summary.model_dump_json()))
    rule = _models_rule(config, case)
    kept_apart = {} if rule is None and MODELS_RULE not in directory.read_state() else {
        MODELS_RULE: rule
    }  # fmt: skip
    directory.write_state(
        complete=True, fit_fingerprint=fit_key, identity=stored.identity, **kept_apart
    )
    logger.info(
        "surrogate built",
        extra={"event": "surrogate_built", "identity": stored.identity,
               "passed": fitted.gate.passed},
    )  # fmt: skip
    return BuildResult(directory.path, summary)


def _fit_by_folds(
    config: SurrogateConfig,
    directory: SurrogateDirectory,
    snapshots: SnapshotSet,
    first: SurrogateModel,
    rng: np.random.Generator,
    case: SurrogateCase,
    failed: Sequence[int],
    stopped: Callable[[], bool] | None,
) -> FitOutcome | None:
    """Gate the plugin's fitting procedure by folds and fit the shipped model (rev. 6).

    ``first`` is the plugin already created (its options checked); each fold and the shipped
    model get a fresh one with the same options. Each fold's predictions are saved in the
    build (``folds/fold_<k>.npz``, under :func:`_fold_key`), so a resume fits only the folds
    not done. ``None`` if ``stopped`` ended it between folds.
    """
    section = config.surrogate
    made = [first]

    def factory() -> SurrogateModel:
        # The first call takes the model already created; the others create their own.
        if made:
            return made.pop()
        model = surrogate_models.create(section.model, **section.options)
        _hand_connectivity(model, directory)
        return model

    split, models = _split_of(config, case, first, snapshots)
    graph = _cell_graph_part(config)  # read once: it may be large
    if models is not None and (models.calibration or models.coarse_only):
        # Such a fold is fitted without some of the extra runs: not the fold of the same runs
        # that folds of single runs would save.
        graph = {**graph, "fold_by": "model"}
    keys = [_fold_key(config, snapshots, k, fold, graph) for k, fold in enumerate(split)]

    def saved(k: int) -> FoldPrediction | None:
        found = directory.load_fold(k, keys[k])
        return None if found is None else FoldPrediction(*found)

    def save(k: int, prediction: FoldPrediction) -> None:
        directory.save_fold(k, keys[k], prediction.predicted, prediction.fields,
                            prediction.fit_seconds, prediction.prediction_seconds,
                            prediction.residuals)  # fmt: skip

    return fit_folds_and_gate(
        factory, snapshots, split, rng, lambda k: fold_stream(section.seed, k),
        fold_seed=_fold_seed(config), tolerances=config.gate.tolerances(),
        variances=case.variances, kinds=config.gate.kinds, extent=section.extent,
        failed=failed, objective=case.objective_of(), saved=saved, save=save,
        stopped=stopped, derived=case.derived, models=models,
    )  # fmt: skip


def _simulator_files(case: HistoryMatchConfig | OptimizationConfig) -> dict[str, Path]:
    if case.simulator is None:
        return {}
    return {
        f"simulator.{key}": Path(value)
        for key, value in case.simulator.options.items()
        if key.endswith(composition.PATH_OPTION_SUFFIXES) and isinstance(value, str)
    }


def _summary(
    config: SurrogateConfig,
    design: StoredDesign,
    case: SurrogateCase,
    failed: Mapping[int, str],
    pending: int,
    simulator_runs: int,
) -> SurrogateBuildSummary:
    return SurrogateBuildSummary(
        name=config.surrogate.name,
        plugin=config.surrogate.model,
        plan=design.plan,
        status="stopped",
        training_runs=len(design.training_ids),
        held_out_runs=len(design.held_out_ids),
        failed=sorted(int(m) for m in failed),
        pending=pending,
        simulator_runs=simulator_runs,
        keys=len(_gated_keys(case)),
        datatypes=sorted({k.datatype for k in _gated_keys(case)}),
    )


def _gated_keys(case: SurrogateCase) -> tuple[DataKey, ...]:
    """Return a build's outputs, its field responses' included."""
    return case.keys if case.derived is None else (*case.keys, *case.derived.keys)


@dataclass(frozen=True)
class PredictionCost:
    """What predicting one member costs, against a full run (a build's facts and summary).

    Attributes
    ----------
    simulation
        What the model runs per member besides itself: ``none``, ``coarse`` (a
        coarse-corrected model's coarse forecast) or ``early`` (an early-start
        model's simulation up to its date).
    seconds
        One member's prediction, with the coarse run's median time when it needs one;
        ``None`` when unknown (an early-start model: its early run is not timed by the build).
    speedup
        The median full run over ``seconds``; ``None`` when either is unknown.
    """

    simulation: Literal["none", "coarse", "early"]
    seconds: float | None
    speedup: float | None


def prediction_cost(path: Path, summary: SurrogateBuildSummary) -> PredictionCost:
    """Return a build's cost per predicted member (:class:`PredictionCost`)."""
    try:
        plugin = surrogate_models.factory(summary.plugin)
    except PluginError:  # not installed here: judged by its folder only
        plugin = None
    full = summary.simulator_median_seconds
    own = summary.prediction_seconds
    if plugin is None:  # what it simulates per member is unknown here: no speedup
        return PredictionCost("none", own, None)
    if callable(getattr(plugin, "predict_from_early", None)):
        return PredictionCost("early", None, None)
    coarse = path / COARSE
    # Coarse runs count only for a model that corrects a coarse forecast (a coarse/ folder of
    # another model's build holds runs its predictions never make).
    if coarse.is_dir() and callable(getattr(plugin, "predict_corrected", None)):
        times = [r.seconds for r in SurrogateDirectory(coarse).journal().values()
                 if r.ok and r.seconds is not None]  # fmt: skip
        seconds = None if own is None or not times else own + float(np.median(times))
        return PredictionCost("coarse", seconds, full / seconds if full and seconds else None)
    return PredictionCost("none", own, full / own if full and own else None)


def build_summary(path: Path) -> SurrogateBuildSummary:
    """Return a build's summary (``summary.json``).

    Raises
    ------
    ConfigError
        If ``path`` holds no build, or no summary yet (still drawing its design).
    """
    directory = SurrogateDirectory(path)
    if not SurrogateDirectory.holds_build(path):
        raise ConfigError(f"{path} holds no surrogate build")
    content = directory.read_json(SUMMARY)
    if content is None:
        raise ConfigError(f"{path}: the build has not finished a batch of runs yet")
    return SurrogateBuildSummary.model_validate(content)


def finished_runs(config: SurrogateConfig) -> SnapshotSet:
    """Return the runs a build has made so far, before its design is complete.

    The inputs, outputs and fields ``snapshots.npz`` will hold of them; the provenance is
    this program's, as the build's own is only written at its end. Coarse and calibration
    runs are left out. The build's folder is read, never written, and may still be running:
    a run counts from the moment its file is saved, journalled or not (as a resume counts it).

    Raises
    ------
    ConfigError
        If the build has no design yet or no finished run, or its runs hold another number
        of values than the configuration's keys and fields.
    """
    assert config.surrogate.output_dir is not None
    path = config.surrogate.output_dir
    directory = SurrogateDirectory(path)
    design = directory.load_design() if SurrogateDirectory.holds_build(path) else None
    if design is None:
        raise ConfigError(f"{path} holds no surrogate build with a design")
    case = _build_case(config)
    ids = [*design.held_out_ids, *design.training_ids]
    journal = directory.journal()
    values, failed = {}, []
    for member in (int(m) for m in ids):
        saved = directory.load_member(member)
        if saved is not None:
            values[member] = saved[0]
        elif member in journal and not journal[member].ok:
            failed.append(member)
    if not values:
        raise ConfigError(f"{path} has no finished run yet")
    if any(v.shape != (len(case.run_keys),) for v in values.values()):
        raise ConfigError(f"the runs in {path} are not of its configuration's keys and fields")
    return _snapshot_set(
        case, ids,
        {k: np.concatenate([design.held_out[k], design.training[k]], axis=1)
         for k in design.held_out},
        values,
        case.provenance.model_copy(update={"plan": design.plan, "seed": config.surrogate.seed}),
        sorted(failed),
    )  # fmt: skip


def copy_geometry(source: Path, target: Path) -> None:
    """Copy the mesh, cell graph, active cells and reference-pack record beside a build's runs.

    For snapshots kept elsewhere than their build: a later build of them (plan
    ``snapshots``) looks for these files beside the snapshot file.
    """
    target.mkdir(parents=True, exist_ok=True)
    if (source / FIELDS_CONNECTIVITY).is_file():
        shutil.copyfile(source / FIELDS_CONNECTIVITY, target / FIELDS_CONNECTIVITY)
    if (source / ACTIVE_CELLS).is_dir():
        # Without the files a running build is still writing (their names start with a dot).
        shutil.copytree(
            source / ACTIVE_CELLS, target / ACTIVE_CELLS, dirs_exist_ok=True,
            ignore=shutil.ignore_patterns(".*"),
        )  # fmt: skip
    _copy_pack_record(source / PACK_RECORD, target / PACK_RECORD)


# ------------------------------------------------------------------------------- checks


@dataclass(frozen=True)
class CheckResult:
    """A check's outcome: its directory and summary."""

    path: Path
    summary: SurrogateCheckSummary


def checks_folder(model_path: Path) -> Path:
    """Return where a model's checks go: its build's ``checks/``, or ``checks/`` beside it."""
    model_path = Path(model_path).resolve()
    build_dir = model_path.parent.parent
    if model_path.parent.name == "model" and SurrogateDirectory.holds_build(build_dir):
        return build_dir / "checks"
    return model_path.parent / "checks"


def _complete_checks(
    model_path: Path, *, other_than: str | None = None
) -> list[SurrogateCheckSummary]:
    """Return a model's complete checks, the one in the folder ``other_than`` left out unread.

    Raises
    ------
    ConfigError
        If a recorded check cannot be read: it may be one that failed, so it is not skipped.
    """
    folder = checks_folder(model_path)
    found = []
    for path in sorted(folder.glob(f"*/{CHECK}")) if folder.is_dir() else []:
        if path.parent.name == other_than:
            continue
        again = (
            "Run the same 'apex surrogate check' again, which judges its stored runs and writes "
            f"the file anew. {path.parent / 'config.json'} says which check it was, but not its "
            "--min-inside and --min-success-fraction: give them again if they were not the "
            "defaults. If several checks cannot be read, move their check.json files away first, "
            "then run each again: one of them may have failed"
        )
        try:
            summary = SurrogateCheckSummary.model_validate_json(path.read_text(encoding="utf-8"))
        except OSError as error:
            raise ConfigError(
                f"cannot read the surrogate's check {path}: {error}\nMake the file readable. If "
                f"it is lost: {again}"
            ) from error
        except UnicodeDecodeError as error:
            raise ConfigError(
                f"the surrogate's check {path} cannot be read (damaged): {error}\n{again}"
            ) from error
        except ValidationError as error:
            raise ConfigError(
                f"the surrogate's check {path} cannot be read (damaged, or written by another "
                f"version of APEX):\n{validation_problems(error)}\n{again}"
            ) from error
        if summary.status == "complete":
            found.append(summary)
    return found


def record_check(
    model_path: Path, folder: Path, summary: SurrogateCheckSummary
) -> SurrogateCheckSummary:
    """Write a completed check's ``check.json`` with its order number; return it numbered.

    The number is one past every complete check of the model, assigned and written under a
    lock on the model's ``checks/`` folder, so checks completing at once (each holding only
    its own folder's lock) never share one. A check completed again takes a new number,
    unless it is the latest already (it keeps its number).
    """
    with serialized(checks_folder(model_path), ".sequence.lock"):
        others = _complete_checks(model_path, other_than=folder.name)
        numbered = summary.model_copy(
            update={"sequence": max((c.sequence for c in others), default=0) + 1}
        )
        SurrogateDirectory(folder).write_json(CHECK, json.loads(numbered.model_dump_json()))
    return numbered


def last_check(model_path: Path, identity: str | None = None) -> SurrogateCheckSummary | None:
    """Return the latest complete check of a model (of ``identity``, if given), or ``None``.

    The latest by its order number (``sequence``, not a timestamp of whole seconds), passed
    or failed: a check that failed on too few successful runs is recorded too. History
    matching refuses a model whose last check failed.
    """
    found = [c for c in _complete_checks(model_path) if identity is None or c.identity == identity]
    return max(found, key=lambda c: c.sequence) if found else None


def _model_snapshots(model_path: Path, manifest: SurrogateManifest) -> SnapshotSet:
    """Return the snapshots a model was fitted and gated on (digest-checked).

    Raises
    ------
    ConfigError
        If the manifest names none, or the file is missing or not the one it records.
    """
    reference = manifest.snapshots
    if reference is None or reference.path is None:
        raise ConfigError(
            "the model records no snapshot set, so a check cannot keep its runs apart from "
            "the runs it was fitted and gated on"
        )
    path = Path(model_path).resolve().parent / reference.path
    snapshots = load_snapshots(path)
    if snapshots.digest() != reference.digest:
        raise ConfigError(f"the snapshots {path} are not the ones the model records")
    return snapshots


def check_surrogate(
    model_path: Path,
    against: Path,
    *,
    runs: int,
    seed: int = 0,
    iteration: int | None = None,
    min_success_fraction: float = 0.9,
    min_inside: float = 0.8,
    progress: ProgressReporter | None = None,
    max_runs: int | None = None,
    stopped: Callable[[], bool] | None = None,
) -> CheckResult:
    """Gate an existing model on new full runs (``apex surrogate check``); never changes it.

    ``against`` is the case's history-matching configuration (``runs`` members drawn from
    its prior with ``seed``) or a history-matching run directory (``runs`` members of its
    posterior, or of ``iteration``, chosen with ``seed``), run by the simulator.

    The runs are kept apart from the model's own: a member equal to one of the model's
    snapshots (its training or held-out runs) is left out and reported (``trained_on``),
    and the check is refused when fewer than ``runs`` other members remain. Members outside
    the model's domain are reported, not gated (the model refuses them). The check passes
    only if the gate passes, at least ``min_success_fraction`` of the runs succeeded (else
    it fails as a build does) and at least ``min_inside`` of the successful ones lie inside
    the domain.

    Raises
    ------
    ConfigError
        If the model, its snapshots or the case cannot be read, the model refuses members it
        was not built on (``core.surrogates.WorkflowRefuser``), the case's stack is not the
        model's, or too few members are new to the model.
    WorkflowError
        If fewer than ``min_success_fraction`` of the runs succeed.
    """
    if runs < 1:
        raise ConfigError("a check needs at least one run")
    if not (0 < min_success_fraction <= 1 and 0 <= min_inside <= 1):
        raise ConfigError("min_success_fraction must be in (0, 1] and min_inside in [0, 1]")
    loaded = load_surrogate(Path(model_path))
    manifest = loaded.manifest
    if isinstance(loaded.model, WorkflowRefuser):
        # Before any run: a model with fields for its own members only fails on every new one.
        reason = loaded.model.refuses_workflow("check", tuple(manifest.fields))
        if reason is not None:
            raise ConfigError(f"the surrogate {model_path} cannot be checked on new runs: {reason}")
    coarse_section = None
    if isinstance(loaded.model, CoarseCorrectedSurrogate):
        if manifest.coarse is None or manifest.provenance.coarse is None:
            raise ConfigError(
                f"the surrogate {model_path} corrects a coarse simulation but records no "
                "coarse stack: rebuild it (models record theirs since the step 2)"
            )
        coarse_section = coarse_resolved_in(manifest.coarse, Path(model_path).parent)
    trained = _model_snapshots(Path(model_path), manifest)
    against = Path(against).resolve()
    case_config: HistoryMatchConfig | OptimizationConfig
    if against.is_dir():
        if optimization_services.holds_optimization(against):
            raise ConfigError(
                f"{against} is an optimization run: check an optimization's surrogate against "
                "its configuration (controls drawn within their bounds)"
            )
        case_config = composition.snapshot_config(RunDirectory(against))
        source = "posterior" if iteration is None else f"iteration:{iteration}"
    else:
        case_config = _case_config(against)
        source = "controls" if isinstance(case_config, OptimizationConfig) else "prior"
    derived, unserved = _checked_responses(Path(model_path), loaded, case_config)
    # Before any run: groups on cells inactive in the build's runs would fail them all, and the
    # failed check would stand against the model.
    _refuse_inactive(Path(model_path).resolve().parent.parent, derived, quiet=True)
    check_id = _digest({
        "identity": loaded.identity, "against": str(against), "runs": runs, "seed": seed,
        "source": source,
        # Another map in the same file is another check: the earlier one still stands.
        **({} if derived is None else {"responses": derived.signatures}),
    })[:16]  # fmt: skip
    folder = checks_folder(Path(model_path)) / check_id
    # Before any run: this one is numbered after the others, so each must be readable. Its own
    # record it writes anew.
    _complete_checks(Path(model_path), other_than=check_id)
    keys: tuple[DataKey, ...] = tuple(loaded.model.keys)
    variances = None
    required = manifest.gate is None or any(
        d.required for d in manifest.gate.datatypes if d.measure == "field_rms"
    )
    if not (keys or derived is not None or required or isinstance(case_config, OptimizationConfig)):
        raise ConfigError(
            f"{against} gives nothing to check: the model predicts only "
            f"{', '.join(manifest.fields)}, saved for field responses, and "
            + (unserved or "the case has no [[field_responses]]")
        )
    if (
        manifest.gate is not None
        and any(d.measure == "sigma_ratio" for d in manifest.gate.datatypes)
        and keys
    ):
        # Gated against observation errors: checked against the case's, at the same keys.
        observed, observed_variances = case_keys(case_config, "observations")
        assert observed_variances is not None
        index = {key: row for row, key in enumerate(observed)}
        missing = [k for k in keys if k not in index]
        if missing:
            raise ConfigError(
                f"the case does not observe {len(missing)} of the model's keys (e.g. "
                f"{missing[0]}), which were gated against observation errors"
            )
        variances = np.ascontiguousarray(observed_variances[[index[k] for k in keys]])
    with exclusive(folder, "surrogate check"):
        case = surrogate_case(
            case_config, keys, variances, execution=None, output_dir=folder,
            coarse=coarse_section,
            # The fields it was trained and gated on, on the same cells.
            fields=manifest.fields, field_times=manifest.field_times,
            field_cells=_field_cells(trained) if manifest.fields else None,
            field_plugin=manifest.plugin, field_region=manifest.provenance.field_region,
            derived=derived,
        )  # fmt: skip
        mismatches = manifest.provenance.stack_mismatches(case.provenance)
        if mismatches:
            raise ConfigError(
                "the model was built for another simulator stack or case "
                f"({', '.join(mismatches)} differ)"
            )
        directory = SurrogateDirectory(folder)
        directory.open(
            kind=CHECK_FINGERPRINT,
            config_text=json.dumps({"model": str(Path(model_path).resolve()),
                                    "against": str(against), "runs": runs, "seed": seed,
                                    "source": source}, indent=2),
            fingerprint=check_id,
        )  # fmt: skip
        if case.fields and not directory.journal():
            begin_activity(directory.path / ACTIVE_CELLS)
        composition.configure_logging(directory.path)
        design = directory.load_design()
        if design is None:
            box = _design_box(Path(model_path), case, manifest) if source == "controls" else None
            if source == "controls" and loaded.domain.extent != "box":
                # The hypercube fills the box; a hull's or an ellipsoid's domain is narrower,
                # the more so the more controls, and runs outside it are simulated but not
                # gated (too few inside fail the check, min_inside).
                logger.warning(
                    "surrogate_check_box_wider_than_domain",
                    extra={
                        "extent": loaded.domain.extent,
                        "runs": runs,
                        "controls": sum(
                            v.size for v in case.layout.variables if v.name not in case.realizations
                        ),
                    },
                )
            design, trained_on = _check_design(case, trained, against, source, iteration,
                                               runs, seed, design_box=box)  # fmt: skip
            directory.save_design(design, case.layout)
            directory.write_state(trained_on=trained_on)
        trained_on = [int(m) for m in directory.read_state().get("trained_on", [])]
        made_before = len(directory.journal())
        outcome = run_members(
            directory, case.simulator, case.executor,
            _members(design.held_out_ids, design.held_out),
            case.run_keys, label="check", max_runs=max_runs, progress=progress, stopped=stopped,
        )  # fmt: skip
        # What is left of max_runs for the coarse stack: less the fine runs made now.
        left = (
            None if max_runs is None
            else max(max_runs - (len(directory.journal()) - made_before), 0)
        )  # fmt: skip
        created = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
        base = SurrogateCheckSummary(
            id=check_id, identity=loaded.identity, model=str(Path(model_path).resolve()),
            against=str(against), source=source, status="stopped", runs=runs,
            failed=sorted(outcome.failed), trained_on=trained_on, created=created,
            min_success_fraction=min_success_fraction, min_inside=min_inside,
        )  # fmt: skip
        if not outcome.complete:
            directory.write_json(CHECK, json.loads(base.model_dump_json()))
            return CheckResult(directory.path, base)
        try:
            check_success("check", runs, len(outcome.failed), min_success_fraction)
        except WorkflowError as error:
            # Recorded as the model's latest check, failed, before the error is raised: a
            # model whose last check failed is refused (phase 3).
            failed_check = base.model_copy(update={
                "status": "complete", "succeeded": runs - len(outcome.failed),
                "passed": False, "notes": [str(error)],
            })  # fmt: skip
            record_check(Path(model_path), directory.path, failed_check)
            raise
        coarse_values = None
        failed_ids = dict(outcome.failed)
        if case.coarse_simulator is not None:
            # Each successful run on the model's coarse stack too, and the
            # corrected prediction gated (a member without its coarse run is lost).
            coarse_outcome = run_members(
                SurrogateDirectory(directory.path / COARSE), case.coarse_simulator,
                case.executor,
                [m for m in _members(design.held_out_ids, design.held_out)
                 if m[0] in outcome.values],
                case.keys, label="coarse",
                max_runs=left,
                progress=progress, stopped=stopped,
            )  # fmt: skip
            if not coarse_outcome.complete:
                directory.write_json(CHECK, json.loads(base.model_dump_json()))
                return CheckResult(directory.path, base)
            coarse_values = dict(coarse_outcome.values)
            failed_ids.update(coarse_outcome.failed)
            base = base.model_copy(update={"failed": sorted(failed_ids)})
            try:
                check_success("check", runs, len(failed_ids), min_success_fraction)
            except WorkflowError as error:
                record_check(Path(model_path), directory.path, base.model_copy(update={
                    "status": "complete", "succeeded": runs - len(failed_ids),
                    "passed": False, "notes": [f"with the coarse runs: {error}"],
                }))  # fmt: skip
                raise
        snapshots = _snapshot_set(case, design.held_out_ids, design.held_out, outcome.values,
                                  case.provenance, sorted(failed_ids),
                                  coarse_values)  # fmt: skip
        # An early-start model's early data: the check runs' own values up to its date.
        companion = (
            early_data(loaded.model, snapshots)
            if isinstance(loaded.model, EarlyStartSurrogate)
            else snapshots.coarse_outputs
        )
        found = check_members(loaded.domain, loaded.model, snapshots.inputs, snapshots.run_ids,
                              case.keys, coarse=companion)  # fmt: skip
        outside = set(found.members)
        inside = [j for j, m in enumerate(snapshots.run_ids) if m not in outside]
        tolerances = manifest.gate.tolerances if manifest.gate is not None else GateTolerances()
        _refuse_inactive(directory.path, derived)
        if inside:
            gated = snapshots.columns(inside)
            if isinstance(loaded.model, CoarseCorrectedSurrogate):
                assert gated.coarse_outputs is not None
                predicted = np.ascontiguousarray(loaded.model.predict_corrected(
                    gated.inputs, gated.coarse_outputs, case.keys
                ))  # fmt: skip
            elif isinstance(loaded.model, EarlyStartSurrogate):
                predicted = np.ascontiguousarray(loaded.model.predict_from_early(
                    gated.inputs, early_data(loaded.model, gated), case.keys
                ))  # fmt: skip
            else:
                predicted = np.ascontiguousarray(loaded.model.predict(gated.inputs, case.keys))
            kinds = {d.datatype: d.kind for d in (manifest.gate.datatypes if manifest.gate else [])
                     if d.kind is not None}  # fmt: skip
            fields = None
            if case.fields and predicts_fields(loaded.model):
                names = tuple(sorted(gated.fields))
                rebuilt = loaded.model.predict_fields(gated.inputs, names, gated.field_times)
                fields = {n: (np.asarray(rebuilt[n]), gated.fields[n]) for n in names}
            objective = case.objective_of()
            objectives = (
                None if objective is None
                else (column_objectives(objective, predicted),
                      column_objectives(objective, gated.outputs))
            )  # fmt: skip
            rows = gated_rows(loaded.model, case.keys)
            scored = (
                (predicted, gated.outputs, tuple(case.keys), case.variances) if rows is None
                else (np.ascontiguousarray(predicted[rows]),
                      np.ascontiguousarray(gated.outputs[rows]),
                      tuple(case.keys[r] for r in rows),
                      None if case.variances is None else case.variances[rows])
            )  # fmt: skip
            relative = relative_datatypes(derived, scored[2], scored[3])
            scored = with_derived(derived, fields, gated.field_times, *scored)
            # a vector the checked runs hold only zeros of is judged
            # against the model's own runs' scale of it (the build's gate does the same).
            verdict = gate(scored[0], scored[1], scored[2], gated.run_ids, fields=fields,
                           tolerances=tolerances, variances=scored[3], kinds=kinds,
                           failed=sorted(failed_ids), objectives=objectives,
                           reference_scales=reference_scales(trained.keys, trained.outputs),
                           reported=() if manifest.gate is None else [
                               d.datatype for d in manifest.gate.datatypes if not d.required
                           ],
                           relative=relative,
                           per_time=() if derived is None else derived.operators,
                           )  # fmt: skip
            if derived is not None:
                n = len(derived.keys)
                verdict = verdict.model_copy(update={
                    "responses": derived.gated(scored[0][-n:], scored[1][-n:])
                })  # fmt: skip
        else:
            verdict = GateResult(held_out=[], failed=sorted(failed_ids), datatypes=[],
                                 tolerances=tolerances, passed=False)  # fmt: skip
        notes = [] if unserved is None else [unserved]
        if source == "controls" and loaded.domain.extent != "box":
            notes.append(
                f"the controls were drawn over the design's box, and the model's domain is its "
                f"{loaded.domain.extent} (narrower): {len(outside)} of {snapshots.n_runs} runs "
                "fell outside it and were not gated"
            )
        share = len(inside) / snapshots.n_runs
        if share < min_inside:
            notes.append(
                f"only {len(inside)} of the {snapshots.n_runs} successful runs lie inside the "
                f"model's domain ({share:.0%} < {min_inside:.0%}): too few to judge it"
            )
        if not verdict.passed:
            notes += verdict.failures()
        directory.write_json(GATE, json.loads(verdict.model_dump_json()))
        summary = base.model_copy(update={
            "status": "complete", "outside": sorted(outside), "gate": verdict,
            "succeeded": snapshots.n_runs, "inside": len(inside),
            "passed": verdict.passed and share >= min_inside, "notes": notes,
        })  # fmt: skip
        summary = record_check(Path(model_path), directory.path, summary)
        logger.info(
            "surrogate checked",
            extra={"event": "surrogate_check", "identity": loaded.identity,
                   "passed": summary.passed, "outside": len(outside)},
        )  # fmt: skip
        return CheckResult(directory.path, summary)


def _checked_responses(
    path: Path, loaded: LoadedSurrogate, case: HistoryMatchConfig | OptimizationConfig
) -> tuple[DerivedData | None, str | None]:
    """Return the case's field responses a check gates, or why it cannot gate them.

    Whatever maps the model was gated on, and whether its own data were gated by relative
    errors or by the observations'. The model's own fields stay as required as its build
    had them.
    """
    if not isinstance(case, HistoryMatchConfig) or not case.field_responses:
        return None, None
    try:
        observed, variances = case_keys(case, "observations")
        outputs = derived_data(case, observed, variances)
        if outputs.derived is None:
            return None, None
        _refuse_unserved(path, loaded.model, loaded.domain, outputs)
    except ConfigError as error:
        return None, f"the [[field_responses]] are not checked: {error}"
    gate = loaded.manifest.gate
    reported = () if gate is None else (d.datatype for d in gate.datatypes if not d.required)
    return dataclasses.replace(outputs.derived, reported=frozenset(reported)), None


def _field_cells(trained: SnapshotSet) -> int | None:
    """Return the cells of the fields a model's snapshots hold (``None``: none recorded)."""
    if not trained.fields:
        return None
    return int(next(iter(trained.fields.values())).shape[0])


def _design_box(
    model_path: Path, case: SurrogateCase, manifest: SurrogateManifest
) -> dict[str, tuple[NDArray[np.float64], NDArray[np.float64]]] | None:
    """Return each control's entrywise range over a model's design runs.

    ``(lower (size,), upper (size,))`` per control: what the build's Latin hypercube (or
    stored ensemble) spanned, held-out and training runs together. From the manifest's
    ``control_box`` (models built since it was recorded), else from the build's
    ``design.npz`` two folders above the manifest; ``None`` without either.
    """
    if manifest.control_box is not None:
        return {
            name: (np.asarray(low, dtype=np.float64), np.asarray(high, dtype=np.float64))
            for name, (low, high) in manifest.control_box.items()
        }
    build = Path(model_path).resolve().parent.parent
    if not (build / "design.npz").is_file():
        return None
    design = SurrogateDirectory(build).load_design()
    if design is None:
        return None
    return _box_of(design, case)


def _box_of(
    design: StoredDesign, case: SurrogateCase
) -> dict[str, tuple[NDArray[np.float64], NDArray[np.float64]]]:
    """Return each control's entrywise range over a design's held-out and training runs."""
    box = {}
    for name in design.held_out:
        if name in case.realizations:
            continue
        both = np.concatenate([design.held_out[name], design.training[name]], axis=1)
        box[name] = (np.min(both, axis=1), np.max(both, axis=1))
    return box


def _check_design(
    case: SurrogateCase,
    trained: SnapshotSet,
    against: Path,
    source: str,
    iteration: int | None,
    runs: int,
    seed: int,
    design_box: Mapping[str, tuple[NDArray[np.float64], NDArray[np.float64]]] | None = None,
) -> tuple[StoredDesign, list[int]]:
    """Choose a check's members, none equal to one of the model's snapshots.

    Returns the design (its runs as ``held_out``) and the members left out as trained on.

    Raises
    ------
    ConfigError
        If fewer than ``runs`` members are new to the model.
    """
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    if source == "controls":
        # An optimization's: a Latin hypercube over the box its design spanned
        # (the build's [design.box], not the controls' wider bounds: runs outside the model's
        # domain are not gated, and too few inside would fail the check), each member given
        # its realization as in a build.
        controls = [v for v in case.layout.variables if v.name not in case.realizations]
        if design_box is None:
            raise ConfigError(
                "a check of an optimization's surrogate draws its controls within the box its "
                "build's design spanned, which the model records neither in its manifest (built "
                "before it did) nor beside it (its build's design.npz, two folders above the "
                "manifest): rebuild it, or check it in its build directory"
            )
        missing = [v.name for v in controls if v.name not in design_box]
        if missing:
            raise ConfigError(f"the model's design holds no controls {missing}")
        for variable in controls:
            # The model's box against this optimization's controls (a manifest's, or its
            # build's design.npz): a block of another size, or bounds out of order, would
            # draw a misaligned box (the review of 2026-11-03).
            low, high = (np.asarray(b, dtype=np.float64) for b in design_box[variable.name])
            if low.shape != (variable.size,) or high.shape != (variable.size,):
                raise ConfigError(
                    f"the model's design box of {variable.name!r} has {low.size} lower and "
                    f"{high.size} upper bounds, and the optimization's control has "
                    f"{variable.size} entries: the model was built on other controls; rebuild "
                    "it on this optimization"
                )
            if not (np.all(np.isfinite(low)) and np.all(np.isfinite(high))
                    and np.all(low <= high)):  # fmt: skip
                raise ConfigError(
                    f"the model's design box of {variable.name!r} is not finite and ordered "
                    "(lower <= upper): its manifest or design.npz is damaged; rebuild it"
                )
        lower = np.concatenate([design_box[v.name][0] for v in controls])
        upper = np.concatenate([design_box[v.name][1] for v in controls])
        sample = latin_hypercube(lower, upper, runs, rng)
        offsets = np.cumsum([0] + [v.size for v in controls])
        drawn_controls = {
            v.name: np.ascontiguousarray(sample[offsets[i] : offsets[i + 1]])
            for i, v in enumerate(controls)
        }
        ids = np.arange(runs)
        blocks = case.with_realizations(ids.tolist(), drawn_controls)
        what = f"the {runs} controls drawn within the model's design box"
    elif source == "prior":
        drawn = composition.draw_prior_ensemble(case.history_matching, case.layout, runs, rng)
        blocks = dict(case.layout.split(drawn))
        ids = np.arange(blocks[case.layout.names[0]].shape[1])
        what = f"the {ids.size} members drawn from the prior"
    else:
        results = RunResults(against, case.layout)
        k = results.posterior_iteration if iteration is None else iteration
        try:
            iterate = results.iterate(k)
        except FileNotFoundError as error:
            raise ConfigError(f"{against}: iteration {k}: {error}") from error
        blocks = {n: np.ascontiguousarray(np.asarray(v)) for n, v in iterate.state.items()}
        ids = np.asarray(iterate.member_ids, dtype=np.int64)
        what = f"the {ids.size} members of {against}'s iteration {k}"
    names = list(trained.layout.names)
    inputs = case.properties.ensemble(blocks)
    repeats = repeated_columns({n: inputs[n] for n in names}, dict(trained.inputs))
    trained_on = sorted({int(ids[i]) for i, _ in repeats})
    fresh = [j for j in range(ids.size) if int(ids[j]) not in trained_on]
    if len(fresh) < runs:
        hint = (
            " (a stored prior gives its first columns whatever the seed)"
            if source == "prior"
            else ""
        )
        raise ConfigError(
            f"only {len(fresh)} of {what} are new to the model ({len(trained_on)} are among "
            f"the runs it was fitted and gated on), fewer than the {runs} asked for{hint}; "
            "check against other members"
        )
    columns = (
        np.asarray(fresh[:runs])
        if source == "prior"
        else np.sort(rng.choice(np.asarray(fresh), size=runs, replace=False))
    )
    chosen = {n: np.ascontiguousarray(v[:, columns]) for n, v in blocks.items()}
    design = StoredDesign(
        plan=source,
        held_out_ids=tuple(int(ids[c]) for c in columns),
        training_ids=(),
        held_out=chosen,
        training={n: v[:, :0] for n, v in chosen.items()},
    )
    return design, trained_on


# ================================================================ history matching (§5)


@functools.lru_cache(maxsize=8)
def fitted_model(path: str, identity: str) -> tuple[SurrogateModel, TrainingDomain]:
    """Load a model of ``identity`` once per process (a surrogate simulator's worker loader).

    Raises
    ------
    ConfigError
        If the files are not those of ``identity``, or are refused.
    """
    loaded = load_surrogate(Path(path), identity=identity)
    return loaded.model, loaded.domain


def active_model(
    path: Path,
    identity: str | None = None,
    *,
    extrapolate: bool = False,
    responses: Mapping[str, FieldOperator] | None = None,
    geophysics: GeophysicalForwardModel | None = None,
) -> ActiveModel:
    """Load a model as a run forecasts with it: a :class:`SurrogateSimulator` and its files.

    ``extrapolate``: answer members outside the domain (a history match's ``outside =
    "surrogate"``); keys, fields and times outside it are refused either way. ``responses``:
    the run's ``[[field_responses]]`` operators, applied to the model's fields;
    ``geophysics``: the forward model of ``[geophysics]`` data computed from them
    (:func:`predicted_geophysics`).

    Raises
    ------
    ConfigError
        If the files are refused, or are not those of ``identity`` (when given).
    """
    loaded = load_surrogate(Path(path), identity=identity)
    simulator = SurrogateSimulator(
        loaded.model,
        loaded.domain,
        identity=loaded.identity,
        loader=functools.partial(fitted_model, str(Path(path).resolve()), loaded.identity),
        guard=refuse_keys_outside if extrapolate else refuse_outside,
        responses=responses,
        geophysics=geophysics,
    )
    return ActiveModel(Path(path), loaded.identity, loaded.manifest, simulator)


def reference_pack(model_file: Path) -> ReferencePack | None:
    """Return the reference pack a field surrogate was built with, or ``None``.

    The deck runs' grid, units, shared static arrays and initial state that a predicted
    case reads (``[case] reference_pack`` of its build).

    Raises
    ------
    ConfigError
        If the model names one that is missing or is not the one it records.
    """
    return read_reference_pack(Path(model_file))


@dataclass(frozen=True)
class GeophysicsDecision:
    """Whether a run's ``[geophysics]`` data come from its surrogate's fields.

    Attributes
    ----------
    model
        ``[geophysics]``' forward model when they do (the model does not answer them
        itself); ``None`` when there are none, or the model answers all of them.
    refusal
        Why the model cannot give them, raised only after the model's own refusals
        (:func:`refuse_model`), so that a model refused anyway is refused for that.
    """

    model: GeophysicsModel | None = None
    refusal: str | None = None


def fields_geophysics(
    config: HistoryMatchConfig,
    original: ActiveModel,
    observations: ObservationSet,
    model: GeophysicsModel | None = None,
) -> GeophysicsDecision:
    """Decide whether ``[geophysics]``' data are to come from the surrogate's fields.

    No model without ``[geophysics]``, and when the model answers every observed
    ``[geophysics]`` datum itself (built on a stack with ``[geophysics]``): such a model is
    used as before. ``model``: the deck stack's forward model, if built already (else it is
    built here, :func:`composition.build_geophysics`). Refusals are returned, not raised
    (:class:`GeophysicsDecision`): the model answers some of the data and not others, or
    predicts neither the data nor state fields, or predicts from companion runs.
    """
    if config.geophysics is None:
        return GeophysicsDecision()
    if model is None:
        model = composition.build_geophysics(config)
    assert model is not None  # [geophysics] is configured
    keys = [k for k in observations.keys if model.owns(k)]
    own = set(original.domain.keys)
    trained = [k for k in keys if k in own]
    if len(trained) == len(keys):
        return GeophysicsDecision()
    name = original.path
    if trained:
        # Its own answers were gated; computed ones would silently replace them.
        untrained = [k for k in keys if k not in own]
        return GeophysicsDecision(
            model,
            f"the surrogate {name} was trained on {len(trained)} of the [geophysics] data "
            f"(e.g. {', '.join(str(k) for k in trained[:3])}) and not on {len(untrained)} "
            f"(e.g. {', '.join(str(k) for k in untrained[:3])}): it must answer all of them "
            "itself, or none (then they are computed from its predicted fields)",
        )
    fitted = original.model
    if isinstance(fitted, EarlyStartSurrogate | CoarseCorrectedSurrogate):
        return GeophysicsDecision(
            model,
            f"the surrogate {name} predicts from runs of each member (an early part, or a "
            "coarse model), which [geophysics] data computed from its fields do not support "
            "yet",
        )
    if not predicts_fields(fitted):
        return GeophysicsDecision(
            model,
            f"the surrogate {name} predicts neither the [geophysics] data nor the state fields "
            "they are computed from",
        )
    return GeophysicsDecision(model)


#: Why a refit is refused when ``[geophysics]`` data come from the fields.
_DERIVED_REFIT = (
    '[surrogate] on_check_failure = "refit" with [geophysics] data computed from the '
    "surrogate's predicted fields: the checks' runs do not save the state fields a "
    'refit learns; use "stop" or "simulator"'
)


def derived_geophysics_refusals(section: SurrogateRunSection) -> list[str]:
    """Return why ``section`` is refused when ``[geophysics]`` data come from the fields.

    As with ``[[field_responses]]`` (:func:`refusals`), for the same reasons: the checks'
    runs save no state fields for a refit to learn from, and the model's predictive variance
    is of its own outputs, not of the data the forward model computes from them.
    """
    found = []
    if section.on_check_failure == "refit":
        found.append(_DERIVED_REFIT)
    if section.variance_in_errors:
        found.append(
            "[surrogate] variance_in_errors with [geophysics] data computed from the "
            "surrogate's predicted fields: the model's predictive variance is of its own "
            "outputs, not of data computed from its fields"
        )
    return found


@dataclass(frozen=True)
class _TrainedInputs:
    """What a model's build recorded of its inputs.

    ``constant``: those with one value in every run, ``{name: (size,)}`` (``None``: its values
    are not at hand); ``None`` when that is not known. ``where(name)``: how to read such a
    value in full.
    """

    names: frozenset[str]
    constant: Mapping[str, NDArray[np.float64] | None] | None
    where: Callable[[str], str]


def _recorded_inputs(path: Path, manifest: SurrogateManifest) -> _TrainedInputs | None:
    """Return a model's inputs from its manifest, its reference pack or its snapshots.

    In that order: a model built before its manifest recorded them needs one of its other
    files. The snapshots are found by a relative path, so a copied model's folder may hold
    another build's: they count only with the digest the manifest records. ``None`` when
    nothing readable has them.
    """
    if manifest.input_sizes is not None and manifest.records_constants():
        names = frozenset(manifest.input_sizes)
        constant = manifest.constant_values()
        if None not in constant.values():
            return _TrainedInputs(names, constant, lambda n: f"constant_inputs[{n!r}] of {path}")
        # Many values: in the pack or the snapshots, if they are still there.
        other = _inputs_beside(path, manifest)
        if other is not None and other.constant is not None:
            return other
        return _TrainedInputs(names, constant, str)
    return _inputs_beside(path, manifest)


def _inputs_beside(path: Path, manifest: SurrogateManifest) -> _TrainedInputs | None:
    """Return a model's inputs from its reference pack or its snapshots (as above)."""
    try:
        pack = reference_pack(path)
    except ConfigError:  # missing or damaged: whatever needs it says so
        pack = None
    if pack is not None and pack.inputs:
        return _TrainedInputs(
            frozenset(pack.inputs), pack.constant_inputs, lambda n: _in_pack(path, n)
        )
    names = None if manifest.input_sizes is None else frozenset(manifest.input_sizes)
    reference = manifest.snapshots
    if reference is not None and reference.path is not None:
        file = Path(path).resolve().parent / reference.path
        constant = None
        try:
            if snapshots_digest(file) == reference.digest:
                with np.load(file, allow_pickle=False) as data:
                    found = frozenset(str(v["name"]) for v in json.loads(str(data["layout"])))
                names = found if names is None else names
                constant = constant_snapshot_inputs(file)
        except (ApexError, OSError, EOFError, KeyError, ValueError, TypeError,
                zipfile.BadZipFile):  # fmt: skip
            pass  # a missing or corrupt file, or a malformed layout: not known
        if names is not None:
            return _TrainedInputs(
                names, constant,
                lambda n: "apex.storage.surrogate_directory.constant_snapshot_inputs("
                          f"pathlib.Path({str(file)!r}))[{n!r}]",
            )  # fmt: skip
    return None if names is None else _TrainedInputs(names, None, str)


def _trained_inputs(path: Path, manifest: SurrogateManifest) -> frozenset[str] | None:
    """Return the names of a model's inputs (:func:`_recorded_inputs`), ``None`` if unknown."""
    found = _recorded_inputs(path, manifest)
    return None if found is None else found.names


def _refuse_unseen_inputs(name: Path, learnt: Collection[str], given: Iterable[str]) -> None:
    """Refuse a run whose deck reads values the surrogate was not trained on.

    Such a value changes the member's deck run but neither the predicted fields nor the
    reference pack's arrays, which would then be used as if they were the member's own.
    One the build gave every run alike is held to that value, member by member
    (:meth:`PredictedGeophysics.forecast`): the same value again is no error.

    Raises
    ------
    ConfigError
        Naming the values, and what to do.
    """
    unknown = [n for n in given if n not in learnt]
    if not unknown:
        return
    raise ConfigError(
        f"the surrogate {name} was not trained on {', '.join(unknown)}, which this run's state "
        "gives its deck: its fields, and the static arrays its reference pack shares, would be "
        "the same for every value, and so would the [geophysics] data computed from them. "
        "Build the surrogate again on a case that varies them, or take them out of "
        "[[state.variables]]; or, if one is a petro-elastic parameter, name it in [geophysics] pem"
    )


def _refuse_absent_inputs(
    name: Path, learnt: Iterable[str], given: Collection[str], pack: ReferencePack
) -> None:
    """Refuse a run whose deck is not given a value every run of the build was.

    The run's deck then has a value of its own, unknown here, which neither the predicted
    fields nor the pack's arrays follow; and a surrogate need not miss an input it was fitted
    with (one that never varied, say).

    Raises
    ------
    ConfigError
        Naming the values, those the build held constant with theirs, and what to do.
    """
    absent = sorted(n for n in learnt if n not in given)
    if not absent:
        return
    known = [
        f"{n}: {_brief(v, _in_pack(name, n))}"
        for n, v in pack.constant_inputs.items()
        if n in absent
    ]
    held = (
        f" The build held these at one value, which is the one to give: {'; '.join(known)}. A "
        "[prior.variables] generator 'file' whose members are all equal gives it (gaussian "
        "refuses std = 0)."
        if known else ""
    )  # fmt: skip
    raise ConfigError(
        f"the surrogate {name} was trained with {', '.join(absent)} as inputs, which this run's "
        "state does not give its deck: the deck's own values may be others, and the predicted "
        "fields, the reference pack's arrays and the [geophysics] data computed from them would "
        "not follow them. Add them to [[state.variables]] (or as a [[parameterizations]] output) "
        f"and to the deck template, or build the surrogate again on a case without them.{held}"
    )


def _brief(values: NDArray[np.float64], where: str) -> str:
    """Return a constant input's value, or its range and where to read it when its cells differ.

    In full: a rounded one, given to the run, would be refused as another value. ``where``:
    the expression that gives every value.
    """
    low, high = float(values.min()), float(values.max())
    if low == high:
        return repr(low)
    return f"{low!r} to {high!r} over its {values.size} values (all of them: {where})"


def _in_pack(model_file: Path, variable: str) -> str:
    """Return the expression that reads a constant input from a model's reference pack."""
    return (
        f"apex.services.surrogates.reference_pack({str(model_file)!r})"
        f".constant_inputs[{variable!r}]"
    )


def _refuse_untrained(
    config: HistoryMatchConfig,
    original: ActiveModel,
    observations: ObservationSet,
    *,
    layout: StateLayout | None,
    model_error: ModelErrorModel | None,
    geophysics: GeophysicsModel | None,
) -> tuple[list[str], "_HeldInputs | None"]:
    """Refuse a run that estimates a variable its surrogate was not trained on.

    The surrogate gives the same forecast for every value of it, so the data would update it
    by chance correlations only, without a sign that anything is wrong (a model need not miss
    an input it does not know). Judged on what the deck reads, after any
    ``[[parameterizations]]``, whatever ``outside`` says; left out is what a wrapper alone
    reads: the model error's parameters, and the petro-elastic ones when no ``[geophysics]``
    datum is observed (a surrogate that answers such data itself must know them).

    A variable with one value in every run of the build was not learnt either: it is refused
    when the run's own prior varies it. Nothing is drawn here: that is judged on the prior
    the run starts from (:meth:`_HeldInputs.judge`).

    Returns
    -------
    tuple[list[str], _HeldInputs or None]
        What cannot be told (for the plan), and the inputs the prior is to be judged for.

    Raises
    ------
    ConfigError
        Naming the variables, and what to do.
    """
    wrapped = set() if model_error is None else {model_error.state_variable}
    if config.geophysics is not None:
        forward = composition.build_geophysics(config) if geophysics is None else geophysics
        assert forward is not None  # [geophysics] is configured
        if not any(forward.owns(k) for k in observations.keys):
            wrapped |= set(forward.state_variables)
    given = [n for n in _input_sizes(config, layout) if n not in wrapped]
    return _judge_inputs(config, original, given, layout)


def refuse_unlearnt_prediction(
    config: HistoryMatchConfig, model_file: Path, layout: StateLayout, identity: str | None = None
) -> "tuple[list[str], _HeldInputs | None]":
    """Refuse a prediction whose ensembles hold a variable its surrogate was not trained on.

    As a history match is (:func:`_refuse_untrained`): the members' forecasts would not
    follow that variable, so their spread would lack its effect without a sign. ``config`` is
    the run whose ensembles are forecast. A prediction forecasts the deck's series alone, so
    the petro-elastic variables of the run's ``[geophysics]`` are left out.

    Returns
    -------
    tuple[list[str], _HeldInputs or None]
        What cannot be told, and the inputs each ensemble is to be judged for
        (:meth:`_HeldInputs.of`, :meth:`_HeldInputs.judge`).

    Raises
    ------
    ConfigError
        Naming the variables, and what to do; or if the model's files are refused, or are
        not those of ``identity`` (when given).
    """
    original = active_model(model_file, identity)
    wrapped: set[str] = set()
    if config.geophysics is not None:
        try:
            forward = composition.build_geophysics(config)
        except (OSError, TypeError, ValueError, KeyError, PluginError) as error:
            raise ConfigError(
                "the predicted run's [geophysics] cannot be built, which tells the variables "
                f"that only its data depend on: {_said(error)}"
            ) from error
        assert forward is not None  # [geophysics] is configured
        wrapped = set(forward.state_variables)
    given = [n for n in _input_sizes(config, layout) if n not in wrapped]
    return _judge_inputs(config, original, given, layout, predicts=True)


def _judge_inputs(
    config: HistoryMatchConfig,
    original: ActiveModel,
    given: Sequence[str],
    layout: StateLayout | None,
    *,
    predicts: bool = False,
) -> "tuple[list[str], _HeldInputs | None]":
    """Hold the values ``given`` to the deck to what the surrogate's build recorded.

    ``predicts``: for a prediction of the run ``config``, not for the run itself. Returns and
    raises as :func:`_refuse_untrained`.
    """
    name = original.path
    learnt = _recorded_inputs(name, original.manifest)
    partly = _simulates_part(original)
    ignored = "missed by what the surrogate learnt" if partly else "ignored"
    uses = "of the predicted run's state" if predicts else "this run estimates"
    if learnt is None:
        return [
            f"the surrogate {name} records neither its inputs nor a readable snapshot set of its "
            f"own build, so whether it was trained on every variable {uses} "
            f"({', '.join(given)}) cannot be told: one it was not trained on would be {ignored} "
            "without a sign"
        ], None
    unknown = [n for n in given if n not in learnt.names]
    if unknown:
        raise ConfigError(
            _untrained(
                f"the surrogate {name} was not trained on {', '.join(unknown)}"
                + (", which the predicted run's state gives its members" if predicts else ""),
                unknown,
                "take it out of this run's [[state.variables]] (or [[parameterizations]]): the "
                "build's deck template, which this run shares, has no place for it",
                partly=partly,
                predicts=predicts,
            )
        )
    if learnt.constant is None:
        return [
            f"the snapshots of the surrogate {name} cannot be read, or are another build's, so "
            f"whether a variable {uses} ({', '.join(given)}) had one value in every "
            f"run of its build cannot be told: one that had would be {ignored} without a sign"
        ], None
    constant = {n: v for n, v in learnt.constant.items() if n in given}
    held = _held_inputs(config, name, constant, layout, learnt.where, partly=partly)
    return [], held


def _simulates_part(original: ActiveModel) -> bool:
    """Whether each forecast starts from a run of its member (a coarse one, or an early part)."""
    return original.manifest.coarse is not None or hasattr(original.model, "predict_from_early")


@dataclass(frozen=True)
class _HeldInputs:
    """The inputs a surrogate's build held at one value, against which a prior is judged.

    ``constant``: the build's values ``{variable: (n,)}`` (``None``: not at
    hand); ``where(name)``: how to read them in full; ``partly``: :func:`_simulates_part`.
    """

    config: HistoryMatchConfig
    model_file: Path
    constant: Mapping[str, NDArray[np.float64] | None]
    layout: StateLayout
    where: Callable[[str], str]
    partly: bool
    #: Whether another constant value than the build's is to be said (predicted fields'
    #: own notes and forecasts say it).
    others: bool = True
    #: The prediction's ensemble that is judged; ``None``: a history match's own prior.
    ensemble: str | None = None

    def of(self, ensemble: str) -> "_HeldInputs":
        """Return these inputs to judge a prediction's ensemble for, named in its messages."""
        return dataclasses.replace(self, ensemble=ensemble)

    def judge(self, prior: NDArray[np.float64]) -> list[str]:
        """Refuse a prior ``(n_state, members)`` that varies one of the inputs.

        Returns
        -------
        list[str]
            What is to be warned of: an input at one value over the prior too, but another
            than the build's; an output of a parameterization whose state varies over the
            prior, so that an update may move it; or that the prior could not be judged.

        Raises
        ------
        ConfigError
            Naming the variables, their values in the build, and what to do.
        """
        try:
            state = dict(self.layout.split(prior))
            properties = PropertyMap(composition.build_parameterizations(self.config), self.layout)
            members = properties.ensemble(state)
        except Exception as error:  # noqa: BLE001  (any plugin's; the forecast says it again)
            return [self.unknown(f"its [[parameterizations]] fail: {_said(error)}")]
        # What a parameterization computes from a state variable that varies.
        moving = {n for n, v in state.items() if np.any(np.asarray(v) != np.asarray(v)[:, :1])}
        computed: set[str] = set()
        for parameterization in properties.parameterizations:
            if moving & set(parameterization.variables):
                moving |= set(parameterization.outputs)
                computed |= set(parameterization.outputs)
        varied, other, movable, unread = [], [], [], []
        for variable, recorded in self.constant.items():
            values = np.asarray(members[variable], dtype=np.float64)
            known = values[:, 0] if recorded is None else recorded
            if values.shape[0] != known.size:
                continue  # another size: the model's own refusal
            # But for round-off, which an update leaves in a variable with no spread.
            if not one_value_each(values):
                varied.append(variable)
                continue
            if not is_constant_value(values, known):
                other.append(variable)
            if recorded is None:
                unread.append(variable)
            if variable in computed and self.ensemble is None:  # a prediction updates nothing
                movable.append(variable)
        if varied:
            raise ConfigError(self._refusal(varied, [n for n in varied if n in computed]))
        notes = []
        if other and self.others:
            notes.append(
                f"every run of the surrogate's build had one value of {', '.join(other)}, and "
                f"every member of {self._whose} has another one: {self._what} of the build's "
                "value"
            )
        if unread and self.others:
            notes.append(
                f"{', '.join(unread)}: one value in every run of the surrogate's build and in "
                f"every member of {self._whose}, but the build's is in its snapshots.npz, "
                f"which cannot be read here: if it is another one, {self._what} of the build's "
                "value"
            )
        if movable and self.others:
            notes.append(
                f"{', '.join(movable)}: one value in every run of the surrogate's build and in "
                "every member of this run's prior, but computed by [[parameterizations]] from "
                "state variables that vary: an update may give a member another value, and "
                f"{self._what} of the build's value"
            )
        return notes

    @property
    def _whose(self) -> str:
        """Whose members are judged."""
        return "this run" if self.ensemble is None else f"the ensemble {self.ensemble!r}"

    @property
    def _what(self) -> str:
        """What stays the build's whatever the member's value (``... of the build's value``)."""
        return (
            "what the surrogate makes of each member's own simulation is that"
            if self.partly
            else "the surrogate's forecasts are those"
        )

    def unknown(self, why: str) -> str:
        """Return the warning that the prior could not be judged, ``why``."""
        whose = "this run's prior" if self.ensemble is None else self._whose
        return (
            "every run of the surrogate's build had one value of "
            f"{', '.join(sorted(self.constant))}, and whether {whose} varies it cannot "
            f"be told: {why}"
        )

    def _refusal(self, varied: Sequence[str], made: Sequence[str]) -> str:
        """Return the refusal of ``varied``; ``made``: those a parameterization computes."""
        known = ((n, self.constant[n]) for n in varied)
        held = "; ".join(
            f"{n}: in the build's snapshots.npz, which cannot be read here"
            if v is None
            else f"{n}: {_brief(v, self.where(n))}"
            for n, v in known
        )
        if self.ensemble is not None:
            return _untrained(
                f"every training run of the surrogate {self.model_file} had one value of "
                f"{', '.join(varied)} ({held}), and {self._whose} varies it",
                varied, "", partly=self.partly, predicts=True,
            )  # fmt: skip
        # A parameterization's output has no prior of its own.
        through = (
            f" ({', '.join(made)}: computed by [[parameterizations]], so hold the state variables "
            "it is computed from at the value that gives it)"
            if made else ""
        )  # fmt: skip
        return _untrained(
            f"every training run of the surrogate {self.model_file} had one value of "
            f"{', '.join(varied)}",
            varied,
            f"give every member the build's value ({held}; a [prior.variables] generator "
            f"'file' whose members are all equal gives it, gaussian refuses std = 0){through}",
            partly=self.partly,
        )


def _held_inputs(
    config: HistoryMatchConfig, model_file: Path,
    constant: Mapping[str, NDArray[np.float64] | None],
    layout: StateLayout | None, where: Callable[[str], str], *, partly: bool = False,
    others: bool = True,
) -> _HeldInputs | None:  # fmt: skip
    """Return the build's constant inputs to judge a prior for, ``None`` when it held none."""
    if not constant:
        return None
    layout = composition.build_layout(config) if layout is None else layout
    return _HeldInputs(config, model_file, constant, layout, where, partly, others)


#: The most a prediction's validation reads of its run's stored ensembles, in bytes of their
#: checkpoints (ASSUMED: a second or so from a local disk); more are judged at the start.
VALIDATION_READ_BYTES = 100_000_000


#: The largest prior a validation draws (ASSUMED, from timings on 2 cores of a dense
#: Gaussian field with 100 members: 0.5 s at 2,900 cells per layer, 9 s at 4,900): the
#: values of one variable, and those of the whole ensemble.
VALIDATION_DRAW_SIZE = 3_000
VALIDATION_DRAW_VALUES = 1_000_000


def prior_notes(
    config: HistoryMatchConfig, layout: StateLayout, forecasting: SurrogateForecasting
) -> list[str]:
    """Judge the prior a run will draw, before it starts, where that costs little.

    Only when the surrogate's build held an input at one value, only with generators that
    allow it, and up to :data:`VALIDATION_DRAW_SIZE` and :data:`VALIDATION_DRAW_VALUES`:
    otherwise a warning says that the run's start judges it. Drawn as the run will draw it
    (its seed and stream).

    Raises
    ------
    ConfigError
        If the prior varies such an input.
    """
    held = forecasting.held_inputs
    if held is None:
        return []
    later = "the run's start will tell, before its first forecast, and refuse it then"
    try:
        undrawn = composition.undrawn_priors(config)
        if undrawn:
            named = ", ".join(f"{v} ({g})" for v, g in undrawn.items())
            return [held.unknown(f"validation does not draw the prior of {named}; {later}")]
        sizes = [n for n in composition.sized_priors(config).values() if n is not None]
        members = config.prior.ensemble_size or max(sizes, default=0)
        if (
            max(v.size for v in layout.variables) > VALIDATION_DRAW_SIZE
            or layout.n_state * members > VALIDATION_DRAW_VALUES
        ):
            return [held.unknown(f"the prior is too large to draw in validation; {later}")]
        drawn = composition.draw_prior_ensemble(
            config, layout, config.prior.ensemble_size,
            RandomStreams.from_seed(config.run.seed)["prior"],
        )  # fmt: skip
    except Exception as error:  # noqa: BLE001  (any generator's own failure)
        return [held.unknown(f"it cannot be drawn: {_said(error)}")]
    return list(held.judge(drawn))


def _said(error: BaseException) -> str:
    """Return an error's type and message."""
    return f"{type(error).__name__}: {error}"


def _untrained(
    found: str,
    variables: Sequence[str],
    instead: str,
    *,
    partly: bool = False,
    predicts: bool = False,
) -> str:
    """Return the refusal of a run that estimates ``variables``, ``found`` not to be learnt.

    ``instead``: what to do for a run that should not estimate them. ``partly``:
    :func:`_simulates_part`. ``predicts``: of a prediction of such a run, which has no
    ``instead``: its ensembles are what the finished run left.
    """
    listed = ", ".join(variables)
    if predicts:
        effect = (
            "only the simulation each forecast starts from follows it, not what the surrogate "
            f"makes of it, so the forecasts would miss part of the effect of {listed}"
            if partly
            else "the surrogate's forecasts do not follow it, so they would miss the effect of "
            f"{listed}, and their spread its uncertainty"
        )
        return (
            f"{found}: {effect}. "
            "Build the surrogate again on runs that vary it (in the build's case or its "
            "realizations), or predict without [surrogate]"
        )
    effect = (
        "only the simulation each forecast starts from follows it, not what the surrogate makes "
        f"of it, so the data would change {listed} wrongly by an unknown amount"
        if partly
        else "the surrogate's forecasts do not follow it, so the data could only change "
        f"{listed} by chance"
    )
    return (
        f"{found}, which this run estimates: {effect}. Build the surrogate again on a case "
        f"that varies what this run estimates; or {instead}; or run without [surrogate]. A run "
        "already started must be started again: it cannot be resumed with this surrogate"
    )


def _statics_from_state(
    declared: Mapping[str, str], pack: ReferencePack, inputs: Mapping[str, int]
) -> dict[str, str]:
    """Return ``[geophysics] static_from_state``, checked against the pack and the state.

    ``inputs`` are the values the deck reads, by name, with their sizes: the state's after
    any ``[[parameterizations]]``.

    Raises
    ------
    ConfigError
        If a variable is not one of them or is not a value per cell, or the array was equal
        in every deck run, so that the deck did not take it from the variable, or the
        variable had one value (which every member is held to).
    """
    where = "[geophysics] static_from_state"
    for name, variable in declared.items():
        if variable not in inputs:
            raise ConfigError(
                f"{where}: {name} from {variable!r}, which is not a variable the deck reads "
                f"({', '.join(inputs) or 'none'})"
            )
        if inputs[variable] not in (pack.n_cells, pack.n_active):
            raise ConfigError(
                f"{where}: {name} from {variable!r}, which has {inputs[variable]} values, not "
                f"the grid's {pack.n_cells} cells or its {pack.n_active} active cells"
            )
        if name in pack.statics:
            raise ConfigError(
                f"{where}: {name} was equal in every deck run of the surrogate, so the deck "
                f"does not take it from {variable!r}, or that had one value: leave it out (the "
                "reference pack gives it)"
            )
        if name not in pack.differing:
            raise ConfigError(
                f"{where}: the deck runs' INIT files hold no {name} that differs between the "
                f"members (those that do: {', '.join(pack.differing) or 'none'})"
            )
    return dict(declared)


def predicted_geophysics(
    original: ActiveModel,
    model: GeophysicsModel,
    observations: ObservationSet,
    *,
    static_from_state: Mapping[str, str] | None = None,
    inputs: Mapping[str, int] | None = None,
    model_error_variable: str | None = None,
) -> GeophysicalForwardModel:
    """Return the forward model of ``model`` over the surrogate's predicted fields.

    What every member would lack is refused here, before any run: the observed data's
    fields and times are asked of the forward model once and held to the model's.
    ``static_from_state`` is ``[geophysics]``' own, ``inputs`` the values the run's deck
    reads, with their sizes: it is checked against them (:func:`_statics_from_state`), and
    they against the surrogate's own inputs (``None``: not checked).
    ``model_error_variable``: the state variable ``[model_error]`` takes as its own, left out
    of ``inputs``.

    Raises
    ------
    ConfigError
        If the surrogate has no reference pack; the run's deck reads a value the model was
        not trained on (:func:`_refuse_unseen_inputs`), or is not given one it was
        (:func:`_refuse_absent_inputs`); ``static_from_state`` is refused; the surrogate was
        trained on ``model_error_variable``, or on one of the forward model's own state
        variables (which it would no longer see), or its inputs are not recorded while the
        forward model has such variables; or does not predict a field or time the data read
        (or the pack's initial state lacks one); or the data read a static array neither the
        pack nor the member's state gives, temperature tables by region without the regions,
        a survey runs a program in the member's folder, the pack's grid is not
        ``[geophysics] grid_file``'s or has active cells the overburden file gives no
        pressure for, or its oil may be brine (an oil-gas deck with a CO₂ petro-elastic
        model) (:meth:`PredictedGeophysics.check_case`).
    """
    name = original.path
    pack = reference_pack(name)
    if pack is None:
        raise ConfigError(
            f"the surrogate {name} predicts state fields, and [geophysics] data computed from "
            "them need its reference pack (the deck runs' grid, units, shared static arrays "
            "and initial state), which it has none of: rebuild the surrogate with [case] "
            "reference_pack = true, which says why when its runs cannot give one"
        )
    variables = set(model.state_variables)
    learnt = frozenset(pack.inputs) or _trained_inputs(name, original.manifest)
    if inputs is not None:
        if learnt is None:
            raise ConfigError(
                f"the surrogate {name} records neither its inputs nor a readable snapshot set, "
                "so whether it knows the values this run's deck reads cannot be told: rebuild "
                "the surrogate"
            )
        deck = [n for n in inputs if n not in variables]
        _refuse_unseen_inputs(name, learnt, deck)
        if model_error_variable is not None and model_error_variable in learnt:
            raise ConfigError(
                f"the surrogate {name} takes {model_error_variable} as an input, which "
                "[model_error] sets as its own: build the surrogate without it"
            )
        # One the forward model takes as its own is refused below, for that reason.
        _refuse_absent_inputs(name, learnt - variables, inputs, pack)
    if variables:
        if learnt is None:
            raise ConfigError(
                f"[geophysics] sets {', '.join(sorted(variables))} as the petro-elastic "
                f"model's own, and the surrogate {name} records neither its inputs nor a "
                "readable snapshot set, so whether it was trained on them cannot be told: "
                "rebuild the surrogate"
            )
        taken = sorted(variables & learnt)
        if taken:
            raise ConfigError(
                f"the surrogate {name} takes {', '.join(taken)} as inputs, which [geophysics] "
                "sets as the petro-elastic model's own: build the surrogate without them"
            )
    declared = _statics_from_state(static_from_state or {}, pack, inputs or {})
    keys = [k for k in observations.keys if model.owns(k)]
    domain = original.domain
    forward = PredictedGeophysics(
        model, pack, declared, _limits_setting(original.model, domain.fields)
    )
    forward.check_case(keys)
    forward = forward.with_initial_for(keys, domain.fields, domain.field_times)
    forward.field_names(keys, domain.fields)
    fitted = {field_time_position(t) for t in domain.field_times}
    missing = [t for t in forward.field_times(keys) if field_time_position(t) not in fitted]
    if missing:
        raise ConfigError(
            f"[geophysics] reads the states at {', '.join(missing)}, which are not field "
            f"times of the surrogate {name} ({', '.join(domain.field_times) or 'none'})"
        )
    return forward


def _limits_setting(model: SurrogateModel, fields: Collection[str]) -> str | None:
    """Return the option that holds the model's saturations within 0 to 1 (``LimitedFields``).

    ``""`` when they are held already, ``None`` when the model cannot.
    """
    saturations = sorted(set(fields) & set(SATURATION_NAMES.values()))
    if not saturations or not isinstance(model, LimitedFields):
        return None
    return model.field_limits_setting(dict.fromkeys(saturations, (0.0, 1.0)))


def with_geophysics(active: ActiveModel, geophysics: GeophysicalForwardModel) -> ActiveModel:
    """Return ``active`` whose simulator computes ``[geophysics]`` data from its fields.

    The same loaded model, identity and loader: it is neither loaded nor hashed again, so
    it cannot change between the two.
    """
    old = active.simulator
    model, domain = old.fitted()
    simulator = SurrogateSimulator(
        model, domain, identity=old.identity, loader=old.loader, guard=old.guard,
        threads=old.threads, responses=old.responses, geophysics=geophysics,
    )  # fmt: skip
    return dataclasses.replace(active, simulator=simulator)


def refit_loader(
    extrapolate: bool,
    responses: Mapping[str, FieldOperator] | None,
    geophysics: GeophysicalForwardModel | None,
) -> functools.partial[ActiveModel]:
    """Return how a run loads its refits: as the original, derived data included."""
    return functools.partial(
        active_model, extrapolate=extrapolate, responses=responses, geophysics=geophysics
    )


def _field_data(config: HistoryMatchConfig) -> bool:
    return bool(config.observations.fields) or config.geophysics is not None


def workflow_refusal(
    workflow: str, model: object, plugin: str, fields: Sequence[str] = ()
) -> str | None:
    """Return why ``workflow`` refuses a surrogate, or why the surrogate refuses it.

    By its capabilities, then by the model's own word (revision 15,
    ``core.surrogates.WorkflowRefuser``). ``model`` is the fitted model (its capabilities
    read by :func:`apex.core.surrogates.capabilities_of`), ``plugin`` its registered name,
    ``fields`` the state fields the workflow asks of it, where they are known; ``None``
    when the workflow's requirement (``core.surrogates.SURROGATE_REQUIREMENTS``) is met and
    the model does not refuse.
    """
    problem = refusal(plugin, capabilities_of(model), workflow)
    if problem is not None or not isinstance(model, WorkflowRefuser):
        return problem
    reason = model.refuses_workflow(workflow, tuple(fields))
    if reason is None:
        return None
    name = SURROGATE_REQUIREMENTS[workflow].name()
    return f"the surrogate plugin {plugin!r} cannot serve {name}: {reason}"


def _refuse_fields(model: ActiveModel, fields: Sequence[str]) -> None:
    """Refuse a history match that reads fields the model does not give its members.

    Raises
    ------
    ConfigError
        With the model's own reason (``core.surrogates.WorkflowRefuser``).
    """
    plugin = _plugin_of(model.model, model.manifest)
    problem = workflow_refusal("history_matching", model.model, plugin, fields)
    if problem is not None:
        raise ConfigError(f"the surrogate {model.path}: {problem}")


def _plugin_of(model: object, manifest: object) -> str:
    """Return a model's registered name from its manifest (its class's name without one)."""
    plugin = getattr(manifest, "plugin", None)
    return plugin if isinstance(plugin, str) else type(model).__name__


def _configured_refit_refusals(config: HistoryMatchConfig) -> list[str]:
    """Return why ``config`` alone refuses ``on_check_failure = "refit"``."""
    found = []
    if config.model_error is not None:
        # A refit learns the deck from the checks' runs, which with model error are g + r.
        found.append(
            '[surrogate] on_check_failure = "refit" with [model_error]: the checks\' runs '
            "are the deck with its model error (g + r), not the deck alone a surrogate "
            'learns; use "stop" or "simulator"'
        )
    if config.field_responses:
        # The checks' runs return the observed data, not the state fields a
        # refit would learn from.
        found.append(
            '[surrogate] on_check_failure = "refit" with [[field_responses]]: the checks\' runs '
            'do not save the state fields a refit learns; use "stop" or "simulator"'
        )
    if config.data_transforms:
        found.append(
            '[surrogate] on_check_failure = "refit" with [[data_transforms]]: a refit is '
            "gated in the raw space, the checks in the transformed one"
        )
    return found


_REFIT_MODEL = '[surrogate] on_check_failure = "refit": the surrogate'


def _model_refit_refusals(section: SurrogateRunSection, model: ActiveModel) -> list[str]:
    """Return why a run's model, by its kind, refuses ``on_check_failure = "refit"``."""
    manifest = model.manifest
    name = model.path
    where = _REFIT_MODEL
    found = []
    if (
        getattr(manifest, "validation", None) is not None
        and isinstance(section.check_members, int)
        and section.check_members < 2
    ):
        # Validated by folds: a refit keeps none of the build's runs
        # out, so it is gated on a share of the checked runs only, and one leaves none.
        found.append(
            f"{where} {name} was validated by "
            "folds, so a refit is gated only on checked runs it holds out, and "
            f"check_members = {section.check_members} leaves none; raise check_members to at "
            'least 2, or use "stop" or "simulator"'
        )
    if getattr(model.model, "uses_gradients", False):
        # A run's checks are plain simulator runs (no sensitivities): a refit set would have
        # no gradients for such a model to learn from.
        found.append(
            f"{where} {name} learns from the "
            'runs\' gradients, which a run\'s checks do not make; use "stop" or "simulator", '
            "or rebuild it"
        )
    if getattr(model.model, "trains_on_coarse", False):
        # A run makes no coarse runs for such a model, and its refit set would need them.
        found.append(
            f"{where} {name} trains on coarse "
            'runs, which a run does not make; use "stop" or "simulator", or rebuild it'
        )
    if (model.domain.fields or fit_fields_of(model.model)) and not getattr(
        model.model, "refits_without_fields", False
    ):
        # A refit's snapshots hold the outputs alone: the fit would fail, the runs spent.
        found.append(
            f"{where} {name} was fitted on state fields, which a run's checks do not save, and "
            'cannot be fitted again without them; use "stop" or "simulator" ([surrogate] '
            "on_check_failure, for a run already started in its config.json)"
        )
    return found


def _refit_set_refusals(model: ActiveModel, observations: ObservationSet) -> list[str]:
    """Return why a run's model has no set to refit from, or none a refit can be gated on."""
    manifest = model.manifest
    name = model.path
    where = _REFIT_MODEL
    found = []
    if manifest.snapshots is None or manifest.snapshots.path is None:
        found.append(f"{where} {name} records no snapshot set to refit from")
    gate = manifest.gate
    if gate is not None and any(d.measure == "sigma_ratio" for d in gate.datatypes):
        observed = set(observations.keys)
        if any(k not in observed for k in model.model.keys):
            found.append(
                f"{where} {name} was gated "
                "against observation errors at keys this run does not observe"
            )
    return found


def refit_refusals(
    config: HistoryMatchConfig,
    model: ActiveModel,
    observations: ObservationSet,
    *,
    derived_geophysics: bool,
) -> list[str]:
    """Return why a run could not resume with ``on_check_failure = "refit"`` (none: it can).

    Whatever its own ``on_check_failure`` is: a check's failure names only the policies a
    resume would accept. The same rules refuse a run configured with ``"refit"``
    (:func:`refusals`, :func:`refuse_model`, :func:`derived_geophysics_refusals`).
    """
    assert config.surrogate is not None
    found = _configured_refit_refusals(config)
    found += _model_refit_refusals(config.surrogate, model)
    found += _refit_set_refusals(model, observations)
    if derived_geophysics:
        found.append(_DERIVED_REFIT)
    return found


def refusals(config: HistoryMatchConfig) -> list[str]:
    """Return why ``config``'s ``[surrogate]`` is refused, from the configuration alone.

    "Refused": fidelity levels, ``intersect_visage`` (and ERT's batches), and
    ``[[data_transforms]]`` on field data (§3, until tested); ``[model_error]`` with a refit
    (its capabilities are refused by :func:`surrogate_forecasting`); also
    ``variance_in_errors`` with data transforms (the variance is per raw datum). The
    adjoint update and executors running members remotely are refused when the run is built
    (:func:`refuse_parts`); the model's own refusals by :func:`refuse_model`.
    """
    section = config.surrogate
    if section is None:
        return []
    found = []
    if section.on_check_failure == "refit":
        found += _configured_refit_refusals(config)
    if config.method.name == "multilevel_esmda" or "levels" in config.method.options:
        found.append(
            "[surrogate] with fidelity levels (multilevel ES-MDA): a surrogate is not a level"
        )
    if config.field_responses and section.variance_in_errors:
        found.append(
            "[surrogate] variance_in_errors with [[field_responses]]: the model's predictive "
            "variance is of its own outputs, not of data computed from its fields"
        )
    name = config.simulator.name
    if name in REFUSED_SIMULATORS:
        found.append(f"[surrogate] over {name!r}: {REFUSED_SIMULATORS[name]}")
    if config.execution.name == "ert":
        found.append("[surrogate] with the 'ert' executor: ERT runs a case's members in batches")
    if config.data_transforms and _field_data(config):
        found.append(
            "[surrogate] with [[data_transforms]] on field data: the checks would gate them "
            "in a space not yet tested"
        )
    if section.variance_in_errors and config.data_transforms:
        found.append(
            "[surrogate] variance_in_errors with [[data_transforms]]: the predictive variance "
            "is per raw datum"
        )
    return found


def refuse_parts(method: object, executor: object, section: SurrogateRunSection) -> None:
    """Refuse what a method or executor cannot do with a surrogate.

    The adjoint update; an executor running members whole on other hosts (the remote
    mode: the surrogate's forecasts stay local, and the checks' runs would come back
    transformed there); ``variance_in_errors`` with a method that does not use a forecast's
    error variance (``uses_error_variance``: ES-MDA and ES; the iterative methods draw their
    perturbations once and judge trials on ``C_d``, where the variance would only reweight
    the step); a fallback (``refit``, ``simulator``) with an iterative method that cannot
    judge its trials against its accepted iterate forecast again (``rescore_accepted``).

    Raises
    ------
    ConfigError
        Naming what is refused.
    """
    if section.variance_in_errors and not getattr(method, "uses_error_variance", False):
        raise ConfigError(
            f"[surrogate] variance_in_errors with {type(method).__name__}: only ES-MDA and ES "
            "add a forecast's variance to the observation errors (an iterative method draws "
            "its perturbations once and judges its trials on C_d)"
        )
    if (
        section.on_check_failure != "stop"
        and getattr(method, "iterative", False)
        and not callable(getattr(method, "rescore_accepted", None))
    ):
        raise ConfigError(
            f'[surrogate] on_check_failure = "{section.on_check_failure}" with '
            f"{type(method).__name__}: it cannot judge its trials against its accepted "
            'iterate forecast by the new source; use "stop"'
        )
    if getattr(method, "uses_sensitivities", False):
        raise ConfigError(
            "[surrogate] with the adjoint update (sensitivities): surrogate gradients are not "
            "part yet"
        )
    if getattr(executor, "remote", False):
        raise ConfigError(
            "[surrogate] with an executor running members on other hosts (remote mode): "
            "surrogate forecasts stay on local workers; use the executor's other mode "
            '(e.g. mode = "files") for the simulator\'s runs'
        )


def _refuse_unserved(
    name: Path, model: SurrogateModel, domain: TrainingDomain, outputs: ObservedOutputs
) -> None:
    """Refuse ``[[field_responses]]`` a model was not gated to give.

    Raises
    ------
    ConfigError
        If the model predicts no fields, or not those the operators read at the observed times.
    """
    derived = outputs.derived
    assert derived is not None
    if isinstance(model, EarlyStartSurrogate | CoarseCorrectedSurrogate):
        raise ConfigError(
            f"the surrogate {name} predicts from runs of each member (an early part, or a coarse "
            "model), which [[field_responses]] do not support"
        )
    if not predicts_fields(model):
        raise ConfigError(
            f"the surrogate {name} predicts no state fields, which the [[field_responses]] "
            f"({', '.join(derived.operators)}) are computed from"
        )
    fields = [f for f in outputs.fields if f not in domain.fields]
    known = {field_time_position(t) for t in domain.field_times}
    times = [t for t in outputs.field_times if field_time_position(t) not in known]
    if fields or times:
        raise ConfigError(
            f"the surrogate {name} was not gated on what the [[field_responses]] read: "
            + "; ".join(
                f"{what} {', '.join(found)}"
                for what, found in (("fields", fields), ("times", times))
                if found
            )
            + " (build it from this case, or with [case] fields and field_times)"
        )


def _standing_check(
    name: Path, identity: str, config: HistoryMatchConfig, observations: ObservationSet
) -> SurrogateCheckSummary | None:
    """Return a model's last check, those that failed on other maps alone left out.

    One model serves several maps: poor where one looks, it may be good where
    this run's do, which its own gate or a check of them says (:func:`_refuse_ungated`).
    A failure on one of this run's maps stands until a newer check of that map passes.
    """
    checks = sorted(
        (c for c in _complete_checks(name) if c.identity == identity),
        key=lambda c: c.sequence,
        reverse=True,
    )
    derived = None
    if any(c.gate is not None and c.gate.responses for c in checks):
        derived = derived_data(
            config, observations.keys, np.asarray(observations.variances)
        ).derived
    # Each of this run's maps by the newest check that says something of it. A check passed on
    # another map does not, nor one that found it good with too few runs inside the domain to
    # judge; found bad by as few, it is bad.
    for label in () if derived is None else sorted(derived.signatures):
        for check in checks:
            if not _compared(check.gate, label, derived):
                continue
            if label.rpartition("@")[0] in _failed_datatypes(check) and not _accurate(
                check.gate, label, derived
            ):
                return check
            if _judged(check):
                break
    for check in checks:
        if check.passed or not _failed_elsewhere(check, derived):
            return check
    return None


def _compared(gate: GateResult | None, label: str, derived: DerivedData | None) -> bool:
    """Whether a gate compared this run's map ``label`` (``datatype@time``).

    The same operator and groups, at the same value indices: an RMS over a whole map bounds
    nothing on a part of it.
    """
    if gate is None or derived is None or label not in gate.responses:
        return False
    found = gate.responses[label]
    return (
        found.operator == derived.signatures.get(label)
        and found.indices == derived.errors[label].indices
    )


def _accurate(gate: GateResult | None, label: str, derived: DerivedData | None) -> bool:
    """Whether the error a gate found on a map passes by this run's observation errors.

    By the smallest of them, which bounds the RMS of the errors each divided by its own.
    """
    if gate is None or derived is None or not _compared(gate, label, derived):
        return False
    rms = gate.responses[label].rms
    return rms is not None and rms <= gate.tolerances.sigma_ratio * derived.errors[label].smallest


def _failed_datatypes(check: SurrogateCheckSummary) -> set[str]:
    """Return what a check's gate required and did not find, the state fields left out."""
    return set() if check.gate is None else _failed_outputs(check.gate)


def _failed_outputs(gate: GateResult) -> set[str]:
    """Return the datatypes a gate required and found too far off, the state fields left out."""
    return {d.datatype for d in gate.datatypes
            if d.required and not d.passed and d.measure != "field_rms"}  # fmt: skip


def _judged(check: SurrogateCheckSummary) -> bool:
    """Whether enough of a check's runs lay inside the model's domain to judge it."""
    return check.inside >= check.min_inside * check.succeeded


def _failed_elsewhere(check: SurrogateCheckSummary, derived: DerivedData | None) -> bool:
    """Whether a check failed only on other maps than this run's, or by smaller errors."""
    gate = check.gate
    if gate is None or not gate.responses or not _judged(check):
        return False
    if gate.rank is not None and not gate.rank.passed:
        return False
    if any(d.required and not d.passed and d.measure == "field_rms" for d in gate.datatypes):
        return False
    failed = _failed_datatypes(check)
    maps: dict[str, list[str]] = {}
    for label in gate.responses:
        maps.setdefault(label.rpartition("@")[0], []).append(label)
    return bool(failed) and all(
        d in maps
        and not any(
            _compared(gate, label, derived) and not _accurate(gate, label, derived)
            for label in maps[d]
        )
        for d in failed
    )


def _refuse_ungated(
    name: Path, identity: str, manifest: SurrogateManifest, derived: DerivedData
) -> None:
    """Refuse maps that neither the model's gate nor a passed check has compared.

    The fields they are computed from need not have passed (``DatatypeGate.required``), and
    a run may end before its first check.

    Raises
    ------
    ConfigError
        If a map or its groups are others than those gated, or its observation errors are too
        small for the error found there.
    """
    checks = sorted(
        (c for c in _complete_checks(name) if c.identity == identity),
        key=lambda c: c.sequence,
        reverse=True,
    )
    # The newest comparison of a map decides, the build's own being the oldest: an older pass
    # says nothing against what was found since. With too few runs inside the domain to judge,
    # a check may find a map bad, not good. A failed check counts for the maps it found good.
    gates = [*((c.gate, _judged(c)) for c in checks), (manifest.gate, True)]
    errors = derived.errors
    new, tighter = [], []
    for label in sorted(derived.signatures):
        good = None
        for compared, judged in gates:
            if compared is None or not _compared(compared, label, derived):
                continue
            entry = compared.responses[label]
            same = entry.rms is not None and entry.variances == errors[label].variances
            # By the gate's own verdict on the map, whatever else it failed (well data).
            passed = label.rpartition("@")[0] not in _failed_outputs(compared)
            found = (passed and same) or _accurate(compared, label, derived)
            if judged or not found:
                good = found
                break
        if good is None:
            new.append(label)
        elif not good:
            tighter.append(label)
    advice = (
        "run 'apex surrogate check' on the model against this configuration, which compares "
        "them with new simulator runs, or build the surrogate from this case"
    )
    if new:
        raise ConfigError(
            f"the surrogate {name} was not gated on this case's {', '.join(new)} (another map, "
            f"time or groups): {advice}"
        )
    if tighter:
        raise ConfigError(
            f"the surrogate {name} was compared on {', '.join(tighter)}, but the error last "
            "found there was not finite, or is not known to be small enough for this case's "
            f"observation errors: {advice}"
        )


def refuse_model(
    config: HistoryMatchConfig,
    model: ActiveModel,
    observations: ObservationSet,
    stack: SnapshotProvenance,
    *,
    geophysics: GeophysicsModel | None = None,
    may_refit: bool = True,
) -> None:
    """Refuse a model a run cannot use ("Refused").

    ``geophysics``: ``[geophysics]``' model when its data come from the model's fields
    (:func:`fields_geophysics`): those keys are not the model's own. ``may_refit = False``:
    the run will make no refit any more, so what one would lack is not refused.

    A model whose gate failed or whose last check failed; one built for another simulator
    stack or case; one whose domain lacks an observed key (every role: history matching,
    cv, test, field keys); a ``variance_in_errors`` model without ``predict_std``; a refit
    policy without the snapshots to refit from, or for a model that trains on coarse runs.

    Raises
    ------
    ConfigError
        Naming what is refused and why.
    """
    section = config.surrogate
    assert section is not None
    manifest = model.manifest
    name = model.path
    _refuse_fields(model, ())
    if isinstance(model.model, EarlyStartSurrogate) and isinstance(
        model.model, CoarseCorrectedSurrogate
    ):
        raise ConfigError(
            f"the surrogate {name} both corrects a coarse simulation and continues each "
            "member's early run: a run makes one kind of companion run, not both"
        )
    if isinstance(model.model, EarlyStartSurrogate):
        # Each member runs to the early date, then the model continues it.
        early = set(model.model.early_keys())
        if not any(key not in early for key in observations.keys):
            raise ConfigError(
                f"the surrogate {name} continues each member's run from "
                f"{model.model.early_until}, and every observation of this run lies up to "
                "that date: the simulator's early runs would be the whole forecast"
            )
    if section.on_check_failure == "refit" and may_refit:
        found = _model_refit_refusals(section, model)
        if found:
            raise ConfigError("; ".join(found))
    if manifest.gate is None or not manifest.gate.passed:
        failures = [] if manifest.gate is None else manifest.gate.failures()
        raise ConfigError(
            f"the surrogate {name} did not pass its gate ({'; '.join(failures) or 'none'}): "
            "rebuild it"
        )
    check = _standing_check(name, model.identity, config, observations)
    if check is not None and not check.passed:
        raise ConfigError(
            f"the surrogate {name} failed its last check ({check.id}: "
            f"{'; '.join(check.notes) or 'not passed'}): rebuild or refit it"
        )
    mismatches = manifest.provenance.stack_mismatches(stack)
    if mismatches:
        raise ConfigError(
            f"the surrogate {name} was built for another simulator stack or case "
            f"({', '.join(mismatches)} differ)"
        )
    outputs = derived_data(config, observations.keys, np.asarray(observations.variances))
    if outputs.derived is not None:
        _refuse_unserved(name, model.model, model.domain, outputs)
        _refuse_fields(model, outputs.fields)
        _refuse_ungated(name, model.identity, manifest, outputs.derived)
    # [geophysics] data computed from the model's fields are not its own keys.
    own = [k for k in outputs.keys if geophysics is None or not geophysics.owns(k)]
    outside = check_request(model.domain, own)
    if not outside.inside:
        raise ConfigError(f"the surrogate {name} cannot forecast this run: {outside.message()}")
    if section.variance_in_errors and not capabilities_of(model.model).uncertainty:
        raise ConfigError(
            f"[surrogate] variance_in_errors: the plugin {manifest.plugin!r} gives no "
            "predictive variance (predict_std; the capability uncertainty)"
        )
    if section.on_check_failure == "refit" and may_refit:
        found = _refit_set_refusals(model, observations)
        if found:
            raise ConfigError("; ".join(found))


def surrogate_forecasting(
    config: HistoryMatchConfig,
    observations: ObservationSet,
    stack: SnapshotProvenance,
    *,
    layout: StateLayout | None = None,
    executor: object = None,
    model_error: ModelErrorModel | None = None,
    geophysics_model: GeophysicsModel | None = None,
    may_refit: bool = True,
) -> SurrogateForecasting:
    """Compose what a run with ``[surrogate]`` holds, after every refusal.

    ``geophysics_model``: the deck stack's ``[geophysics]`` model, if built (it is not
    built again). ``may_refit``: :func:`refuse_model`'s.

    ``observations`` are the run's raw observations (every role), ``stack`` its simulator
    stack's provenance (:func:`stack_provenance`). A coarse-corrected model's coarse stack
    (from its manifest) is composed over the run's case, on the run's
    ``layout``, and run by the run's ``executor``; it must be the stack the model was
    built with.

    Raises
    ------
    ConfigError
        If the configuration or the model is refused.
    """
    section = config.surrogate
    assert section is not None
    found = refusals(config)
    if found:
        raise ConfigError("; ".join(found))
    extrapolate = section.outside == "surrogate"
    built = composition.build_field_responses(config)
    responses = None if built is None else built.operators
    original = active_model(section.model_file, extrapolate=extrapolate, responses=responses)
    decision = fields_geophysics(config, original, observations, geophysics_model)
    if decision.model is not None:
        # The model stands for the flow stack alone and [geophysics] runs on its fields:
        # the stack it is compared with leaves [geophysics] out, as [model_error] is (a
        # model trained on the data themselves keeps the whole digest).
        stack = stack.model_copy(update={"case_digest": case_digest(config, geophysics=False)})
    # The model's own refusals (its gate, its stack) first: [geophysics]' must not hide
    # them.
    refuse_model(config, original, observations, stack, geophysics=decision.model,
                 may_refit=may_refit)  # fmt: skip
    if decision.refusal is not None:
        raise ConfigError(decision.refusal)
    if decision.model is not None:
        derived = derived_geophysics_refusals(section)
        if derived:
            raise ConfigError("; ".join(derived))
    geophysics = None
    notes: list[str] = []
    held: _HeldInputs | None = None
    if decision.model is not None:
        assert config.geophysics is not None
        # The model error's own parameters are no deck's: it takes them off the member.
        own = None if model_error is None else model_error.state_variable
        geophysics = predicted_geophysics(
            original, decision.model, observations,
            static_from_state=config.geophysics.static_from_state,
            inputs={n: v for n, v in _input_sizes(config, layout).items() if n != own},
            model_error_variable=own,
        )  # fmt: skip
        assert decision.model is not None
        asked = [k for k in observations.keys if decision.model.owns(k)]
        _refuse_fields(original, geophysics.field_names(asked, original.domain.fields))
        original = with_geophysics(original, geophysics)
        if may_refit:
            # A member with another constant value is held to the build's by the forecast
            # itself (geophysics_notes says so); one the prior varies would stop it at its first
            # forecast, or leave its members to the simulator (outside = "simulator").
            names = set(_input_sizes(config, layout)) - {own}
            assert isinstance(geophysics, PredictedGeophysics)
            constant = {n: v for n, v in geophysics.pack.constant_inputs.items() if n in names}
            path = original.path
            held = _held_inputs(
                config, path, constant, layout, lambda n: _in_pack(path, n), others=False
            )
    elif may_refit:
        # Not of a run that asks the surrogate nothing more (complete, or the simulator's from
        # now on): its results stay readable.
        notes, held = _refuse_untrained(
            config, original, observations,
            layout=layout, model_error=model_error, geophysics=geophysics_model,
        )  # fmt: skip
    step_dates = None
    if model_error is not None:
        # The model error of the members the surrogate forecasts is
        # computed on its block states; refused when either part cannot. The deck's report
        # dates (from its text) after the configuration's refusals.
        # A state-input model (revision 8) reads the member's state: no dates, no states.
        state_inputs = isinstance(model_error, StateInputModel)
        if not state_inputs:
            step_dates = composition.model_error_step_dates(config)
        try:
            ModelErrorSimulator(original.simulator, model_error, step_dates=step_dates)
        except ValueError as error:
            raise ConfigError(
                f"[surrogate] with [model_error]: {error} (the surrogate "
                f"{section.model_file}, plugin {original.manifest.plugin!r})"
            ) from error
        if step_dates is not None:
            _refuse_untrained_dates(original, model_error, step_dates)
    manifest = original.manifest
    coarse = run_coarse_stack(config, original, layout, executor)
    assert manifest.gate is not None  # refused otherwise
    try:
        tolerances = (
            manifest.gate.tolerances
            if section.sigma_ratio is None
            else manifest.gate.tolerances.tightened(sigma_ratio=section.sigma_ratio)
        )
    except ValueError as error:
        raise ConfigError(f"[surrogate] sigma_ratio: {error}") from error
    kinds = {d.datatype: d.kind for d in manifest.gate.datatypes if d.kind is not None}
    variances = None
    if any(d.measure == "sigma_ratio" for d in manifest.gate.datatypes):
        index = {key: row for row, key in enumerate(observations.keys)}
        rows = [index[k] for k in original.model.keys if k in index]
        if len(rows) == len(original.model.keys):
            variances = np.ascontiguousarray(np.asarray(observations.variances)[rows])
    executor = (
        executors.create("serial")
        if section.workers is None
        else executors.create("process", workers=section.workers)
    )
    snapshots = (
        None
        if manifest.snapshots is None or manifest.snapshots.path is None
        else functools.partial(_model_snapshots, Path(section.model_file), manifest)
    )
    # The manifest's file options are relative to the model's folder; a refit reads them
    # there and records them relative to its own. The options the model hands its refits
    # (``core.surrogates.RefitOptions``) over the configuration's, as an optimization's
    # refits take them.
    given = {**manifest.options, **refit_options_of(original.model, manifest.plugin)}
    resolved = options_resolved_in(
        current_options(manifest.plugin, given), Path(section.model_file).parent
    )
    return SurrogateForecasting(
        section,
        original=original,
        executor=executor,
        tolerances=tolerances,
        variances=variances,
        kinds=kinds,
        loader=refit_loader(extrapolate, responses, geophysics),
        plugin=functools.partial(surrogate_models.create, manifest.plugin, **resolved),
        snapshots=snapshots,
        cost=model_cost(Path(section.model_file), original.identity),
        stored_options=functools.partial(options_relative_to, resolved),
        coarse=None if coarse is None else coarse.simulator,
        stored_coarse=None
        if manifest.coarse is None
        else functools.partial(
            coarse_relative_to,
            coarse_resolved_in(manifest.coarse, Path(section.model_file).parent),
        ),
        model_error=model_error,
        step_dates=step_dates,
        apex_commit=code_version()["commit"],
        refit_refused=refit_refusals(
            config, original, observations, derived_geophysics=geophysics is not None
        ),
        notes=notes,
        held_inputs=held,
    )


def _refuse_untrained_dates(
    model: ActiveModel, model_error: ModelErrorModel, step_dates: Mapping[int, str]
) -> None:
    """Refuse model-error report dates the surrogate was not validated at (revision 5).

    Its block states are asked at the deck's date of every report step the model reads:
    each must lie within the times its gate checked (``time_range``), or be a time of its
    keys when it records none; beyond them the states would be extrapolated unchecked.

    Raises
    ------
    ConfigError
        Naming the dates outside.
    """
    steps = getattr(model_error, "report_steps", ())
    dates = [step_dates[int(s)] for s in steps if int(s) in step_dates]
    domain = model.domain
    outside: list[str]
    if domain.time_range is not None:
        outside = list(check_request(domain, (), times=dates).times_outside)
    else:
        known = {k.time for k in domain.keys}
        outside = [d for d in dates if d not in known]
    if outside:
        raise ConfigError(
            f"[surrogate] with [model_error]: the model error reads report dates the "
            f"surrogate {model.path} was not validated at ({len(outside)}, e.g. "
            f"{outside[0]}): its states there would be extrapolated; rebuild it over them "
            "(observations or [case] times covering them), or leave those steps out of the "
            "model's report_steps"
        )


def run_coarse_stack(
    config: HistoryMatchConfig,
    model: ActiveModel,
    layout: StateLayout | None,
    executor: object,
) -> CoarseStack | None:
    """Return the coarse stack a run with a coarse-corrected model runs.

    ``None`` for any other model. The stack is the manifest's (its file options relative
    to the model's folder) over the run's case: it must be the one the model was built
    with, compared as the fine stack is (:meth:`SnapshotProvenance.stack_mismatches`).

    Raises
    ------
    ConfigError
        If the manifest records no coarse stack, the stack is refused or invalid, or it is
        not the model's.
    """
    if not isinstance(model.model, CoarseCorrectedSurrogate):
        return None
    manifest = model.manifest
    if manifest.coarse is None or manifest.provenance.coarse is None:
        raise ConfigError(
            f"the surrogate {model.path} corrects a coarse simulation but records no coarse "
            "stack: rebuild it (models record theirs since the step 2)"
        )
    if layout is None:
        layout = composition.build_layout(config)
    section = coarse_resolved_in(manifest.coarse, model.path.parent)
    built = coarse_stack(config, section, layout, executor)
    mismatches = manifest.provenance.coarse.stack_mismatches(built.provenance)
    if mismatches:
        raise ConfigError(
            f"the surrogate {model.path} was built for another coarse stack "
            f"({', '.join(mismatches)} differ)"
        )
    return built


def model_cost(model_file: Path, identity: str) -> BuildCost | None:
    """Return what the build of the model ``identity`` cost (decision 14), ``None`` if unknown.

    The file beside the manifest, if it is this model's; for a model built before it was
    written, the journal of the build the model is still in (``<build>/model/surrogate.json``,
    whose state names the model). The cost only informs: a file that cannot be read, or
    is another model's, is logged and passed over, never stopping a run.
    """
    try:
        cost = read_cost(model_file)
    except ConfigError as error:
        logger.warning("surrogate cost unreadable", extra={"event": "surrogate_cost_skipped",
                                                           "reason": str(error)})  # fmt: skip
        cost = None
    if cost is not None and cost.identity == identity:
        return cost
    if cost is not None:
        logger.warning(
            "surrogate cost of another model",
            extra={"event": "surrogate_cost_skipped", "path": str(cost_path(model_file)),
                   "reason": f"its model is {cost.identity[:12]}..., not {identity[:12]}..."},
        )  # fmt: skip
    build = Path(model_file).resolve().parent.parent
    if not SurrogateDirectory.holds_build(build):
        return None
    if SurrogateDirectory(build).read_state().get("identity") != identity:
        return None
    times = [
        float(r.seconds)
        for r in SurrogateDirectory(build).journal().values()
        if r.ok and r.seconds is not None and math.isfinite(r.seconds)
    ]
    if not times:
        return None
    return BuildCost(
        identity=identity, runs=len(times), mean_seconds=float(np.mean(times)),
        median_seconds=float(np.median(times)), total_seconds=float(np.sum(times)),
    )  # fmt: skip


def planned_evaluations(
    section: SurrogateRunSection,
    ensemble: int | None,
    single: int | None,
    members: int | None,
    *,
    iterative: bool = False,
) -> int | None:
    """Return the surrogate evaluations a run may take: its forecasts' members, and refits'.

    A refit repeats its iteration's forecast (``members``); an iterative method's accepted
    iterate and its mean model are forecast again by the refit too (``members + 1``).
    ``None`` when the method cannot bound its forecasts or the ensemble's size is unknown.
    """
    if ensemble is None or members is None:
        return None
    refits = section.max_refits if section.on_check_failure == "refit" else 0
    per_refit = 2 * members + 1 if iterative else members
    return ensemble * members + (single or 0) + refits * per_refit


def planned_simulator_runs(
    section: SurrogateRunSection, ensemble: int | None, members: int | None
) -> tuple[int | None, list[str]]:
    """Return the simulator runs a run with ``[surrogate]`` may take, and what to say of them.

    The checks (at most one per check iteration among the ``ensemble`` forecasts), the
    posterior's forecast and, where the simulator may take over (``outside`` or
    ``on_check_failure`` = ``"simulator"``), every forecast as the worst case.
    """
    if ensemble is None or members is None:
        return None, []
    checked = members if section.check_members == "all" else min(section.check_members, members)
    checks = 0 if section.check_every == 0 else (ensemble - 1) // section.check_every
    runs = checks * checked + members
    notes = []
    if section.outside == "simulator" or section.on_check_failure == "simulator":
        # Every forecast, and an iterative method's accepted iterate and mean model forecast
        # again when the simulator takes over.
        runs += ensemble * members + (members + 1 if section.on_check_failure == "simulator" else 0)
        notes.append(
            "the simulator may take over members outside the domain or the rest of the run: "
            "counted as if it forecast everything"
        )
    if section.outside == "surrogate":
        notes.append(
            'outside = "surrogate": members outside the validated domain are extrapolated '
            "by the surrogate (logged; counted in summary.extrapolated)"
        )
    return runs, notes


def geophysics_notes(
    config: HistoryMatchConfig, original: ActiveModel, ensemble: int | None
) -> list[str]:
    """Return what a plan says of ``[geophysics]`` data with a surrogate.

    ``ensemble``: the run's ensemble forecasts, at most (``None``: unknown).
    """
    if config.geophysics is None or config.surrogate is None:
        return []
    if original.simulator.geophysics is None:
        if not config.geophysics.static_from_state:
            return []
        return [
            "[geophysics] static_from_state is not used: the surrogate answers the "
            "[geophysics] data itself, not from predicted fields"
        ]
    forward = original.simulator.geophysics
    constant = forward.pack.constant_inputs if isinstance(forward, PredictedGeophysics) else {}
    notes = [
        f"every run of the surrogate's build had one value of {', '.join(sorted(constant))}: a "
        "member with another one stops this run (or is run by the simulator, if outside the "
        'domain with outside = "simulator"); build it again on a case that varies them if '
        "they are uncertain here"
    ] if constant else []  # fmt: skip
    every = config.surrogate.check_every
    if every and (ensemble is None or (ensemble - 1) // every):
        return notes
    reason = (
        "check_every = 0"
        if not every
        else f"check_every = {every}, and the run has at most {(ensemble or 1) - 1} updates"
    )
    return [
        *notes,
        "the [geophysics] data are computed from the surrogate's predicted fields, which no "
        f"gate compared with the simulator's, and no check of this run will ({reason}): only "
        "the posterior's forecast shows their error; set [surrogate] check_every = 1",
    ]


# ===================================================================== prediction (§6)


def _prediction_problem(
    path: Path, model: object, manifest: object, *, scenarios: bool
) -> str | None:
    """Return why a prediction refuses the model by its capabilities, or ``None``.

    With control scenarios the row is ``prediction_scenarios`` (the model must take the
    controls; the user, 2026-11-21), else ``prediction``.
    """
    workflow = "prediction_scenarios" if scenarios else "prediction"
    problem = workflow_refusal(workflow, model, _plugin_of(model, manifest))
    if problem is None:
        return None
    return f"the surrogate {path}: {problem}: predictions with it are not supported"


def prediction_refusal(section: PredictionSurrogateSection, *, scenarios: bool) -> str | None:
    """Return why a prediction refuses its surrogate by its capabilities, or ``None``.

    For validation (:func:`apex.services.prediction.check_prediction`): the model's files
    are read, nothing is run; ``scenarios`` whether the prediction has ``[controls]``.

    Raises
    ------
    ConfigError
        If the model's files cannot be read or are refused (:func:`load_surrogate`).
    PluginError
        If its plugin is not registered or cannot load it.
    """
    path = Path(section.model_file)
    loaded = load_surrogate(path)
    return _prediction_problem(path, loaded.model, loaded.manifest, scenarios=scenarios)


def prediction_surrogate(
    section: PredictionSurrogateSection,
    case: HistoryMatchConfig,
    simulator: Simulator,
    executor: object,
    property_map: PropertyMap,
    request: SeriesRequest,
    execution: str,
    *,
    layout: StateLayout | None = None,
    controls: Mapping[str, NDArray[np.float64]] | None = None,
) -> tuple[PredictionSurrogate, SeriesRequest]:
    """Compose a prediction's surrogate and resolve its axis against the model's keys.

    ``case`` is the run's configuration as the prediction runs it (its simulator, nothing
    that wraps it), ``simulator`` the prediction's stack before its parameterizations,
    ``executor`` (named ``execution``) where its simulator runs (an early-start model's
    early runs). The axis:
    the requested vectors matched against the model's scalar datatypes, and its times (by
    default the model's report times), every one a key of the model: none beyond its last
    report date (its horizon).

    With a control scenario (decision 6, §3): ``controls`` the blocks every
    member is given (after ``[[controls.parameterizations]]``), ``layout`` the run's state.
    The model must have been built over controls (an optimization-shaped case of the
    forecast: its manifest records the controls' box): on inputs that are the run's state
    after its parameterizations and these controls, by name and size, each control within
    the range the design spanned (:func:`_refuse_other_controls`). A model built over
    controls is refused without a scenario, and one built without them with one.

    Raises
    ------
    ConfigError
        If the model is refused (its gate or last check failed, another simulator stack or
        case, a coarse-corrected model), the axis lies outside its keys, or an early-start
        model's early runs could not run.
    """
    path = Path(section.model_file)
    loaded = active_model(path)
    manifest = loaded.manifest
    model = loaded.model
    controls = dict(controls or {})
    problem = _prediction_problem(path, model, manifest, scenarios=bool(controls))
    if problem is not None:
        raise ConfigError(problem)
    if manifest.gate is None or not manifest.gate.passed:
        failures = [] if manifest.gate is None else manifest.gate.failures()
        raise ConfigError(
            f"the surrogate {path} did not pass its gate ({'; '.join(failures) or 'none'}): "
            "rebuild it"
        )
    check = last_check(path, loaded.identity)
    if check is not None and not check.passed:
        raise ConfigError(
            f"the surrogate {path} failed its last check ({check.id}): rebuild or refit it"
        )
    built_over = manifest.control_box is not None
    if not built_over and manifest.provenance.case_digest == _OPTIMIZATION_CASE_DIGEST:
        raise ConfigError(
            f"the surrogate {path} was built on an optimization's case before its controls' "
            "box was recorded: rebuild it to use it in a prediction"
        )
    if built_over and not controls:
        raise ConfigError(
            f"the surrogate {path} was built over controls "
            f"({', '.join(sorted(manifest.control_box or {}))}): give the prediction's scenario "
            "as [controls]"
        )
    if controls and not built_over:
        raise ConfigError(
            f"the surrogate {path} was built without controls, and this prediction sets "
            f"[controls] ({', '.join(sorted(controls))}): it would predict as if the controls "
            "were its build's; build one over the controls, on an optimization-shaped case of "
            "the forecast (decision 6)"
        )
    # The prediction's deck must be the build's: a changed schedule (another deck, other
    # controls) is another stack, which the model has not seen.
    provenance = stack_provenance(case, simulator)
    if built_over:
        # Its case must have been an optimization's, whose case digest is that of an empty
        # document (no [geophysics] or [model_error]); a prediction's case never has them
        # either (remote_config). Anything else (a hand-edited manifest, another kind of
        # case) is refused; then the digest is left out, and the simulator, its options and
        # the deck are compared as for any model.
        if manifest.provenance.case_digest != _OPTIMIZATION_CASE_DIGEST:
            raise ConfigError(
                f"the surrogate {path} records controls but was not built on an "
                "optimization's case (its case digest is another's): rebuild it on an "
                "optimization-shaped case of the forecast"
            )
        provenance = provenance.model_copy(update={"case_digest": None})
    mismatches = manifest.provenance.stack_mismatches(provenance)
    if mismatches:
        raise ConfigError(
            f"the surrogate {path} was built for another simulator stack or case than this "
            f"prediction's ({', '.join(mismatches)} differ): build it on the prediction's deck "
            "and simulator options, from a case without [geophysics] or [model_error] (a "
            "prediction forecasts the simulator's series alone)"
        )
    scalar = [key for key in model.keys if key.index is None]
    datatypes = sorted({key.datatype for key in scalar})
    # In time order: ISO dates by date, step labels by number ("10" after "9").
    times = sorted({key.time for key in scalar}, key=time_position)
    try:
        vectors = match_vectors(request.vectors, datatypes)
    except ValueError as error:
        raise ConfigError(
            f"[prediction.outputs] vectors: {error} among the surrogate's ({', '.join(datatypes)})"
        ) from error
    wanted = list(times) if request.times is None else list(request.times)
    beyond = [t for t in wanted if t not in times]
    if beyond:
        raise ConfigError(
            f"[prediction.outputs] times: {beyond[0]} is not a report time of the surrogate "
            f"{path} (its keys run {times[0]} to {times[-1]}, its horizon)"
        )
    known = set(scalar)
    missing = [DataKey(t, v) for v in vectors for t in wanted if DataKey(t, v) not in known]
    if missing:
        raise ConfigError(f"the surrogate {path} does not answer {missing[0]}")
    # The run's own check, now: its domain's keys and times (the gated ones), before any
    # early run spends simulator time (the coder's review).
    outside = check_request(loaded.domain, [DataKey(t, v) for v in vectors for t in wanted])
    if not outside.inside:
        raise ConfigError(f"the surrogate {path} cannot forecast this prediction: "
                          f"{outside.message()}")  # fmt: skip
    if built_over:
        if layout is None:
            raise ValueError("prediction_surrogate needs the run's state layout with controls")
        _refuse_other_controls(path, manifest, layout, property_map, controls)
    if isinstance(model, EarlyStartSurrogate):
        composition.refuse_early_runs(path, model.early_until, executor, simulator, execution)
    names = set(controls)

    def inputs(blocks: Mapping[str, NDArray[np.float64]]) -> dict[str, NDArray[np.float64]]:
        # The state by the run's parameterizations; the scenario's controls as they are
        # (mapped by their own already, as every member is given them).
        state = {k: v for k, v in blocks.items() if k not in names}
        properties = state if property_map.identity else property_map.ensemble(state)
        properties = {**properties, **{k: v for k, v in blocks.items() if k in names}}
        return {
            name: np.ascontiguousarray(np.asarray(value, dtype=np.float64))
            for name, value in properties.items()
        }

    assert manifest.gate is not None
    surrogate = PredictionSurrogate(
        simulator=loaded.simulator,
        model=model,
        domain=loaded.domain,
        identity=loaded.identity,
        executor=executors.create("serial")
        if section.workers is None
        else executors.create("process", workers=section.workers),
        inputs=inputs,
        simulator_of=functools.partial(parameterized, properties=property_map),
        outside=section.outside,
        tolerances=manifest.gate.tolerances,
        kinds={d.datatype: d.kind for d in manifest.gate.datatypes if d.kind is not None},
    )
    return surrogate, SeriesRequest(vectors, tuple(wanted))


def _control_inputs(case: SurrogateCase) -> frozenset[str]:
    """Return the surrogate's inputs that come from an optimization's controls.

    The controls, followed through the case's parameterizations in order: an output of a
    parameterization reading a control is one (``control_schedule``'s steps), an output of
    one reading only realizations is not (a realization mapped to another name, e.g. ln k
    to ``permx``).
    """
    found = {v.name for v in case.layout.variables if v.name not in case.realizations}
    for parameterization in case.properties.parameterizations:
        if set(parameterization.variables) & found:
            found |= set(parameterization.outputs)
    return frozenset(found) & frozenset(case.input_layout.names)


def _refuse_other_controls(
    path: Path,
    manifest: SurrogateManifest,
    layout: StateLayout,
    property_map: PropertyMap,
    controls: Mapping[str, NDArray[np.float64]],
) -> None:
    """Refuse a model built over other inputs or controls than a prediction's scenario.

    decision 6, §3: the model's inputs must be the run's state after its
    parameterizations and the scenario's controls after theirs, by name and size, and each
    control, as the model sees it (after its parameterizations), must lie within the range
    the design spanned entry by entry (a surrogate does not extrapolate the controls; other
    knots of a schedule can put the same values elsewhere). From the manifest's
    ``input_sizes`` and ``control_inputs``; for a model built before it recorded them, from
    its build's snapshots.

    Raises
    ------
    ConfigError
        Naming what differs, or why an older model's snapshots are needed and unreadable.
    """
    given = {v.name: v.size for v in _input_layout(layout, property_map).variables}
    given |= {name: int(np.asarray(v).size) for name, v in controls.items()}
    if manifest.input_sizes is not None and manifest.control_inputs is not None:
        fitted = dict(manifest.input_sizes)
        ranges = {
            name: (np.asarray(low, dtype=np.float64), np.asarray(high, dtype=np.float64))
            for name, (low, high) in manifest.control_inputs.items()
        }
        for name, (low, high) in ranges.items():
            # As control_box's (_check_design): a damaged manifest is named, not indexed.
            size = fitted.get(name)
            if (
                size is None
                or low.shape != (size,)
                or high.shape != (size,)
                or not (np.all(np.isfinite(low)) and np.all(np.isfinite(high)))
                or not np.all(low <= high)
            ):
                raise ConfigError(
                    f"the surrogate {path}'s recorded range of the input {name!r} is not "
                    "finite, ordered and of the input's size: its manifest is damaged; "
                    "rebuild it"
                )
    else:
        try:
            trained = _model_snapshots(path, manifest)
        except ConfigError as error:
            raise ConfigError(
                f"the surrogate {path} was built before its manifest recorded its inputs; a "
                "prediction's scenario is then checked against its build's snapshots, which "
                f"cannot be read ({error}): rebuild it, or use it in its build directory"
            ) from error
        fitted = {v.name: v.size for v in trained.layout.variables}
        ranges = {
            name: (np.min(values, axis=1), np.max(values, axis=1))
            for name, values in trained.inputs.items()
            if name in controls
        }
    if given != fitted:
        raise ConfigError(
            f"the surrogate {path} was fitted on inputs {_sized(fitted)}, and this prediction "
            f"gives its members {_sized(given)} (the run's state after its parameterizations, "
            "and the scenario's controls after theirs): build it on the run's realizations "
            "and these controls"
        )
    for name, values in sorted(controls.items()):
        if name not in ranges:
            raise ConfigError(
                f"the surrogate {path} takes {name!r} as a realization, not a control: this "
                "prediction's scenario sets it"
            )
        low, high = ranges[name]
        value = np.asarray(values, dtype=np.float64).reshape(-1)
        outside = [i for i in range(value.size) if not low[i] <= value[i] <= high[i]]
        if outside:
            i = outside[0]
            raise ConfigError(
                f"the scenario's {name}[{i}] = {value[i]:g} (after its parameterizations) lies "
                f"outside the range the surrogate {path} was built over ({low[i]:g} to "
                f"{high[i]:g}; {len(outside)} of its {value.size} entries): a surrogate does "
                "not extrapolate the controls; widen the build's design"
            )


#: The case digest of an optimization's case (an empty document: ``stack_provenance``).
_OPTIMIZATION_CASE_DIGEST = _digest(_with_contents({}))


def _sized(sizes: Mapping[str, int]) -> str:
    """Return ``{name: size}`` as ``name (size), ...`` in name order."""
    return ", ".join(f"{name} ({size})" for name, size in sorted(sizes.items()))


# ===================================================================== optimization (§6)


def optimization_surrogate(
    config: OptimizationConfig, simulation: SimulatedObjective
) -> SurrogateObjective:
    """Return the objective an optimization with ``[surrogate]`` evaluates.

    ``simulation`` is the optimization's own simulated objective; it becomes the source of
    the checks and of the reported optimum (rows recorded ``simulator``), and the surrogate's
    objective shares its journal under a context that includes the model's identity.

    Raises
    ------
    ConfigError
        If the model cannot be used: its gate or its last check failed, it was built for
        another simulator stack or other inputs (controls, parameterizations, model arrays),
        or it does not answer the objective's keys.
    """
    section = config.surrogate
    assert section is not None
    assert config.simulator is not None
    path = Path(section.model_file)
    loaded = load_surrogate(path)
    manifest = loaded.manifest
    # an early-start model's evaluations would each need their own early
    # simulation first (revision 2: by its capabilities).
    problem = workflow_refusal("optimization", loaded.model, _plugin_of(loaded.model, manifest))
    if problem is not None:
        raise ConfigError(f"the surrogate {path}: {problem}: optimizations cannot use it")
    if manifest.gate is None or not manifest.gate.passed:
        failures = [] if manifest.gate is None else manifest.gate.failures()
        raise ConfigError(
            f"the surrogate {path} did not pass its gate ({'; '.join(failures) or 'none'}): "
            "rebuild it"
        )
    check = last_check(path, loaded.identity)
    if check is not None and not check.passed:
        raise ConfigError(
            f"the surrogate {path} failed its last check ({check.id}: "
            f"{'; '.join(check.notes) or 'not passed'}): rebuild it"
        )
    raw = simulators.create(config.simulator.name, **config.simulator.options)
    model = dict(simulation.model)
    provenance_ = stack_provenance(config, raw)
    corrects = isinstance(loaded.model, CoarseCorrectedSurrogate)
    if section.simulate_every:
        # Only an optimizer whose sole carried objective value is the
        # iterate's may have the objective change between its iterations.
        optimizer_class = optimizers.factory(config.optimizer.name)
        # Declared by the class itself: a subclass may carry more between its iterations
        # than the class it extends (it says so by declaring the flag again).
        if not vars(optimizer_class).get("scheduled_ensembles", False):
            raise ConfigError(
                f"[surrogate] simulate_every: the optimizer {config.optimizer.name!r} carries "
                "objective values between its iterations (or drives its own loop), which a "
                "change of source would leave stale: use enopt, or simulate_every = 0"
            )
        if corrects:
            raise ConfigError(
                f"[surrogate] simulate_every: the surrogate {path} corrects a coarse "
                "simulation; a schedule of simulated iterations is not offered for it"
            )
    coarse_built = None
    if corrects:
        # The coarse stack the model was built with, run on the
        # optimization's own executor.
        if manifest.coarse is None or manifest.provenance.coarse is None:
            raise ConfigError(
                f"the surrogate {path} corrects a coarse simulation but records no coarse "
                "stack: rebuild it (models record theirs since the step 2)"
            )
        coarse_built = optimization_coarse_stack(
            config, coarse_resolved_in(manifest.coarse, path.parent), model, simulation.executor
        )
        provenance_ = provenance_.model_copy(update={"coarse": coarse_built.provenance})
    mismatches = manifest.provenance.stack_mismatches(provenance_, require_coarse=corrects)
    if mismatches:
        raise ConfigError(
            f"the surrogate {path} was built for another simulator stack "
            f"({', '.join(mismatches)} differ)"
        )
    properties = optimization_services.control_properties(config, model)
    inputs = _input_layout(optimization_services.control_layout(config, model), properties)
    trained = _model_snapshots(path, manifest)
    if tuple(trained.layout.names) != tuple(inputs.names) or [
        v.size for v in trained.layout.variables
    ] != [v.size for v in inputs.variables]:
        raise ConfigError(
            f"the surrogate {path} was fitted on inputs {list(trained.layout.names)}, and this "
            f"optimization gives its simulations {list(inputs.names)} (controls, "
            "parameterizations and [model] arrays must be the build's)"
        )
    trained_rows = {key: row for row, key in enumerate(trained.keys)}
    outside = check_request(loaded.domain, simulation.keys)
    if not outside.inside:
        raise ConfigError(
            f"the surrogate {path} cannot evaluate this objective: {outside.message()}"
        )
    tolerances = (
        manifest.gate.tolerances.tightened(relative=section.relative)
        if section.relative
        else manifest.gate.tolerances
    )
    kinds = {d.datatype: d.kind for d in manifest.gate.datatypes if d.kind is not None}
    extrapolate = config.surrogate is not None and config.surrogate.outside == "surrogate"

    def surrogate_of(found: LoadedSurrogate) -> SurrogateSimulator:
        return SurrogateSimulator(
            found.model,
            found.domain,
            identity=found.identity,
            loader=functools.partial(fitted_model, str(found.path.resolve()), found.identity),
            # outside = "surrogate" (the user's explicit choice): members outside the domain
            # are answered (the workflow marks and counts them); keys outside are refused.
            guard=refuse_keys_outside if extrapolate else refuse_outside,
        )

    def mapped(simulator: Simulator) -> Simulator:
        return simulator if properties.identity else parameterized(simulator, properties)

    plain_surrogate = surrogate_of(loaded)
    surrogate_simulator = mapped(plain_surrogate)
    workers = section.workers
    executor = (
        executors.create("serial")
        if workers is None
        else executors.create("process", workers=workers)
    )
    context = _digest({"plain": simulation.context, "surrogate": loaded.identity})
    surrogate = SimulatedObjective(
        simulation.objective,
        surrogate_simulator,
        executor,
        simulation.run_dir,
        simulation.blocks,
        model,
        keep_simulations="none",
        progress=simulation.progress,
        context=context,
        journal=simulation.journal,
        source="surrogate",
    )
    simulation.source = "simulator"
    blocks = simulation.blocks
    coarse = None
    coarse_rows: list[int] = []
    if coarse_built is not None:
        # The coarse forecast is handed over at the model's keys, read from the coarse rows'
        # responses at the objective's keys.
        index = {key: row for row, key in enumerate(simulation.keys)}
        missing = [k for k in loaded.model.keys if k not in index]
        if missing:
            raise ConfigError(
                f"the surrogate {path} corrects a coarse forecast at {len(missing)} keys the "
                f"objective does not read (e.g. {missing[0]}): build it with outputs = "
                '"responses"'
            )
        coarse_rows = [index[k] for k in loaded.model.keys]
        coarse_config = coarse_built.config
        assert isinstance(coarse_config, OptimizationConfig)
        coarse = SimulatedObjective(
            simulation.objective,
            coarse_built.simulator,
            simulation.executor,
            simulation.run_dir,
            simulation.blocks,
            model,
            keep_simulations=simulation.keep_simulations,
            progress=simulation.progress,
            # Not the model's identity: a rebuilt model reuses the coarse stack's rows.
            context=_digest({
                "plain": simulation.context,
                "coarse": optimization_services.evaluation_context(coarse_config),
            }),
            journal=simulation.journal,
            source="coarse",
            tolerate_failures=True,
            broken_stack=_coarse_label(coarse_config),
        )  # fmt: skip

    def with_coarse(forecasts: Mapping[int, NDArray[np.float64]]) -> Simulator:
        corrected: Simulator = plain_surrogate.with_coarse(forecasts)
        return corrected if properties.identity else parameterized(corrected, properties)

    def to_inputs(
        controls: NDArray[np.float64], reals: NDArray[np.int64]
    ) -> dict[str, NDArray[np.float64]]:
        """Return the model's inputs of columns of controls (what their simulations get)."""
        state = {name: np.ascontiguousarray(controls[part]) for name, part in blocks}
        state.update({n: np.ascontiguousarray(a[:, reals]) for n, a in model.items()})
        return dict(properties.ensemble(state))

    def inside_of(found: LoadedSurrogate) -> InsideCheck:
        def inside(
            controls: NDArray[np.float64],
            reals: NDArray[np.int64],
            forecasts: NDArray[np.float64] | None = None,
        ) -> NDArray[np.bool_]:
            ids = list(range(controls.shape[1]))
            outside = check_members(
                found.domain, found.model, to_inputs(controls, reals), ids, coarse=forecasts
            )
            flagged = set(outside.members)
            return np.array([j not in flagged for j in ids], dtype=bool)

        return inside

    inside = inside_of(loaded)
    refitter = None
    if section.refit:
        # Each refit evaluates under a context of its own identity.
        refitter = _optimization_refitter(
            loaded, trained, simulation, to_inputs, config.optimization.seed,
            lambda found: ActiveSurrogate(
                found.identity, mapped(surrogate_of(found)), inside_of(found),
                _digest({"plain": simulation.context, "surrogate": found.identity}),
            ),
        )  # fmt: skip
        if trained.fit_only_keys:
            # The simulator's rows also return the build's fit-only
            # vectors, journaled apart, so that a refit's plugin can fit on them too.
            simulation.fit_only_keys = list(trained.fit_only_keys)

    assert simulation.run_dir is not None
    return SurrogateObjective(
        surrogate,
        simulation,
        simulation.run_dir,
        identity=loaded.identity,
        inside=inside,
        outside=section.outside,
        check_every=section.check_every,
        optimum_tolerance=section.optimum_tolerance,
        final_ensemble_check=section.final_ensemble_check,
        # The configured simulator, whichever it is (a deck simulator, GEOS, PFLOTRAN, an
        # analytic model, with its wrappers): the final check runs on this stack.
        simulator_name=None if config.simulator is None else config.simulator.name,
        objective_scaling=(
            None
            if config.objective is None
            or not isinstance(config.objective.options.get("obj_scaling"), int | float)
            or isinstance(config.objective.options.get("obj_scaling"), bool)
            else float(config.objective.options["obj_scaling"])
        ),
        on_check_failure=section.on_check_failure,
        tolerances=tolerances,
        kinds=kinds,
        max_evaluations=section.max_evaluations,
        coarse=coarse,
        coarse_rows=coarse_rows,
        with_coarse=None if coarse is None else with_coarse,
        simulate_every=section.simulate_every,
        refitter=refitter,
        refit_rows=section.refit_rows,
        # a checked vector that is zero throughout is judged against
        # the build's runs' scale of it, so its error stays finite.
        reference_scales=reference_scales(
            tuple(k for k in simulation.keys if k in trained_rows),
            trained.outputs[[trained_rows[k] for k in simulation.keys if k in trained_rows]],
        ),
    )


#: The option roles a refit may take from a fitted model: none (numbers, flags) or text.
_REFIT_ROLES = frozenset({"text"})


def refit_options_of(model: object, plugin: str) -> dict[str, object]:
    """Return the options a fitted model hands its refits, checked.

    A model with ``refit_options`` (``core.surrogates.RefitOptions``) gives options of its
    plugin that name nothing; those the plugin declares as files, code, programs, their
    arguments, hosts or mappings (``core.options``), or does not have, are refused.

    Raises
    ------
    ConfigError
        If an option is not the plugin's, or names a file, code, a program, arguments, a host
        or a mapping.
    """
    if not isinstance(model, RefitOptions):
        return {}
    given = dict(model.refit_options())
    roles = option_roles("surrogate_models", plugin)
    unknown = sorted(k for k in given if k not in roles)
    named = []
    for key, value in given.items():
        if key not in roles:
            continue
        role = roles[key]
        if (role is not None and role.kind not in _REFIT_ROLES) or (
            role is None and holds_text(value)
        ):
            named.append(key)
    named.sort()
    if unknown or named:
        raise ConfigError(
            f"the surrogate plugin {plugin!r} hands its refits options it may not: "
            + (f"not its options {unknown}" if unknown else "")
            + ("; " if unknown and named else "")
            + (
                f"options naming files, code, programs, arguments, hosts or mappings {named}"
                if named
                else ""
            )
        )
    return given


def _optimization_refitter(
    loaded: LoadedSurrogate,
    trained: SnapshotSet,
    simulation: SimulatedObjective,
    to_inputs: Callable[[NDArray[np.float64], NDArray[np.int64]], dict[str, NDArray[np.float64]]],
    seed: int,
    activate: Callable[[LoadedSurrogate], ActiveSurrogate],
) -> SurrogateRefitter:
    """Return what an optimization's refits need.

    The model's plugin with its options (file options resolved in its folder, and recorded
    relative to each refit's), its build runs at the objective's keys, and how a refit is
    written to the run directory and loaded.

    Raises
    ------
    ConfigError
        If the model's build runs do not hold the objective's keys.
    """
    manifest = loaded.manifest
    # The options a fitted model hands its refits (``core.surrogates.RefitOptions``), over the
    # configuration's, resolved as they are.
    given = {**manifest.options, **refit_options_of(loaded.model, manifest.plugin)}
    resolved = options_resolved_in(current_options(manifest.plugin, given), loaded.path.parent)
    index = {key: row for row, key in enumerate(trained.keys)}
    missing = [k for k in simulation.keys if k not in index]
    if missing:
        raise ConfigError(
            f"the surrogate {loaded.path} was built on runs without {len(missing)} of the "
            f"objective's keys (e.g. {missing[0]}): it cannot be refitted on the journal's "
            'rows; build it with outputs = "responses"'
        )
    rows = [index[k] for k in simulation.keys]
    base = SnapshotSet(
        layout=trained.layout,
        inputs=trained.inputs,
        keys=tuple(simulation.keys),
        outputs=np.ascontiguousarray(trained.outputs[rows]),
        run_ids=trained.run_ids,
        provenance=trained.provenance,
        # the build's fit-only values go with its runs into every refit,
        # and the journal's simulated rows carry their own (SimulatedObjective.fit_only_keys).
        fit_only_keys=trained.fit_only_keys,
        fit_only_outputs=trained.fit_only_outputs,
    )

    def write(
        folder: Path,
        model: SurrogateModel,
        domain: TrainingDomain,
        snapshots: SnapshotSet,
        stream_state: Mapping[str, object],
    ) -> tuple[Path, str]:
        SurrogateDirectory(folder).save_snapshots(snapshots)
        model_file = folder / MODEL
        stored = write_surrogate(
            model_file,
            plugin=manifest.plugin,
            model=model,
            domain=domain,
            provenance=snapshots.provenance.model_copy(
                update={"plan": "refit", "source": "optimization"}
            ),
            options=options_relative_to(resolved, model_file.parent),
            snapshots=SnapshotReference(path=f"../{SNAPSHOTS}", digest=snapshots.digest()),
            fit=FitRecord(stream_state=dict(stream_state)),  # type: ignore[arg-type]
            # The code fitting the refit, not the original's (whose commit stays in its own).
            apex_commit=code_version()["commit"],
        )
        return stored.path, stored.identity

    return SurrogateRefitter(
        fresh_model=functools.partial(surrogate_models.create, manifest.plugin, **resolved),
        base=base,
        to_inputs=to_inputs,
        write=write,
        activate=lambda path, identity: activate(load_surrogate(path, identity=identity)),
        extent=loaded.domain.extent,
        seed=seed,
    )
