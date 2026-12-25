"""History matching with a surrogate: the surrogate's model, checks and refits.

:class:`SurrogateForecasting` is what a run with ``[surrogate]`` holds beyond the plain
loop (``workflows/history_matching.py`` asks it at each forecast):

- the **active model** (the original, or the latest refit) as a
  :class:`~apex.simulation.surrogate.SurrogateSimulator` and the local executor its
  forecasts run on;
- when to **check** (:meth:`checks_at`: iterations ``check_every``, ``2 check_every``,
  ...), with which tolerances (the model's gate, tightened by ``sigma_ratio``), and the
  checks done;
- the **refits** (:meth:`refit`): the checked runs join the snapshot set, the plugin is
  fitted again from the stream ``surrogate`` and gated on the held-out runs plus a share of
  the new ones, and written to ``surrogates/refit_<k>/`` in the run directory with its
  snapshot set, so that a refit is reproducible from the run directory alone;
- the **bounds**: the surrogate evaluations counted against ``max_evaluations``, the
  simulator runs taken, and whether the run switched to the simulator;
- the **cost** (:func:`forecast_timing`, decision 14): the surrogate's and the simulator's
  forecast times, from the run's ``forecast_done`` events, against the build's full runs.

:meth:`state` and :meth:`restore` carry all of it through ``state.json``, so a resume is
bit-identical to an uninterrupted run, across checks and refits: predictions are
deterministic, and refits draw only from the checkpointed stream.
"""

import copy
import logging
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from apex.core.errors import ConfigError, WorkflowError
from apex.core.simulation import Executor, ModelErrorModel, Simulator
from apex.core.surrogates import (
    EarlyStartSurrogate,
    FieldCorrection,
    SurrogateInputs,
    SurrogateModel,
)
from apex.domain.config import SurrogateRunSection
from apex.domain.observations import DataKey
from apex.domain.surrogate import (
    BuildCost,
    CoarseSection,
    DomainExtent,
    FitRecord,
    GateResult,
    GateTolerances,
    QuantityKind,
    SnapshotReference,
    SnapshotSet,
    SurrogateManifest,
    TrainingDomain,
)
from apex.simulation.surrogate import SurrogateSimulator
from apex.storage.surrogate_directory import SNAPSHOTS, SurrogateDirectory, load_snapshots
from apex.storage.surrogate_files import write_surrogate
from apex.workflows.surrogate import fit_and_gate

logger = logging.getLogger(__name__)

#: A refit's folder in the run directory, by the iteration that made it.
REFITS = Path("surrogates")


class SurrogateCheckFailed(WorkflowError):
    """A check of the surrogate against the simulator failed, and the run stops (resumable)."""


@dataclass(frozen=True)
class ActiveModel:
    """A fitted surrogate the run forecasts with.

    Attributes
    ----------
    path
        Its manifest (an original's as configured; a refit's inside the run directory).
    identity
        The SHA-256 of its files.
    manifest
        Its manifest.
    simulator
        The model as a simulator (given properties, not the state).
    """

    path: Path
    identity: str
    manifest: SurrogateManifest
    simulator: SurrogateSimulator

    @property
    def model(self) -> SurrogateModel:
        """The fitted plugin."""
        return self.simulator.fitted()[0]

    @property
    def domain(self) -> TrainingDomain:
        """Its validated domain."""
        return self.simulator.fitted()[1]


def carry_connectivity(fitted: object, model: object) -> None:
    """Give a refit the cells and faces its model was fitted on.

    A plugin with ``uses_connectivity`` keeps the runs' cell graph it was fitted on
    (``fitted_connectivity()``, from its arrays); a refit has no build directory to read it
    from, so it is handed over, and a model on a mesh refits on that mesh.
    """
    if not getattr(model, "uses_connectivity", False):
        return
    given = getattr(fitted, "fitted_connectivity", None)
    use = getattr(model, "use_connectivity", None)
    if not callable(given) or not callable(use):
        return
    found = given()
    if found is not None:
        use(*found)


#: Loads a model's files as an :class:`ActiveModel`, refusing another identity (``None``: any).
ModelLoader = Callable[[Path, str | None], ActiveModel]


class HeldInputs(Protocol):
    """The inputs a surrogate's build held at one value, of which it learnt nothing."""

    def judge(self, prior: NDArray[np.float64]) -> Sequence[str]:
        """Refuse a prior ``(n_state, members)`` that varies one; return what to warn of.

        Raises
        ------
        ConfigError
            Naming the inputs, their values in the build, and what to do.
        """
        ...

    def unknown(self, why: str) -> str:
        """Return the warning that a prior could not be judged, ``why``."""
        ...


def _tally(told: FieldCorrection) -> dict[str, Any]:
    """Return a field's report as plain lists by member, checked: the event's entry.

    Raises
    ------
    ValueError
        If an array is not one number per member, a count is not a whole number or is negative,
        or a value is not finite.
    """
    cells = np.asarray(told.cells)

    def listed(name: str, given: object, *, whole: bool) -> list[Any]:
        values = np.asarray(given)
        if values.ndim != 1 or values.shape != cells.shape:
            raise ValueError(f"{name} has the shape {values.shape}, not one number per member")
        if whole and values.dtype.kind not in "iu":
            raise ValueError(f"{name} must be whole numbers, not {values.dtype}")
        if whole and np.any(values < 0):
            raise ValueError(f"{name} has a negative count")
        if values.dtype.kind not in "iuf":
            raise ValueError(f"{name} must be numbers, not {values.dtype}")
        if not np.all(np.isfinite(values)):
            raise ValueError(f"{name} has a value that is not finite")
        return list((values if whole else values.astype(np.float64)).tolist())

    out: dict[str, Any] = {
        "cells": listed("cells", cells, whole=True),
        "largest": listed("largest", told.largest, whole=False),
    }
    for kind, given in (("counts", told.counts), ("extremes", told.extremes)):
        more = {str(k): listed(str(k), v, whole=kind == "counts") for k, v in given.items()}
        if more:
            out[kind] = dict(sorted(more.items()))
    return out


class SurrogateForecasting:
    """A run's surrogate: its active model, checks, refits and bounds.

    Parameters
    ----------
    section
        ``[surrogate]``.
    original
        The configured model.
    executor
        Where the surrogate's forecasts run (local: serial, or process with ``workers``).
    tolerances
        The checks' (and refits') gate: the model's own, tightened by ``sigma_ratio``.
    variances
        ``(n_model_keys,)``, the observation errors' variances at the model's keys, for a
        refit's gate (``None``: relative errors, as the model was gated).
    kinds
        The kinds of quantity the model's gate used, for a refit's.
    loader
        Loads a model's files (a refit's, or the original's on resume).
    plugin
        Creates a fresh, unfitted instance of the model's plugin with its options.
    stored_options
        The plugin's options as a refit's manifest in a given folder records them (options
        naming files relative to that folder); ``None``: the original's manifest's as they are
        (right only for a refit as deep below the run as the original's model; tests).
    snapshots
        Returns the snapshot set the original was fitted and gated on (digest-checked);
        ``None`` when the model records none (refits refused at validation then).
    cost
        What the original's build's full runs cost (``None``: unknown), for the run's
        timing report.
    coarse
        A coarse-corrected model's coarse stack: takes a member's state, as the
        run's simulator does, and runs on the run's executor before each surrogate forecast.
    stored_coarse
        The coarse stack as a refit's manifest in a given folder records it.
    apex_commit
        The commit of the code running the run, recorded in its refits' manifests: a refit is
        fitted by this code, not the original's (``None``: unknown).
    refit_refused
        Why the run could not resume with ``on_check_failure = "refit"`` (none: it can), so
        that a failed check never proposes it then.
    notes
        What a plan says of the model's inputs against the run's (composition's warnings).
    held_inputs
        The inputs the model's build held at one value, which judge the run's prior
        (:class:`HeldInputs`). ``None``: it held none, or nothing is asked of the model.
    """

    def __init__(
        self,
        section: SurrogateRunSection,
        *,
        original: ActiveModel,
        executor: Executor,
        tolerances: GateTolerances,
        variances: NDArray[np.float64] | None,
        kinds: Mapping[str, QuantityKind],
        loader: ModelLoader,
        plugin: Callable[[], SurrogateModel],
        snapshots: Callable[[], SnapshotSet] | None,
        cost: BuildCost | None = None,
        stored_options: Callable[[Path], dict[str, object]] | None = None,
        coarse: Simulator | None = None,
        stored_coarse: Callable[[Path], CoarseSection] | None = None,
        model_error: ModelErrorModel | None = None,
        step_dates: Mapping[int, str] | None = None,
        apex_commit: str | None = None,
        refit_refused: Sequence[str],
        notes: Sequence[str] = (),
        held_inputs: HeldInputs | None = None,
    ) -> None:
        self.section = section
        self.notes = tuple(notes)
        self.held_inputs = held_inputs
        self.refit_refused = tuple(refit_refused)
        self.apex_commit = apex_commit
        # the run's model-error model, computed on the surrogate's
        # block states for the members it forecasts (the deck's report dates by step).
        self.model_error = model_error
        self.step_dates = None if step_dates is None else dict(step_dates)
        # Whether the deck's report dates were checked by a deck run before the first
        # forecast (checkpointed: a resume does not check again). Attempted once: should
        # that run fail, every deck run's model-error simulator still checks them.
        self.dates_verified = model_error is None
        self.original = original
        self.active = original
        self.executor = executor
        self.tolerances = tolerances
        self.variances = variances
        self.kinds = dict(kinds)
        self.loader = loader
        self.plugin = plugin
        self.stored_options = stored_options
        self.snapshots = snapshots
        #: The active model's runs' fit-only keys, by its identity (revision 9): read once per
        #: active model, never at every check, and set from a refit's own snapshot set.
        self._fit_only: tuple[str, tuple[DataKey, ...]] | None = None
        self.cost = cost
        self.coarse = coarse
        self.stored_coarse = stored_coarse
        # Loop state, checkpointed (state.json "surrogate").
        self.refits: list[dict[str, Any]] = []
        self.checks: list[dict[str, Any]] = []
        # Accepted iterates forecast again after a change of source: {iteration, accepted,
        # source}; cross validation compares only iterates from the latest one on.
        self.rescores: list[dict[str, Any]] = []
        self.evaluations = 0
        self.simulator_runs = 0
        # Member forecasts outside the domain the surrogate gave anyway (outside =
        # "surrogate"): a member counts at every forecast it is outside in (trials, repeats).
        self.extrapolated = 0
        # Members dropped because their own inputs were refused (MemberRefusal): {iteration,
        # label, member_id, reason}, one per forecast it happened in.
        self.refused: list[dict[str, Any]] = []
        # What the model's own limits changed in the fields its data were computed from
        # (LimitedFields), over the member forecasts: {field: {member_forecasts, corrected,
        # cells, largest}}; empty without limits.
        self.field_corrections: dict[str, dict[str, Any]] = {}
        # A coarse-corrected model's coarse runs: simulator runs of their own.
        self.coarse_runs = 0
        # An early-start model's early runs: each member simulated up to
        # the model's early date before it is predicted; simulator runs of their own.
        self.early_runs = 0
        self.switched_at: int | None = None

    # ------------------------------------------------------------------ decisions

    @property
    def early_until(self) -> str | None:
        """The report date members are simulated up to for an early-start model, else ``None``."""
        model = self.original.model
        return model.early_until if isinstance(model, EarlyStartSurrogate) else None

    @property
    def extent(self) -> DomainExtent:
        """The original domain's shape beyond its box, kept by refits."""
        return self.original.domain.extent

    def forget_refusals(self, iteration: int, label: str) -> None:
        """Drop the refusals of a forecast made again (a refit's, or the simulator's)."""
        self.refused = [
            r for r in self.refused if (r["iteration"], r["label"]) != (iteration, label)
        ]

    def checks_at(self, iteration: int) -> bool:
        """Whether the forecast of ``iteration`` is checked (iterations k >= 1, k % every == 0)."""
        every = self.section.check_every
        return every > 0 and iteration >= 1 and iteration % every == 0

    def check_count(self, available: int) -> int:
        """Members checked among ``available`` forecast by the surrogate."""
        wanted = self.section.check_members
        return available if wanted == "all" else min(int(wanted), available)

    def charge(self, n: int, iteration: int) -> None:
        """Count ``n`` surrogate evaluations against ``max_evaluations``.

        Raises
        ------
        WorkflowError
            If they would exceed the bound: the run stops at its last checkpoint.
        """
        limit = self.section.max_evaluations
        if self.evaluations + n > limit:
            logger.error(
                "surrogate evaluations exhausted",
                extra={"event": "surrogate_budget_exhausted", "iteration": iteration,
                       "evaluations": self.evaluations, "asked": n, "max_evaluations": limit},
            )  # fmt: skip
            raise WorkflowError(
                f"iteration {iteration}: {n} more surrogate evaluations would exceed "
                f"[surrogate] max_evaluations = {limit} ({self.evaluations} made); the run "
                "stops at its last checkpoint"
            )
        self.evaluations += n

    # ------------------------------------------------------------------ refits

    def _base(self) -> tuple[SnapshotSet, list[int]]:
        """Return the snapshot set of the active model and its held-out run ids."""
        if not self.refits:
            if self.snapshots is None:
                raise WorkflowError("the surrogate records no snapshot set: it cannot be refitted")
            base = self.snapshots()
        else:
            path = self.active.path.parent.parent / SNAPSHOTS
            base = load_snapshots(path)
            if base.digest() != self.refits[-1]["snapshots"]:
                raise WorkflowError(f"{path} is not the snapshot set the run recorded")
        gate = self.active.manifest.gate
        if gate is None:
            raise WorkflowError("the surrogate records no gate: it cannot be refitted")
        if self.active.manifest.validation is not None:
            # Validated by folds: every run of its build trained it,
            # and its gate's runs are all of them (out of fold); none is held out of a refit,
            # which is gated on its share of the new runs only.
            return base, []
        return base, list(gate.held_out)

    def fit_only_keys(self) -> tuple[DataKey, ...]:
        """Return the active model's runs' fit-only keys, or none.

        A check that may refit also asks the simulator for them, so that the refit's plugin
        fits on them for the checked runs as it did for the build's. Read once per active
        model (cached by its identity; a refit sets them from its own snapshot set). A
        snapshot set that cannot be read gives none, with a warning: the check itself never
        needs them, and a refit that does reads the set again and says why it cannot.
        """
        identity = self.active.identity
        if self._fit_only is not None and self._fit_only[0] == identity:
            return self._fit_only[1]
        keys: tuple[DataKey, ...] = ()
        try:
            base, _ = self._base()
            keys = base.fit_only_keys
        except (WorkflowError, ConfigError, OSError, ValueError) as error:
            logger.warning(
                "surrogate fit-only keys unread",
                extra={"event": "surrogate_fit_only_unread", "error": str(error)},
            )
        self._fit_only = (identity, keys)
        return keys

    def refit(
        self,
        iteration: int,
        inputs: Mapping[str, NDArray[np.float64]],
        outputs: NDArray[np.float64],
        member_ids: Sequence[int],
        rng: np.random.Generator,
        run_path: Path,
        coarse_outputs: NDArray[np.float64] | None = None,
        fit_only_outputs: NDArray[np.float64] | None = None,
    ) -> GateResult:
        """Refit with the checked runs added; make the refit the active model if it passes.

        Parameters
        ----------
        inputs
            ``{variable: (size, n)}``: the checked members' properties (the model's inputs).
        outputs
            ``(n_model_keys, n)``: their simulator runs at the model's keys.
        member_ids
            ``(n,)``, the members (recorded; the runs get new ids in the snapshot set).
        rng
            The run's stream ``surrogate``: the split of the new runs, then the fit.
        coarse_outputs
            ``(n_model_keys, n)``: their coarse stack's runs, for a coarse-corrected model.
        fit_only_outputs
            ``(n_fit_only, n)``: their runs at :meth:`fit_only_keys` (revision 9); without
            them the refit's runs carry no fit-only values (logged).

        Returns the refit's gate. The refit is written whether or not it passes.

        Raises
        ------
        WorkflowError
            If the refit's gate fails (the run stops), or the snapshots cannot be read.
        """
        base, held = self._base()
        n = outputs.shape[1]
        if (base.coarse_outputs is None) != (coarse_outputs is None):
            raise WorkflowError(
                "a coarse-corrected surrogate is refitted with the checked members' coarse "
                "runs, and only such a surrogate"
            )
        carried_keys: tuple[DataKey, ...] = ()
        carried = None
        if base.fit_only_keys and base.fit_only_outputs is not None:
            if fit_only_outputs is not None and np.shape(fit_only_outputs) == (
                len(base.fit_only_keys),
                n,
            ):
                carried_keys = base.fit_only_keys
                carried = np.concatenate([base.fit_only_outputs, fit_only_outputs], axis=1)
            else:
                logger.info(
                    "surrogate refit without fit-only values",
                    extra={"event": "surrogate_refit_without_fit_only", "iteration": iteration},
                )
        order = rng.permutation(n)
        n_held = 0 if n < 2 else min(n - 1, max(1, round(self.section.refit_held_out * n)))
        # Past the calibration runs' ids too (none without them: the ids of before).
        first = max((*base.run_ids, *base.calibration_ids)) + 1
        new_ids = tuple(first + j for j in range(n))
        combined = SnapshotSet(
            layout=base.layout,
            inputs={
                name: np.concatenate([base.inputs[name], np.asarray(inputs[name])], axis=1)
                for name in base.layout.names
            },
            keys=base.keys,
            outputs=np.concatenate([base.outputs, outputs], axis=1),
            run_ids=(*base.run_ids, *new_ids),
            provenance=base.provenance,
            failed=base.failed,
            coarse_outputs=None
            if base.coarse_outputs is None or coarse_outputs is None
            else np.concatenate([base.coarse_outputs, coarse_outputs], axis=1),
            # The build's coarse-only members ([design] coarse_only) stay with the refit.
            coarse_only_inputs=base.coarse_only_inputs,
            coarse_only_outputs=base.coarse_only_outputs,
            # And its calibration runs ([design] calibration): still never trained on, so
            # the refit's spread is calibrated on the same runs, out of sample.
            calibration_inputs=base.calibration_inputs,
            calibration_outputs=base.calibration_outputs,
            calibration_ids=base.calibration_ids,
            # Revision 9: the build's fit-only values and the checked runs', all or none.
            fit_only_keys=carried_keys,
            fit_only_outputs=carried,
        )
        held_ids = set(held) | {new_ids[int(j)] for j in order[:n_held]}
        if not held_ids:
            # A model validated by folds holds no run out of a refit, and one checked member
            # gives none to hold out: there would be nothing to gate the refit on.
            raise WorkflowError(
                f"iteration {iteration}: the surrogate was validated by folds and only {n} "
                "checked member(s) came back: a refit needs at least 2 to hold one out of "
                "its fit and gate it (raise [surrogate] check_members)"
            )
        held_positions = [p for p, r in enumerate(combined.run_ids) if r in held_ids]
        train_positions = [p for p, r in enumerate(combined.run_ids) if r not in held_ids]
        manifest = self.active.manifest
        model = self.plugin()
        carry_connectivity(self.active.model, model)
        try:
            fitted = fit_and_gate(
                model, combined.columns(train_positions), combined.columns(held_positions), rng,
                tolerances=self.tolerances, variances=self.variances, kinds=self.kinds,
                extent=self.extent, failed=list(combined.failed),
            )  # fmt: skip
        except (TypeError, ValueError, ArithmeticError, LookupError) as error:
            raise WorkflowError(
                f"iteration {iteration}: the surrogate {manifest.plugin!r} cannot be refitted: "
                f"{type(error).__name__}: {error}"
            ) from error
        folder = run_path / REFITS / f"refit_{iteration}"
        SurrogateDirectory(folder).save_snapshots(combined)
        provenance = combined.provenance.model_copy(
            update={"plan": "refit", "source": f"history matching, iteration {iteration}"}
        )
        model_file = folder / "model" / "surrogate.json"
        stored = write_surrogate(
            model_file,
            plugin=manifest.plugin,
            model=fitted.model,
            domain=fitted.domain,
            provenance=provenance,
            options=(
                manifest.options
                if self.stored_options is None
                else self.stored_options(model_file.parent)
            ),
            gate=fitted.gate,
            snapshots=SnapshotReference(path=f"../{SNAPSHOTS}", digest=combined.digest()),
            fit=FitRecord(stream_state=fitted.stream_state),
            apex_commit=self.apex_commit,
            coarse=(
                manifest.coarse
                if self.stored_coarse is None
                else self.stored_coarse(model_file.parent)
            ),
        )
        SurrogateDirectory(folder).write_json(
            "runs.json",
            {"iteration": iteration,
             "runs": {str(r): int(m) for r, m in zip(new_ids, member_ids, strict=True)}},
        )  # fmt: skip
        logger.info(
            "surrogate refitted",
            extra={"event": "surrogate_refit", "iteration": iteration,
                   "identity": stored.identity, "passed": fitted.gate.passed,
                   "runs": n, "held_out": n_held, "failures": fitted.gate.failures()},
        )  # fmt: skip
        if not fitted.gate.passed:
            raise WorkflowError(
                f"iteration {iteration}: the refitted surrogate fails its gate ("
                + "; ".join(fitted.gate.failures())
                + f"); it is in {folder}, the run stops at its last checkpoint"
            )
        self.refits.append({
            "iteration": iteration, "path": str(folder.relative_to(run_path) / "model" /
                                                 "surrogate.json"),
            "identity": stored.identity, "snapshots": combined.digest(),
        })  # fmt: skip
        self.active = self.loader(stored.path, stored.identity)
        self._fit_only = (stored.identity, combined.fit_only_keys)
        return fitted.gate

    def record_corrections(
        self,
        inputs: Callable[[], SurrogateInputs],
        keys: Sequence[DataKey],
        iteration: int,
        label: str,
    ) -> None:
        """Add up what the model's limits changed in a forecast's fields, if it has any.

        A report only: nothing of the forecast depends on it, no random number is drawn, and
        a failure is a warning. ``inputs``: gives the members' inputs, asked only when the
        model limits a field.
        """
        began = time.monotonic()
        try:
            if not self.active.simulator.limited_fields(keys)[0]:
                return
            found = self.active.simulator.field_corrections(inputs(), keys)
            # All of it before anything is added: a report refused in part adds nothing.
            counted = {str(name): _tally(c) for name, c in sorted(found.items())}
        except Exception as error:  # noqa: BLE001 - a plugin's report must not stop the run
            logger.warning(
                "the surrogate's field corrections could not be told: the forecast stands, and "
                "the summary's totals leave it out",
                extra={"event": "surrogate_field_corrections_failed", "iteration": iteration,
                       "label": label, "reason": f"{type(error).__name__}: {error}"},
            )  # fmt: skip
            return
        for name, told in counted.items():
            total = self.field_corrections.setdefault(
                name, {"member_forecasts": 0, "corrected": 0, "cells": 0, "largest": 0.0}
            )
            members = len(told["cells"])
            total["member_forecasts"] += members
            total["corrected"] += sum(n > 0 for n in told["cells"])
            total["cells"] += sum(told["cells"])
            total["largest"] = max([total["largest"], *told["largest"]])
            # Only what the model tells: another's totals, and its state's bytes, are as before.
            for key, each in told.get("counts", {}).items():
                sums = total.setdefault("counts", {}).setdefault(
                    key, {"values": 0, "members": 0, "member_forecasts": 0}
                )
                sums["values"] += sum(each)
                sums["members"] += sum(n > 0 for n in each)
                sums["member_forecasts"] += members
            for key, each in told.get("extremes", {}).items():
                if each:
                    most = total.setdefault("extremes", {})
                    most[key] = max([most.get(key, each[0]), *each])
        if counted:
            logger.info(
                "the surrogate's limits on its fields",
                extra={"event": "surrogate_field_corrections", "iteration": iteration,
                       "label": label, "seconds": time.monotonic() - began, "fields": counted},
            )  # fmt: skip

    # ------------------------------------------------------------------ checkpoints

    def _corrections(self) -> dict[str, dict[str, Any]]:
        return copy.deepcopy(self.field_corrections)

    def corrections_report(self, keys: Sequence[DataKey]) -> dict[str, Any]:
        """Return the corrections' totals for ``summary.json``, and what they leave out.

        ``field_corrections_uncounted``: the member forecasts not in the totals (a report that
        failed, or forecasts made before runs recorded any), when the model limits fields that
        ``keys`` are computed from. Every surrogate forecast adds its members to
        ``evaluations`` just before its corrections are recorded, and a checkpoint holds both.
        """
        try:
            names = self.active.simulator.limited_fields(keys)[0]
            unlimited = self.evaluations  # nothing to count: nothing left out
        except Exception as error:  # noqa: BLE001 - a plugin's report must not stop the run
            logger.warning(
                "whether the surrogate limits its fields could not be told",
                extra={"event": "surrogate_field_corrections_failed",
                       "reason": f"{type(error).__name__}: {error}"},
            )  # fmt: skip
            names, unlimited = list(self.field_corrections), 0
        counted = min(
            (int(self.field_corrections.get(n, {}).get("member_forecasts", 0)) for n in names),
            default=unlimited,
        )
        uncounted = self.evaluations - counted
        return {
            **({"field_corrections": self._corrections()} if self.field_corrections else {}),
            **({"field_corrections_uncounted": uncounted} if uncounted > 0 else {}),
        }

    def state(self) -> dict[str, Any]:
        """Return the loop state for ``state.json`` (JSON values)."""
        return {
            "original": {"path": str(self.original.path), "identity": self.original.identity},
            "active": self.active.identity,
            "refits": [dict(r) for r in self.refits],
            "checks": [dict(c) for c in self.checks],
            "rescores": [dict(r) for r in self.rescores],
            "evaluations": self.evaluations,
            "simulator_runs": self.simulator_runs,
            # Absent unless outside = "surrogate": other runs keep their state's bytes.
            **({"extrapolated": self.extrapolated} if self.section.outside == "surrogate" else {}),
            # Absent when none: other runs keep their state's bytes.
            **({"refused": [dict(r) for r in self.refused]} if self.refused else {}),
            # Absent without limits: other runs keep their state's bytes.
            **({"field_corrections": self._corrections()} if self.field_corrections else {}),
            "switched_at": self.switched_at,
            **({"coarse_runs": self.coarse_runs} if self.coarse is not None else {}),
            **({"early_runs": self.early_runs} if self.early_until is not None else {}),
            # Absent without model error: such runs keep their state's bytes.
            **({"dates_checked": self.dates_verified} if self.model_error is not None else {}),
        }

    def restore(self, saved: Mapping[str, Any] | None, run_path: Path) -> None:
        """Continue from :meth:`state`, loading the active model with its recorded identity.

        Raises
        ------
        WorkflowError
            If the run was started without ``[surrogate]``.
        ConfigError
            If a model file's identity differs from the one the run recorded.
        """
        if saved is None:
            raise WorkflowError(
                "the run was started without [surrogate]; it cannot be resumed with it"
            )
        recorded = str(saved["original"]["identity"])
        if recorded != self.original.identity:
            raise ConfigError(
                f"the surrogate {self.original.path} has identity "
                f"{self.original.identity[:12]}..., not the {recorded[:12]}... the run was "
                "started with: the model file changed; resume refuses it"
            )
        self.refits = [dict(r) for r in saved.get("refits", [])]
        self.checks = [dict(c) for c in saved.get("checks", [])]
        self.rescores = [dict(r) for r in saved.get("rescores", [])]
        self.evaluations = int(saved.get("evaluations", 0))
        self.simulator_runs = int(saved.get("simulator_runs", 0))
        self.extrapolated = int(saved.get("extrapolated", 0))
        self.refused = [dict(r) for r in saved.get("refused", [])]
        self.field_corrections = {
            str(k): copy.deepcopy(v) for k, v in saved.get("field_corrections", {}).items()
        }
        self.coarse_runs = int(saved.get("coarse_runs", 0))
        self.early_runs = int(saved.get("early_runs", 0))
        if self.model_error is not None:
            self.dates_verified = bool(saved.get("dates_checked", False))
        switched = saved.get("switched_at")
        self.switched_at = None if switched is None else int(switched)
        if self.refits:
            latest = self.refits[-1]
            self.active = self.loader(run_path / str(latest["path"]), str(latest["identity"]))
        else:
            self.active = self.original

    def describe(self) -> dict[str, Any]:
        """Return the run's surrogate facts for ``summary.json`` (without the posterior)."""
        return {
            "model": str(self.original.path),
            "plugin": self.original.manifest.plugin,
            "identity": self.original.identity,
            "active_identity": self.active.identity,
            "refits": [dict(r) for r in self.refits],
            "checks": [dict(c) for c in self.checks],
            "rescores": [dict(r) for r in self.rescores],
            "evaluations": self.evaluations,
            "max_evaluations": self.section.max_evaluations,
            "switched_to_simulator_at": self.switched_at,
            "tolerances": self.tolerances.model_dump(mode="json"),
            **({"coarse_runs": self.coarse_runs} if self.coarse is not None else {}),
            **({"early_until": self.early_until, "early_runs": self.early_runs}
               if self.early_until is not None else {}),
        }  # fmt: skip


#: The ``forecast_done`` label of the surrogate's forecasts; every other one is the simulator's.
SURROGATE_LABEL = "surrogate"

#: The end of the ``forecast_done`` labels of a coarse-corrected model's coarse runs.
COARSE_LABEL = "(coarse)"

#: The end of the ``forecast_done`` labels of an early-start model's early runs.
EARLY_LABEL = "(early)"


def _side(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Sum one source's forecasts: wall seconds, members, and worker-seconds if known."""
    members = sum(int(r.get("n_ok", 0)) + int(r.get("n_failed", 0)) for r in records)
    seconds = sum(float(r.get("seconds", 0.0)) for r in records)
    # Worker-seconds: a forecast's wall time times the members it ran at once. Per member,
    # comparable with one full run's own time (the build's), however many ran beside it.
    known = all(isinstance(r.get("workers"), int) for r in records)
    worker_seconds = (
        sum(float(r.get("seconds", 0.0)) * int(r["workers"]) for r in records) if known else None
    )
    return {
        "forecasts": len(records),
        "members": members,
        "seconds": seconds,
        "seconds_per_member": seconds / members if members else None,
        "worker_seconds": worker_seconds,
        "worker_seconds_per_member": (
            worker_seconds / members if members and worker_seconds is not None else None
        ),
    }


def forecast_timing(events: Iterable[Mapping[str, Any]], cost: BuildCost | None) -> dict[str, Any]:
    """Return a surrogate run's forecast times against the full model's (decision 14).

    Parameters
    ----------
    events
        The run's structured events (``events.jsonl``, every session of it): the
        ``forecast_done`` ones are used, ``label = "surrogate"`` for the surrogate's,
        labels ending ``(coarse)`` for a coarse-corrected model's coarse runs and
        ``(early)`` for an early-start model's early runs,
        every other label the simulator's (checks, members outside the domain, the
        posterior's forecast, a switch to the simulator).
    cost
        The build's full runs (``None``: unknown, and no speed-up is given).

    Returns
    -------
    dict
        ``surrogate``, ``simulator``, ``coarse`` and ``early`` (the coarse or early runs,
        part of each prediction's cost): forecasts, members, wall ``seconds`` and per member,
        ``worker_seconds`` (wall times members at once) and per member; ``full_model``: the
        build's cost; ``speedup``: the full model's mean run time over the surrogate's
        worker-seconds per member (with its coarse run's, for a coarse-corrected model);
        ``simulator_equivalent_worker_seconds``: what the surrogate's members would have
        taken as full runs (the build's mean each), against ``run_worker_seconds`` (the
        surrogate's, the coarse runs' and the simulator's), the build's ``total_seconds`` a
        one-off cost beside them. Times are measured, not part of
        the run's results (never checkpointed).
    """
    done = [e for e in events if e.get("event") == "forecast_done"]
    surrogate = _side([e for e in done if e.get("label") == SURROGATE_LABEL])
    coarse = _side([e for e in done if str(e.get("label", "")).endswith(COARSE_LABEL)])
    early = _side([e for e in done if str(e.get("label", "")).endswith(EARLY_LABEL)])
    simulator = _side([
        e for e in done
        if e.get("label") != SURROGATE_LABEL
        and not str(e.get("label", "")).endswith((COARSE_LABEL, EARLY_LABEL))
    ])  # fmt: skip
    per_member = surrogate["worker_seconds_per_member"]
    for companion in (coarse, early):
        if per_member is not None and companion["members"]:
            # Each prediction costs its coarse or early run too.
            each = companion["worker_seconds_per_member"]
            per_member = None if each is None else per_member + each
    mean = None if cost is None else cost.mean_seconds
    both = (
        surrogate["worker_seconds"], simulator["worker_seconds"], coarse["worker_seconds"],
        early["worker_seconds"],
    )  # fmt: skip
    return {
        "surrogate": surrogate,
        "simulator": simulator,
        "coarse": coarse,
        "early": early,
        "full_model": None if cost is None else cost.model_dump(mode="json"),
        "speedup": mean / per_member if mean is not None and per_member else None,
        "simulator_equivalent_worker_seconds": (
            None if mean is None else surrogate["members"] * mean
        ),
        "run_seconds": (
            surrogate["seconds"] + simulator["seconds"] + coarse["seconds"] + early["seconds"]
        ),
        "run_worker_seconds": None if None in both else float(sum(both)),
    }


def model_keys_rows(model_keys: Sequence[DataKey], keys: Sequence[DataKey]) -> list[int]:
    """Return the row of each of ``model_keys`` in ``keys`` (all must be there)."""
    index = {key: row for row, key in enumerate(keys)}
    return [index[key] for key in model_keys]
