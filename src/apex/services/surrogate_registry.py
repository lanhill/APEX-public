"""Versioned surrogates updated from new runs.

:func:`register` takes a finished build in as a model's first version. :func:`update` builds
the next version from the run store (``[design] plan = "store"``: every run of the model's
stack the store holds, old and new), gates it as a build is gated, and promotes it only if it
passes; it records the old model's error on the new runs (drift) and each version's lineage.
An update runs no simulator.
"""

import hashlib
import json
import logging
import shutil
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pydantic import ValidationError

from apex.core.errors import ConfigError
from apex.domain.run_store import input_digest
from apex.domain.surrogate import DesignSection, SurrogateConfig
from apex.storage.locks import exclusive
from apex.storage.surrogate_directory import SurrogateDirectory, load_snapshots
from apex.storage.surrogate_files import read_surrogate
from apex.storage.surrogate_registry import SurrogateRegistry, Version

#: Updates wait for this many new runs unless forced (the user, 2026-11-28).
MIN_NEW_RUNS = 20

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class UpdateResult:
    """What :func:`update` did.

    Attributes
    ----------
    new_runs
        Usable runs of the model's stack in the store that have no role yet: its current
        version neither used them nor knows them from an earlier one.
    version
        The version built, or ``None`` when there were too few new runs.
    promoted
        Whether it passed its gate and is now current.
    """

    new_runs: int
    version: Version | None
    promoted: bool


def _digests(build_dir: Path) -> list[str]:
    """Return the input digests of a build's runs (its snapshots' inputs, column by column)."""
    snapshots = load_snapshots(build_dir / "snapshots.npz")
    names = list(snapshots.inputs)
    n = snapshots.n_runs
    return [input_digest({k: snapshots.inputs[k][:, j] for k in names}) for j in range(n)]


#: The roles a run can have in a version, as ``lineage.json`` records them.
ROLES: tuple[str, ...] = ("held_out", "calibration", "training")


def _roles(build_dir: Path) -> dict[str, list[str]]:
    """Return a build's runs by role, as input digests (``snapshots.npz``, ``design.npz``)."""
    snapshots = load_snapshots(build_dir / "snapshots.npz")
    design = SurrogateDirectory(build_dir).load_design()
    if design is None:
        raise ConfigError(f"{build_dir} holds no design: its held-out runs are unknown")
    held = set(design.held_out_ids)
    runs = list(zip(snapshots.run_ids, _digests(build_dir), strict=True))
    calibrated = snapshots.calibration_inputs or {}
    training = dict.fromkeys(d for i, d in runs if i not in held)
    calibration = dict.fromkeys(input_digest({k: v[:, j] for k, v in calibrated.items()})
                                for j in range(len(snapshots.calibration_ids)))  # fmt: skip
    # Equal inputs drawn twice are one run in a store: the role that learned from it first.
    return {
        "held_out": list(dict.fromkeys(d for i, d in runs if i in held
                                       and d not in training and d not in calibration)),
        "calibration": [d for d in calibration if d not in training],
        "training": list(training),
    }  # fmt: skip


def _known_rounded(
    roles: Mapping[str, Sequence[str]],
    digests: Sequence[str],
    inputs: Mapping[str, NDArray[np.float64]],
) -> dict[str, list[str]]:
    """Return ``roles`` with the store's runs a build read from a run directory's float32.

    A run directory keeps its intermediate iterates in float32 (``[output]
    intermediate_iterates``), so a version built from one (plan ``run``) knows those members by
    the digest of their rounded inputs, and the store the same simulations by that of the
    exact ones: ``digests``, with ``inputs`` ``{var: (size, n)}``. These take the same role.
    The rounded state is the rounded inputs: plan ``store``, and so an update, refuses a case
    with ``[[parameterizations]]``, whose inputs are not its state.
    """
    out = {role: list(roles[role]) for role in ROLES}
    role_of = {d: role for role in ROLES for d in roles[role]}
    for j, digest in enumerate(digests):
        if digest in role_of:
            continue
        with np.errstate(over="ignore"):  # beyond float32's range: matches nothing
            rounded = input_digest({k: v[:, j].astype(np.float32) for k, v in inputs.items()})
        if rounded in role_of:
            out[role_of[rounded]].append(digest)
    return out


def _share(design: DesignSection) -> float:
    """Return the share of a design's runs it holds out (0 when validated by folds)."""
    if design.validation == "folds":
        return 0.0
    return design.held_out / max(design.held_out + design.training, 1)


def _divide(
    roles: Mapping[str, Sequence[str]], usable: Sequence[str], held_out: int, calibration: int,
    seed: int,
) -> dict[str, list[str]]:  # fmt: skip
    """Return every run's role in the next version: the old runs keep theirs.

    Only the runs without one are divided, in the order of a keyed hash of their digests: first
    as many held-out ones as bring the total to ``held_out``, then the calibration runs missing
    from ``calibration``, then training. So a run a version trained on is never one its
    successors are gated on. ``roles`` may name runs no longer in the store: they keep their
    role (they may come back) and do not count.
    """
    known = {d for role in ROLES for d in roles[role]}
    new = sorted((d for d in usable if d not in known),
                 key=lambda d: hashlib.sha256(f"{seed}:{d}".encode()).hexdigest())  # fmt: skip
    here = set(usable)
    cut_held = max(0, held_out - sum(d in here for d in roles["held_out"]))
    cut_calibration = cut_held + max(0, calibration - sum(d in here for d in roles["calibration"]))
    return {
        "held_out": [*roles["held_out"], *new[:cut_held]],
        "calibration": [*roles["calibration"], *new[cut_held:cut_calibration]],
        "training": [*roles["training"], *new[cut_calibration:]],
    }


def _config(build_dir: Path) -> SurrogateConfig:
    """Return a build's configuration."""
    return SurrogateConfig.model_validate_json((build_dir / "config.json").read_text())


def register(build_dir: Path, root: Path, name: str) -> Version:
    """Register a finished, passed build as the model's first version.

    Raises
    ------
    ConfigError
        If the build is not finished or did not pass, its summary is not its model's, or the
        model has versions already.
    """
    summary_path = Path(build_dir) / "summary.json"
    if not summary_path.is_file() or not (Path(build_dir) / "model" / "surrogate.json").is_file():
        raise ConfigError(f"{build_dir} is no finished surrogate build")
    from apex.domain.surrogate import SurrogateBuildSummary

    registry = SurrogateRegistry(root, name)
    with registry.locked(), exclusive(Path(build_dir), "surrogate register"):
        # Read under the lock. A refit killed after writing its model leaves the last build's
        # summary, whose verdict is another model's.
        directory = SurrogateDirectory(Path(build_dir))
        again = f"run apex surrogate build --resume {build_dir} first"
        if not directory.read_state().get("complete"):
            raise ConfigError(f"{build_dir} is not complete: {again}")
        summary = SurrogateBuildSummary.model_validate_json(summary_path.read_text())
        stored = read_surrogate(directory.model).identity
        if summary.identity is not None and summary.identity != stored:
            raise ConfigError(f"{build_dir}'s summary is another model's: {again}")
        if not summary.passed:
            raise ConfigError(f"{build_dir} did not pass its gate: it is not registered")
        _refuse_unrefittable(_config(Path(build_dir)).surrogate.model)
        if registry.versions():
            raise ConfigError(f"{name} has versions already: update it instead")
        digests = _digests(Path(build_dir))
        lineage = {"parent": None, "runs": len(digests), "added": len(digests),
                   "passed": True, "digests": digests, "source": str(build_dir),
                   "roles": _roles(Path(build_dir)),
                   "held_out_share": _share(_config(Path(build_dir)).design)}  # fmt: skip
        return registry.add(Path(build_dir), lineage, promote=True)


#: What makes a design one of plan ``store``: the other plans' own inputs cleared.
_STORE_PLAN: dict[str, object] = {
    "plan": "store", "ensemble_file": None, "run_dir": None, "snapshots_file": None,
    "runs_file": None, "box": {}, "options": {}, "iterations": "all", "coarse_only": 0,
}  # fmt: skip


def _next_config(
    current: SurrogateConfig,
    store_dir: Path,
    runs: Sequence[str],
    out: Path,
    roles: Mapping[str, Sequence[str]],
    calibration: int = 0,
    share: float | None = None,
) -> tuple[SurrogateConfig, dict[str, list[str]]]:
    """Return the next version's build from the store's ``runs`` (digests), and their roles.

    The current build's configuration with every run's role fixed (:func:`_divide`). The
    held-out share is ``share`` (the first version's; ``None``: the current one's), as near as
    the old runs' roles allow; ``calibration`` runs (the current design's count, or its
    automatic one) calibrate, and old calibration runs beyond them are not used at all.
    Exactly ``runs`` are named, whatever the store holds later. Validated, so a design too small
    for the build is refused with the build's own message.
    """
    design = current.design
    usable = len(runs)
    here = set(runs)
    wanted = 0
    if design.validation != "folds":
        share = _share(design) if share is None else share
        # Old calibration runs beyond the count asked for are used for nothing.
        left_out = max(calibration, sum(d in here for d in roles["calibration"]))
        wanted = max(1, round(share * (usable - left_out)))
    following = _divide(roles, runs, wanted, calibration, current.surrogate.seed)
    held_out = [d for d in following["held_out"] if d in here]
    calibrating = [d for d in following["calibration"] if d in here]
    if len(calibrating) > calibration:
        logger.info(
            "%d of the store's calibration runs are left unused: the next version takes %d "
            "(they neither train nor are held out)", len(calibrating) - calibration, calibration,
        )  # fmt: skip
        calibrating = calibrating[:calibration]
    trained = [d for d in following["training"] if d in here]
    held, training = len(held_out), len(trained)
    if held and not training:
        raise ConfigError(f"the store's {usable} runs leave none to train the next version on")
    document = json.loads(design.model_dump_json())
    document.update({
        **_STORE_PLAN, "store_dir": str(store_dir),
        "training": training, "held_out": held,
        "held_out_digests": held_out, "training_digests": trained,
        "calibration_digests": calibrating,
    })  # fmt: skip
    try:
        updated = DesignSection.model_validate(document)
    except ValidationError as error:
        raise ConfigError(
            f"the store's {usable} runs cannot make the next version's design: {error}"
        ) from error
    config = current.model_copy(update={
        "design": updated,
        "surrogate": current.surrogate.model_copy(update={"output_dir": out}),
    })  # fmt: skip
    return config, following


def _keeping_options(config: SurrogateConfig, model_file: Path) -> SurrogateConfig:
    """Return ``config`` with the current model's ``version_options`` it does not give.

    A configuration holds the options as given; one of them left out takes its default, which
    may have changed since the current version was built (``core.surrogates.RefitOptions``).
    """
    from apex.core.plugins import surrogate_models
    from apex.services.surrogates import load_surrogate, refit_options_of

    options = config.surrogate.options
    named = getattr(surrogate_models.factory(config.surrogate.model), "version_options", ())
    names = set(named) - set(options)
    if not names:
        return config  # without loading: an update may replace a model that no longer loads
    model = load_surrogate(model_file).model
    kept = {k: v for k, v in refit_options_of(model, config.surrogate.model).items()
            if k in names}  # fmt: skip
    if not kept:
        return config
    logger.info("the next version keeps the current model's options %s", kept)
    return config.model_copy(update={
        "surrogate": config.surrogate.model_copy(update={"options": {**options, **kept}})
    })  # fmt: skip


def _check_roles(build_dir: Path, design: DesignSection) -> None:
    """Refuse a build whose runs do not have the roles ``design`` names.

    It cannot be while the build reads the runs it is given; a version is only worth its gate
    if it is so, so it is checked on the build's own files before the registry takes it.
    """
    built = _roles(build_dir)
    named = {"held_out": design.held_out_digests, "training": design.training_digests,
             "calibration": design.calibration_digests}  # fmt: skip
    for role, digests in named.items():
        if set(built[role]) != set(digests or ()):
            raise ConfigError(f"the build's {role} runs are not those its design names")


def _drift(current: Version, new_build: Path, new: set[str]) -> dict[str, Any]:
    """Return the current version's error on the new runs: relative RMS per key and overall."""
    from apex.services.surrogates import load_surrogate

    snapshots = load_snapshots(new_build / "snapshots.npz")
    names = list(snapshots.inputs)
    columns = [j for j in range(snapshots.n_runs)
               if input_digest({k: snapshots.inputs[k][:, j] for k in names}) in new]  # fmt: skip
    if not columns:
        return {"runs": 0}
    loaded = load_surrogate(current.model_file)
    inputs = {k: np.ascontiguousarray(snapshots.inputs[k][:, columns]) for k in names}
    predicted = loaded.model.predict(inputs, snapshots.keys)
    actual = snapshots.outputs[:, columns]
    spread = np.std(snapshots.outputs, axis=-1)
    level = np.maximum(np.abs(np.mean(snapshots.outputs, axis=-1)), 1.0)
    # Keys that do not vary over the runs (a rate under control) carry no relative error.
    varying = spread > 1e-12 * level
    if not np.any(varying):
        return {"runs": len(columns), "relative_rms": None, "note": "no key varies"}
    relative = (predicted - actual)[varying] / spread[varying, None]
    return {"runs": len(columns), "keys": int(np.count_nonzero(varying)),
            "relative_rms": float(np.sqrt(np.mean(relative**2)))}  # fmt: skip


def _refuse_unrefittable(plugin: str) -> None:
    """Refuse a model whose plugin declares ``refits_from_runs = "none"``."""
    from apex.core.plugins import surrogate_models
    from apex.core.surrogates import capabilities_of

    declared = capabilities_of(surrogate_models.factory(plugin)).refits_from_runs
    if declared == "none":
        raise ConfigError(
            f"the surrogate {plugin!r} is not refitted from pooled runs (refits_from_runs = "
            '"none"): build a new model instead'
        )


def update(
    root: Path,
    name: str,
    store_dir: Path,
    *,
    min_new_runs: int = MIN_NEW_RUNS,
    force: bool = False,
    own_logging: bool = True,
) -> UpdateResult:
    """Build the model's next version from the run store; promote it if it passes its gate.

    Its runs are the runs of the model's stack the store holds that give every key (plan
    ``store``), its held-out share the first version's and its number of calibration runs the
    current one's. Every run keeps its role (training, held-out, calibration) from version to
    version; only the new ones are divided, by a keyed hash of their input digests
    (:func:`_divide`; ``lineage.json``'s ``roles``). The runs and their roles are fixed from
    one reading of the store: runs it receives meanwhile are the next update's. A version that
    fails its gate is kept, marked failed; ``current`` stays, and the next update divides from
    its roles again.

    Raises
    ------
    ConfigError
        If the model has no version yet, or its build cannot read the store.
    """
    from apex.services.surrogates import (
        _build_case,
        build_config,
        calibration_count,
        store_table,
    )

    registry = SurrogateRegistry(root, name)
    with registry.locked():
        current = registry.current()
        if current is None:
            raise ConfigError(f"{name} has no version: register a build first")
        config = SurrogateConfig.model_validate_json((current.path / "config.json").read_text())
        _refuse_unrefittable(config.surrogate.model)
        lineage = json.loads((current.path / "lineage.json").read_text())
        # Versions made before the roles were recorded: from their own files.
        roles = lineage.get("roles") or _roles(current.path)
        # The runs a build can use: of the stack, with the case's inputs, giving every key.
        probe = config.model_copy(update={"design": config.design.model_copy(update={
            **_STORE_PLAN, "store_dir": Path(store_dir),
            "held_out_digests": None, "training_digests": None, "calibration_digests": (),
        })})  # fmt: skip
        case = _build_case(probe)
        digests, inputs, _, finite = store_table(Path(store_dir), case)
        roles = _known_rounded(roles, digests, inputs)
        del inputs  # large for field cases, and the build reads its own
        used = {d for role in ROLES for d in roles[role]}
        share = lineage.get("held_out_share")  # absent before 2026-12-16: the design's
        if share is None:
            share = _share(config.design)
        usable = [d for d, ok in zip(digests, finite, strict=True) if ok]
        new = {d for d in usable if d not in used}
        if len(new) < min_new_runs and not force:
            return UpdateResult(len(new), None, False)
        calibration = calibration_count(probe, case, len(usable)).runs
        config = _keeping_options(config, current.model_file)
        out = registry.folder / f".build-{uuid.uuid4().hex}"
        try:
            following, divided = _next_config(config, Path(store_dir), usable, out, roles,
                                              calibration, share)  # fmt: skip
            result = build_config(following, own_logging=own_logging)
            passed = bool(result.summary.passed)
            built = _digests(out)
            _check_roles(out, following.design)
            try:
                drift: dict[str, Any] = _drift(current, out, new)
            except Exception as error:  # noqa: BLE001 (a diagnostic: the version stands)
                drift = {"error": repr(error)}
            record = {
                "parent": current.name, "runs": len(built), "added": len(set(built) - used),
                "passed": passed, "digests": sorted(built), "store": str(store_dir),
                "drift": drift, "roles": divided, "held_out_share": share,
            }  # fmt: skip
            version = registry.add(out, record, promote=passed)
        finally:
            shutil.rmtree(out, ignore_errors=True)
        return UpdateResult(len(new), version, passed)
