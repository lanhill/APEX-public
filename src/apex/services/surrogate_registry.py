"""Versioned surrogates updated from new runs.

:func:`register` takes a finished build in as a model's first version. :func:`update` builds
the next version from the run store (``[design] plan = "store"``: every run of the model's
stack the store holds, old and new), gates it as a build is gated, and promotes it only if it
passes; it records the old model's error on the new runs (drift) and each version's lineage.
An update runs no simulator.
"""

import json
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import ValidationError

from apex.core.errors import ConfigError
from apex.domain.run_store import input_digest
from apex.domain.surrogate import DesignSection, SurrogateConfig
from apex.storage.locks import exclusive
from apex.storage.surrogate_directory import load_snapshots
from apex.storage.surrogate_registry import SurrogateRegistry, Version

#: Updates wait for this many new runs unless forced (the user, 2026-11-28).
MIN_NEW_RUNS = 20


@dataclass(frozen=True)
class UpdateResult:
    """What :func:`update` did.

    Attributes
    ----------
    new_runs
        Runs of the model's stack in the store that its current version did not use.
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


def register(build_dir: Path, root: Path, name: str) -> Version:
    """Register a finished, passed build as the model's first version.

    Raises
    ------
    ConfigError
        If the build is not finished or did not pass, or the model has versions already.
    """
    summary_path = Path(build_dir) / "summary.json"
    if not summary_path.is_file() or not (Path(build_dir) / "model" / "surrogate.json").is_file():
        raise ConfigError(f"{build_dir} is no finished surrogate build")
    from apex.domain.surrogate import SurrogateBuildSummary

    summary = SurrogateBuildSummary.model_validate_json(summary_path.read_text())
    if not summary.passed:
        raise ConfigError(f"{build_dir} did not pass its gate: it is not registered")
    _refuse_unrefittable(
        SurrogateConfig.model_validate_json(
            (Path(build_dir) / "config.json").read_text()
        ).surrogate.model
    )
    registry = SurrogateRegistry(root, name)
    with registry.locked(), exclusive(Path(build_dir), "surrogate register"):
        if registry.versions():
            raise ConfigError(f"{name} has versions already: update it instead")
        digests = _digests(Path(build_dir))
        lineage = {"parent": None, "runs": len(digests), "added": len(digests),
                   "passed": True, "digests": digests, "source": str(build_dir)}  # fmt: skip
        return registry.add(Path(build_dir), lineage, promote=True)


def _next_config(
    current: SurrogateConfig, store_dir: Path, usable: int, out: Path, calibration: int = 0
) -> SurrogateConfig:
    """Return the next version's build: the current one's, from the store's ``usable`` runs.

    The held-out share is the current version's; ``calibration`` runs (the current design's
    count, or its automatic one) are left out of the training runs. Validated, so a design
    too small for the build is refused with the build's own message.
    """
    design = current.design
    if design.validation == "folds":
        held = 0
        training = usable - calibration
    else:
        share = design.held_out / max(design.held_out + design.training, 1)
        held = max(1, round(share * (usable - calibration)))
        training = usable - held - calibration
    document = json.loads(design.model_dump_json())
    document.update({
        "plan": "store", "store_dir": str(store_dir), "ensemble_file": None, "run_dir": None,
        "box": {}, "options": {}, "iterations": "all", "coarse_only": 0,
        "training": training, "held_out": held,
    })  # fmt: skip
    try:
        updated = DesignSection.model_validate(document)
    except ValidationError as error:
        raise ConfigError(
            f"the store's {usable} runs cannot make the next version's design: {error}"
        ) from error
    return current.model_copy(update={
        "design": updated,
        "surrogate": current.surrogate.model_copy(update={"output_dir": out}),
    })  # fmt: skip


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
    ``store``), its held-out share and calibration runs the current version's; runs are
    ranked by a keyed hash of their input digests, so new runs join the held-out ones in
    proportion (a run near the cut may change role as the store grows). A version that fails
    its gate is kept, marked failed; ``current`` stays.

    Raises
    ------
    ConfigError
        If the model has no version yet, or its build cannot read the store.
    """
    from apex.services.surrogates import (
        _build_case,
        _store_columns,
        build_config,
        calibration_count,
        store_digests,
    )

    registry = SurrogateRegistry(root, name)
    with registry.locked():
        current = registry.current()
        if current is None:
            raise ConfigError(f"{name} has no version: register a build first")
        config = SurrogateConfig.model_validate_json((current.path / "config.json").read_text())
        _refuse_unrefittable(config.surrogate.model)
        lineage = json.loads((current.path / "lineage.json").read_text())
        used = set(lineage.get("digests") or _digests(current.path))
        # The runs a build can use: of the stack, with the case's inputs, giving every key.
        probe = config.model_copy(update={"design": config.design.model_copy(update={
            "plan": "store", "store_dir": Path(store_dir), "ensemble_file": None,
            "run_dir": None, "box": {}, "options": {}, "iterations": "all", "coarse_only": 0,
        })})  # fmt: skip
        case = _build_case(probe)
        _, _, finite = _store_columns(Path(store_dir), case)
        digests = store_digests(Path(store_dir), case)
        usable = [d for d, ok in zip(digests, finite, strict=True) if ok]
        new = {d for d in usable if d not in used}
        if len(new) < min_new_runs and not force:
            return UpdateResult(len(new), None, False)
        calibration = calibration_count(probe, case).runs
        out = registry.folder / f".build-{uuid.uuid4().hex}"
        try:
            following = _next_config(config, Path(store_dir), len(usable), out, calibration)
            result = build_config(following, own_logging=own_logging)
            passed = bool(result.summary.passed)
            built = _digests(out)
            try:
                drift: dict[str, Any] = _drift(current, out, new)
            except Exception as error:  # noqa: BLE001 (a diagnostic: the version stands)
                drift = {"error": repr(error)}
            record = {
                "parent": current.name, "runs": len(built), "added": len(set(built) - used),
                "passed": passed, "digests": sorted(built), "store": str(store_dir),
                "drift": drift,
            }  # fmt: skip
            version = registry.add(out, record, promote=passed)
        finally:
            shutil.rmtree(out, ignore_errors=True)
        return UpdateResult(len(new), version, passed)
