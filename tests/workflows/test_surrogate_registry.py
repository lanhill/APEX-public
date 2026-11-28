"""Versioned surrogates updated from the run store.

A model built from a store's runs is registered as v1; once enough new runs reach the store,
an update builds v2 from all of them, keeps v1's held-out runs held out, records v1's error
on the new runs, and promotes v2 when its gate passes. Nothing is changed in place.
"""

import importlib.util
import json
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import pytest

from apex.core.errors import ConfigError
from apex.core.plugins import simulators, surrogate_models
from apex.services import surrogates
from apex.services.surrogate_registry import register, update
from apex.storage.surrogate_registry import SurrogateRegistry


def _load(name: str) -> ModuleType:
    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"_{name}_registry", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


plan = _load("test_surrogate_store_plan")


@pytest.fixture(autouse=True)
def _registered() -> Iterator[None]:
    simulators.register("test_file_linear")(plan.FileLinear)
    surrogate_models.register("test_store_affine")(plan.cases.Affine)
    try:
        yield
    finally:
        simulators.remove("test_file_linear")
        surrogate_models.remove("test_store_affine")


def test_a_model_is_updated_from_new_runs_and_versions_are_kept(tmp_path: Path) -> None:
    store, _ = plan._filled_store(tmp_path, 40)
    first = surrogates.build(plan._build(tmp_path, store, training=30, held_out=10))
    assert first.summary.passed
    root = tmp_path / "registry"

    v1 = register(first.path, root, "lin")

    assert v1.name == "v1"
    assert v1.model_file.is_file()
    assert update(root, "lin", store).version is None  # nothing new
    plan._filled_store_more(tmp_path, 12)
    few = update(root, "lin", store)
    assert few.new_runs == 12
    assert few.version is None  # under the threshold of 20
    plan._filled_store_more(tmp_path, 10, seed=7)

    result = update(root, "lin", store)

    assert result.new_runs == 22
    assert result.version is not None
    assert result.promoted
    registry = SurrogateRegistry(root, "lin")
    current = registry.current()
    assert current is not None
    assert current.name == "v2"
    assert [v.name for v in registry.versions()] == ["v1", "v2"]
    lineage = json.loads((current.path / "lineage.json").read_text())
    assert lineage["parent"] == "v1"
    assert lineage["runs"] == 62
    assert lineage["added"] == 22
    assert lineage["drift"]["runs"] == 22
    assert lineage["drift"]["relative_rms"] < 1e-6  # v1 is exact on a linear case
    # v1 is untouched: a running workflow naming its model file keeps it.
    assert (v1.path / "model" / "surrogate.json").is_file()
    assert registry.versions()[0].record["status"] == "promoted"


def test_an_unregistered_model_and_an_unpassed_build_are_refused(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="no version"):
        update(tmp_path / "registry", "none", tmp_path / "store")
    with pytest.raises(ConfigError, match="no finished surrogate build"):
        register(tmp_path, tmp_path / "registry", "x")


def test_a_plugin_not_refitted_from_pooled_runs_is_refused() -> None:
    """refits_from_runs = "none" refuses an update (a design's own runs)."""
    from apex.core.surrogates import SurrogateCapabilities
    from apex.services.surrogate_registry import _refuse_unrefittable

    class Designed(plan.cases.Affine):  # type: ignore[name-defined,misc]
        capabilities = SurrogateCapabilities(inputs=frozenset({"state"}), refits_from_runs="none")

    surrogate_models.register("test_designed")(Designed)
    try:
        with pytest.raises(ConfigError, match="not refitted from pooled runs"):
            _refuse_unrefittable("test_designed")
        _refuse_unrefittable("test_store_affine")  # the default: refit
    finally:
        surrogate_models.remove("test_designed")


def test_a_damaged_stored_run_does_not_stop_updates(tmp_path: Path) -> None:
    """The review: a stored run without finite values at the keys counts as failed, not as a
    run the next version must take."""
    import numpy as np

    from apex.storage.run_store import RunStore, StoredRunMeta, input_digest

    store, stack_id = plan._filled_store(tmp_path, 40)
    first = surrogates.build(plan._build(tmp_path, store, training=30, held_out=10))
    root = tmp_path / "registry"
    register(first.path, root, "lin")
    damaged = tmp_path / "damaged" / "MODEL.npy"
    damaged.parent.mkdir()
    np.save(damaged, np.full(len(plan.cases.keys_in_order()), np.nan))
    inputs = {"x": np.full(plan.cases.N_STATE, 0.25)}
    RunStore(store).put(StoredRunMeta(stack_id=stack_id, input_digest=input_digest(inputs),
                                      producer="t", source="prior", case_name="MODEL",
                                      created="now"), inputs, [damaged])  # fmt: skip
    plan._filled_store_more(tmp_path, 21, seed=3)

    result = update(root, "lin", store)

    assert result.promoted
    assert result.new_runs == 21  # the damaged run is no usable run
