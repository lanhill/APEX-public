"""``[collect]`` in a history match: runs kept in the store, models updated.

A run with ``[collect] store`` keeps every successful simulator run in the run store; a model
built from the store and registered is updated by a later run naming it, once enough new runs
reached the store; ``[collect]`` changes neither the run's results nor its identity.
"""

import importlib.util
import json
import os
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import pytest
from typer.testing import CliRunner

from apex.cli.main import app
from apex.core.plugins import simulators, surrogate_models
from apex.services import composition, surrogates
from apex.services.identity import run_id
from apex.services.surrogate_registry import register
from apex.storage.run_store import RunStore
from apex.storage.surrogate_registry import SurrogateRegistry


def _load(name: str) -> ModuleType:
    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"_{name}_collect", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


plan = _load("test_surrogate_store_plan")
cases = plan.cases


@pytest.fixture(autouse=True)
def _registered() -> Iterator[None]:
    simulators.register("test_file_linear")(plan.FileLinear)
    surrogate_models.register("test_store_affine")(cases.Affine)
    try:
        yield
    finally:
        simulators.remove("test_file_linear")
        surrogate_models.remove("test_store_affine")


def _run(folder: Path, name: str, collect: str, members: int = 30) -> Path:
    config: Path = cases.write_case(folder, simulator="test_file_linear", members=members,
                              name=name, method=cases.ESMDA, extra=collect)  # fmt: skip
    cwd = Path.cwd()
    os.chdir(folder)
    try:
        result = CliRunner().invoke(app, ["run", str(config), "--max-steps", "1"])
    finally:
        os.chdir(cwd)
    assert result.exit_code == 0, result.output
    return config


def test_a_run_keeps_its_runs_and_updates_the_models_it_names(tmp_path: Path) -> None:
    case = tmp_path / "case"
    store, registry = tmp_path / "store", tmp_path / "registry"
    first = _run(case, "hm", f'[collect]\nstore = "{store}"\n', members=45)
    config = composition.load_config(first)
    deck = composition.forecast_stack(config, checks=False).simulator
    from apex.services.run_store import stack_identity

    stack = stack_identity(config, deck).stack_id
    kept = list(RunStore(store).iter(stack))
    assert len(kept) >= 45  # the prior forecast and the first step's
    assert {r.meta.producer for r in kept} == {"history_match"}

    build = surrogates.build(plan._build(tmp_path, store, training=30, held_out=10))
    assert build.summary.passed
    register(build.path, registry, "lin")

    second = _run(case, "second", f'[collect]\nstore = "{store}"\nregistry = "{registry}"\n'
                                   'models = ["lin"]\nmin_new_runs = 20\n')  # fmt: skip

    current = SurrogateRegistry(registry, "lin").current()
    assert current is not None
    assert current.name == "v2"
    lineage = json.loads((current.path / "lineage.json").read_text())
    assert lineage["added"] >= 20
    # [collect] is part of the run's identity: the service never takes a plain run for a
    # collecting one, or the other way round (the review).
    plain = composition.load_config(second).model_copy(update={"collect": None})
    assert run_id(composition.load_config(second)) != run_id(plain)
    # The store and registry count by their paths, not their contents: a run's id does not
    # change with the runs and versions it adds (the re-review).
    before = run_id(composition.load_config(second))
    (registry / "lin" / "extra.txt").write_text("a later version")
    assert run_id(composition.load_config(second)) == before
    # A plain run's snapshot does not name [collect] (older frozen copies refuse the key).
    assert '"collect"' not in composition.snapshot_text(plain)


def test_models_need_a_store_and_a_registry(tmp_path: Path) -> None:
    from apex.core.errors import ConfigError

    config = cases.write_case(tmp_path, simulator="test_file_linear",
                              extra='[collect]\nmodels = ["lin"]\n')  # fmt: skip
    with pytest.raises(ConfigError, match="need a store and a registry"):
        composition.load_config(config)


def test_a_relative_store_is_the_configurations(tmp_path: Path) -> None:
    config = cases.write_case(tmp_path / "case", simulator="test_file_linear",
                              extra='[collect]\nstore = "../store"\n')  # fmt: skip
    loaded = composition.load_config(config)
    assert loaded.collect is not None
    assert loaded.collect.store == (tmp_path / "store").resolve()
