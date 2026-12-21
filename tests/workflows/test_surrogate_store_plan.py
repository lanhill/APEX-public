"""A surrogate built from a run store's runs (``[design] plan = "store"``).

Runs recorded by the recorder on a file-writing linear simulator are read back at the keys
from their stored files: the build runs no simulator, and its snapshots are the runs' exact
values.
"""

import importlib.util
from collections.abc import Iterator, Sequence
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from numpy.typing import NDArray

from apex.core.errors import ConfigError
from apex.core.plugins import simulators, surrogate_models
from apex.core.simulation import MemberInput
from apex.domain.observations import DataKey
from apex.execution.local import SerialExecutor
from apex.services import composition, surrogates
from apex.services.run_store import recording, stack_identity
from apex.simulation.analytic import LinearModel
from apex.storage.run_store import RunStore
from apex.storage.surrogate_directory import load_snapshots


def _load_cases() -> ModuleType:
    path = Path(__file__).with_name("surrogate_cases.py")
    spec = importlib.util.spec_from_file_location("_surrogate_cases_store", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cases = _load_cases()


class FileLinear(LinearModel):
    """The linear case's ``G x``, written to and read from the member's folder."""

    needs_work_dir = True

    def version(self) -> str:
        return "file-linear 1"

    def simulate(self, member: MemberInput) -> Path:
        assert member.work_dir is not None
        member.work_dir.mkdir(parents=True, exist_ok=True)
        keys = [DataKey(t, d) for t, d in cases.keys_in_order()]
        np.save(member.work_dir / "MODEL.npy", LinearModel.run(self, member, keys))
        return member.work_dir / "MODEL"

    def read(self, case: Path, keys: Sequence[DataKey]) -> NDArray[np.float64]:
        order = [DataKey(t, d) for t, d in cases.keys_in_order()]
        values = np.load(case.with_suffix(".npy"))
        return np.array([values[order.index(k)] for k in keys])

    def clean(self, case: Path) -> None:
        pass

    def stored_files(self, case: Path) -> list[Path]:
        return [case.with_suffix(".npy")]

    def run(self, member: MemberInput, keys: Sequence[DataKey]) -> NDArray[np.float64]:
        return self.read(self.simulate(member), keys)


@pytest.fixture(autouse=True)
def _registered() -> Iterator[None]:
    simulators.register("test_file_linear")(FileLinear)
    surrogate_models.register("test_store_affine")(cases.Affine)
    try:
        yield
    finally:
        simulators.remove("test_file_linear")
        surrogate_models.remove("test_store_affine")


def _filled_store(folder: Path, n: int) -> tuple[Path, str]:
    config = composition.load_config(
        cases.write_case(folder / "case", simulator="test_file_linear")
    )
    deck = composition.forecast_stack(config, checks=False).simulator
    store = RunStore(folder / "store")
    recorder = recording(config, deck, store, producer="test", source="prior")
    rng = np.random.default_rng(5)
    members = [
        MemberInput(k, {"x": rng.uniform(-6.0, 6.0, cases.N_STATE)}, folder / "work" / str(k))
        for k in range(n)
    ]
    keys = [DataKey(t, d) for t, d in cases.keys_in_order()]
    SerialExecutor(retries=0).run_all(recorder, members, keys)
    return folder / "store", stack_identity(config, deck).stack_id


def _build(folder: Path, store: Path, training: int = 30, held_out: int = 10) -> Path:
    path = folder / "case" / "build.toml"
    path.write_text(f"""
[surrogate]
name = "from_store"
model = "test_store_affine"
seed = 7

[case]
config_file = "hm.toml"

[design]
plan = "store"
store_dir = "{store}"
training = {training}
held_out = {held_out}
""")
    return path


def test_a_build_from_the_store_runs_no_simulator_and_keeps_the_runs_values(
    tmp_path: Path,
) -> None:
    store, stack_id = _filled_store(tmp_path, 45)
    assert len(list(RunStore(store).iter(stack_id))) == 45

    result = surrogates.build(_build(tmp_path, store))

    assert result.summary.passed
    assert result.summary.simulator_runs == 0
    snapshots = load_snapshots(result.path / "snapshots.npz")
    forward = cases.forward_matrix()
    np.testing.assert_allclose(snapshots.outputs, forward @ snapshots.inputs["x"], rtol=1e-12)
    assert snapshots.n_runs == 40  # the training and the held-out runs


def test_a_store_with_too_few_runs_of_the_stack_is_refused(tmp_path: Path) -> None:
    store, _ = _filled_store(tmp_path, 12)
    with pytest.raises(ConfigError, match="12 columns, fewer than the 10 held-out and 30"):
        surrogates.build(_build(tmp_path, store))


def test_a_store_without_runs_of_the_stack_is_refused(tmp_path: Path) -> None:
    cases.write_case(tmp_path / "case", simulator="test_file_linear")
    with pytest.raises(ConfigError, match="holds no run of the case's stack"):
        surrogates.build(_build(tmp_path, tmp_path / "empty_store"))


def test_a_relative_store_is_the_configurations_and_a_grown_store_is_another_build(
    tmp_path: Path,
) -> None:
    """The second review: store_dir is resolved like every *_dir, and a build is named by
    the runs the store holds, so a resume over a grown store is refused, never mixed."""
    from apex.services.identity import surrogate_build_id

    store, _ = _filled_store(tmp_path, 41)
    path = _build(tmp_path, Path("../store"))
    config = surrogates.load_surrogate_config(path)
    assert config.design.store_dir == store.resolve()
    before = surrogate_build_id(config)
    surrogates.build(path)
    _filled_store_more(tmp_path, 3)
    assert surrogate_build_id(config) != before
    with pytest.raises(ConfigError, match="design"):
        surrogates.build(path)


def _stack_of(folder: Path) -> str:
    config = composition.load_config(folder / "case" / "hm.toml")
    deck = composition.forecast_stack(config, checks=False).simulator
    return stack_identity(config, deck).stack_id


def _filled_store_more(folder: Path, n: int, seed: int = 99) -> None:
    config = composition.load_config(folder / "case" / "hm.toml")
    deck = composition.forecast_stack(config, checks=False).simulator
    recorder = recording(config, deck, RunStore(folder / "store"), producer="t", source="prior")
    rng = np.random.default_rng(seed)
    members = [MemberInput(100 * seed + k, {"x": rng.uniform(-6.0, 6.0, cases.N_STATE)},
                           folder / f"work_more_{seed}" / str(k)) for k in range(n)]  # fmt: skip
    keys = [DataKey(t, d) for t, d in cases.keys_in_order()]
    SerialExecutor(retries=0).run_all(recorder, members, keys)


def test_old_designs_keep_their_bytes() -> None:
    """The second review: an absent store_dir must not enter old builds' fingerprints."""
    from apex.domain.surrogate import DesignSection

    assert "store_dir" not in DesignSection(training=5, held_out=2).model_dump_json()


def test_early_stopped_and_foreign_runs_are_left_out(tmp_path: Path) -> None:
    """The second review: a run stopped early, or one of another case on the same stack
    (other inputs), is no snapshot of this case."""
    from apex.storage.run_store import StoredRunMeta, input_digest

    store, stack_id = _filled_store(tmp_path, 40)
    sample = next(RunStore(store).iter(stack_id))
    files = sorted((sample.path / "files").iterdir())
    for inputs, stop_at in (({"x": np.full(cases.N_STATE, 9.0)}, "2"),
                            ({"x": np.ones(cases.N_STATE + 1)}, None)):  # fmt: skip
        meta = StoredRunMeta(stack_id=stack_id, input_digest=input_digest(inputs, stop_at),
                             producer="t", source="prior", stop_at=stop_at,
                             case_name="MODEL", created="now")  # fmt: skip
        RunStore(store).put(meta, inputs, files)
    assert len(list(RunStore(store).iter(stack_id))) == 42

    result = surrogates.build(_build(tmp_path, store))

    assert result.summary.passed
    snapshots = load_snapshots(result.path / "snapshots.npz")
    assert not np.any(snapshots.inputs["x"] == 9.0)


def test_unrelated_runs_in_the_store_leave_a_finished_build_as_it_is(tmp_path: Path) -> None:
    """The third review: runs the build does not read (stopped early, another case's) must
    not change its fingerprint: building again finds the finished build."""
    from apex.storage.run_store import StoredRunMeta, input_digest

    store, stack_id = _filled_store(tmp_path, 41)
    path = _build(tmp_path, store)
    first = surrogates.build(path)
    sample = next(RunStore(store).iter(stack_id))
    files = sorted((sample.path / "files").iterdir())
    early = {"x": np.full(cases.N_STATE, 3.0)}
    RunStore(store).put(StoredRunMeta(stack_id=stack_id, input_digest=input_digest(early, "2"),
                                      producer="t", source="prior", stop_at="2",
                                      case_name="MODEL", created="now"), early, files)  # fmt: skip
    again = surrogates.build(path)
    assert again.path == first.path
    assert again.summary.passed
