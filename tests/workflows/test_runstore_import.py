"""``apex runstore import``: a run's kept member runs stored for reuse.

A history-matching run of a file-writing linear simulator keeps its members' files; the
import stores the finished ones under the case's stack, leaves out failed and unfinished
ones, finds the members' states again when the run stopped before its checkpoint, and is
refused while the run is live.
"""

import importlib.util
import os
from collections.abc import Iterator, Sequence
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from numpy.typing import NDArray
from typer.testing import CliRunner

from apex.cli.main import app
from apex.core.plugins import simulators
from apex.core.simulation import MemberInput
from apex.domain.observations import DataKey
from apex.services import composition
from apex.services.run_store import import_run, stack_identity
from apex.simulation.analytic import LinearModel
from apex.storage.locks import DirectoryLocked, exclusive
from apex.storage.run_store import RunStore, input_digest


def _load_cases() -> ModuleType:
    path = Path(__file__).with_name("surrogate_cases.py")
    spec = importlib.util.spec_from_file_location("_surrogate_cases_import", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cases = _load_cases()
KEYS = [DataKey(t, d) for t, d in cases.keys_in_order()]


class FileLinear(LinearModel):
    """The linear case's ``G x``, written to the member's folder and read back from it."""

    needs_work_dir = True

    def version(self) -> str:
        return "file-linear 1"

    def simulate(self, member: MemberInput) -> Path:
        assert member.work_dir is not None
        member.work_dir.mkdir(parents=True, exist_ok=True)
        np.save(member.work_dir / "MODEL.npy", LinearModel.run(self, member, KEYS))
        return member.work_dir / "MODEL"

    def read(self, case: Path, keys: Sequence[DataKey]) -> NDArray[np.float64]:
        values = np.load(case.with_suffix(".npy"))
        return np.array([values[KEYS.index(k)] for k in keys])

    def clean(self, case: Path) -> None:
        pass

    def stored_files(self, case: Path) -> list[Path]:
        found = case.with_suffix(".npy")
        return [found] if found.is_file() else []

    def run(self, member: MemberInput, keys: Sequence[DataKey]) -> NDArray[np.float64]:
        return self.read(self.simulate(member), keys)


@pytest.fixture(autouse=True)
def _registered() -> Iterator[None]:
    simulators.register("test_import_linear")(FileLinear)
    try:
        yield
    finally:
        simulators.remove("test_import_linear")


def _run(folder: Path, members: int = 12) -> tuple[Path, Path]:
    config = cases.write_case(
        folder, simulator="test_import_linear", members=members, method=cases.ESMDA
    )
    # Every member's folder: the default keeps only the latest forecast's.
    config.write_text(config.read_text() + '\n[output]\nkeep_simulations = "all"\n')
    cwd = Path.cwd()
    os.chdir(folder)
    try:
        result = CliRunner().invoke(app, ["run", str(config), "--max-steps", "1"])
    finally:
        os.chdir(cwd)
    assert result.exit_code == 0, result.output
    [run_dir] = [p.parent for p in folder.rglob("config.json") if "simulations" not in p.parts]
    return config, run_dir


def test_a_runs_finished_members_are_stored_and_the_failed_left_out(tmp_path: Path) -> None:
    config_path, run_dir = _run(tmp_path / "case")
    members = run_dir / "simulations" / "iter_0"
    (members / "member_2" / "APEX_FAILED").write_text("diverged")
    (members / "member_5" / "MODEL.npy").unlink()  # killed before it wrote its results
    (members / "member_7" / "MODEL.attempt1.PRT").write_text("first attempt failed")
    (members / "member_9" / "MODEL.PRT").write_text("Report step 40\n")  # killed mid-run
    (members / "member_10" / "MODEL.PRT").write_text("...\nEnd of simulation\n")
    store = RunStore(tmp_path / "store")

    result = import_run(run_dir, store)

    assert sorted(result.stored) == [m for m in range(12) if m not in (2, 5, 9)]
    assert result.skipped == {
        2: "marked failed",
        5: "no summary files",
        9: "its PRT does not end normally",
    }
    config = composition.load_config(config_path)
    deck = composition.forecast_stack(config, checks=False).simulator
    assert isinstance(deck, FileLinear)
    assert result.stack_id == stack_identity(config, deck).stack_id
    prior = composition.draw_prior(composition.build_run(config, surrogate=False))
    for member in result.stored:
        stored = store.get(result.stack_id, input_digest({"x": prior[:, member]}))
        assert stored is not None
        np.testing.assert_array_equal(stored.inputs()["x"], prior[:, member])
        np.testing.assert_array_equal(deck.read(stored.case, KEYS),
                                      cases.forward_matrix() @ prior[:, member])  # fmt: skip
        assert stored.meta.attempts == (2 if member == 7 else 1)
        assert stored.meta.source == "prior"

    again = import_run(run_dir, store)
    assert again.stored == ()
    assert sorted(again.present) == sorted(result.stored)


def test_a_run_stopped_before_its_checkpoint_draws_its_prior_again(tmp_path: Path) -> None:
    _, run_dir = _run(tmp_path / "case")
    checkpoint = run_dir / "checkpoints" / "iter_0.npz"
    with np.load(checkpoint) as arrays:
        saved = np.asarray(arrays["x"] if "x" in arrays.files else arrays["state"])
    checkpoint.unlink()
    store = RunStore(tmp_path / "store")

    result = import_run(run_dir, store)

    assert len(result.stored) == 12
    for member in range(12):
        column = saved[:, member] if saved.ndim == 2 else saved[member]
        assert store.has(result.stack_id, input_digest({"x": column}))


def test_a_live_run_is_refused(tmp_path: Path) -> None:
    _, run_dir = _run(tmp_path / "case")
    with exclusive(run_dir), pytest.raises(DirectoryLocked):
        import_run(run_dir, RunStore(tmp_path / "store"))


def test_the_command_reports_what_it_stored(tmp_path: Path) -> None:
    _, run_dir = _run(tmp_path / "case", members=4)
    result = CliRunner().invoke(
        app, ["runstore", "import", str(run_dir), "--store", str(tmp_path / "store")]
    )
    assert result.exit_code == 0, result.output
    assert "4 stored, 0 already held, 0 left out" in result.output


def test_a_run_whose_inputs_changed_since_is_refused(tmp_path: Path) -> None:
    """The review: runs made on other inputs must not be filed under the case as it is now."""
    from apex.core.errors import ConfigError

    _, run_dir = _run(tmp_path / "case")
    forward = tmp_path / "case" / "forward.npz"
    np.savez(forward, matrix=2.0 * cases.forward_matrix())
    with pytest.raises(ConfigError, match="inputs changed since the run"):
        import_run(run_dir, RunStore(tmp_path / "store"))


def test_runs_are_filed_under_the_version_that_made_them(tmp_path: Path) -> None:
    """The review: the run's recorded version names the stack, not today's program; a
    member whose PRT names another version is left out."""
    import json

    _, run_dir = _run(tmp_path / "case", members=4)
    provenance = run_dir / "provenance.json"
    record = json.loads(provenance.read_text())
    record["start"]["simulator"]["version"] = "file-linear 0"  # the program has moved on
    provenance.write_text(json.dumps(record))
    member = run_dir / "simulations" / "iter_0" / "member_1"
    (member / "MODEL.PRT").write_text("Flow Version     =  9999.99\nEnd of simulation\n")

    result = import_run(run_dir, RunStore(tmp_path / "store"))

    config = composition.load_config(tmp_path / "case" / "hm.toml")
    deck = composition.forecast_stack(config, checks=False).simulator
    assert result.stack_id == stack_identity(config, deck, version="file-linear 0").stack_id
    assert result.stack_id != stack_identity(config, deck).stack_id
    assert sorted(result.stored) == [0, 2, 3]
    assert "names Flow 9999.99" in result.skipped[1]


def test_a_run_resumed_on_another_version_is_refused(tmp_path: Path) -> None:
    """The re-review: a resume on another program leaves members of two versions."""
    import json

    from apex.core.errors import ConfigError

    _, run_dir = _run(tmp_path / "case", members=4)
    provenance = run_dir / "provenance.json"
    record = json.loads(provenance.read_text())
    record["resumes"] = [{"simulator": {"version": "file-linear 2"},
                          "inputs": record["start"]["inputs"]}]  # fmt: skip
    provenance.write_text(json.dumps(record))
    with pytest.raises(ConfigError, match="different program versions"):
        import_run(run_dir, RunStore(tmp_path / "store"))


def test_bad_ensemble_files_are_refused_in_one_line(tmp_path: Path) -> None:
    from apex.core.errors import ConfigError

    _, run_dir = _run(tmp_path / "case", members=4)
    store = RunStore(tmp_path / "store")
    bad = tmp_path / "bad.npz"
    bad.write_bytes(b"not a zip")
    with pytest.raises(ConfigError, match="cannot be read"):
        import_run(run_dir, store, ensemble_file=bad)
    renamed = tmp_path / "renamed.npz"
    with renamed.open("wb") as handle:
        np.save(handle, np.zeros((3, 4)))
    with pytest.raises(ConfigError, match="one array per state variable"):
        import_run(run_dir, store, ensemble_file=renamed)
    shaped = tmp_path / "shaped.npz"
    np.savez(shaped, x=np.zeros((2, 4)))
    with pytest.raises(ConfigError, match="must be"):
        import_run(run_dir, store, ensemble_file=shaped)
    good = tmp_path / "good.npz"
    np.savez(good, x=np.arange(cases.N_STATE * 4, dtype=float).reshape(cases.N_STATE, 4))
    result = import_run(run_dir, store, ensemble_file=good)  # states given: their own keys
    assert len(result.stored) == 4


def test_inputs_changed_before_a_resume_are_refused(tmp_path: Path) -> None:
    """The last review: members simulated before a resume used the start's inputs."""
    import json

    from apex.core.errors import ConfigError

    _, run_dir = _run(tmp_path / "case", members=4)
    provenance = run_dir / "provenance.json"
    record = json.loads(provenance.read_text())
    resumed = json.loads(json.dumps(record["start"]))  # the resume saw today's files
    record["start"]["inputs"] = dict.fromkeys(record["start"]["inputs"], "0" * 64)
    record["resumes"] = [resumed]
    provenance.write_text(json.dumps(record))
    with pytest.raises(ConfigError, match="inputs changed since the run"):
        import_run(run_dir, RunStore(tmp_path / "store"))


def test_a_run_with_no_scored_forecast_draws_its_prior_again(tmp_path: Path) -> None:
    """A run stopped during its first forecast has no history yet (a field case's run 1)."""
    config_path, run_dir = _run(tmp_path / "case", members=4)
    (run_dir / "checkpoints" / "iter_0.npz").unlink()
    (run_dir / "history.json").write_text("[]")
    store = RunStore(tmp_path / "store")

    result = import_run(run_dir, store)

    assert sorted(result.stored) == [0, 1, 2, 3]
    # The runs are filed under the prior the run drew, member by member.
    config = composition.load_config(config_path)
    prior = composition.draw_prior(composition.build_run(config, surrogate=False))
    for member in range(4):
        assert store.has(result.stack_id, input_digest({"x": prior[:, member]}))
