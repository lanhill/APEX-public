"""The run store and its recorder: stored runs read back exactly, never twice."""

import datetime as dt
import threading
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from apex.core.errors import SimulationError
from apex.core.simulation import MemberFailure, MemberInput
from apex.domain.observations import DataKey
from apex.simulation.deck import read_summary
from apex.simulation.recording import DefaultMeta, RecordingSimulator, summary_files
from apex.storage.run_store import RunStore, StoredRunMeta, input_digest

STACK = "a" * 64
START = dt.date(2024, 1, 1)
KEYS = [DataKey("2024-02-01", "WOPR:P1"), DataKey("2024-03-02", "WOPR:P1")]


class SummaryFiles:
    """A file-based simulator writing a real summary: WOPR:P1 = sum(poro) * step."""

    needs_work_dir = True

    def __init__(self, fail_reading: bool = False) -> None:
        self.fail_reading = fail_reading
        self.cleaned: list[Path] = []

    def simulate(self, member: MemberInput) -> Path:
        from resdata.summary import Summary

        assert member.work_dir is not None
        member.work_dir.mkdir(parents=True, exist_ok=True)
        case = member.work_dir / "MODEL"
        writer = Summary.writer(str(case), dt.datetime(2024, 1, 1), 1, 1, 1)
        writer.add_variable("WOPR", wgname="P1")
        total = float(np.sum(member.state["poro"]))
        for step, days in enumerate((31.0, 61.0), start=1):
            writer.add_t_step(step, days)["WOPR:P1"] = total * step
        writer.fwrite()
        (member.work_dir / "MODEL.DATA").write_text("deck")
        return case

    def read(self, case: Path, keys: Sequence[DataKey]) -> NDArray[np.float64]:
        if self.fail_reading:
            raise SimulationError("unreadable")
        return read_summary(case, keys)

    def clean(self, case: Path) -> None:
        self.cleaned.append(case)


def _meta(digest: str, **kw: object) -> StoredRunMeta:
    fields: dict[str, object] = {
        "stack_id": STACK, "input_digest": digest, "producer": "test", "source": "prior",
        "case_name": "MODEL", "created": "2026-11-28T00:00:00+00:00",
    }  # fmt: skip
    fields.update(kw)
    return StoredRunMeta.model_validate(fields)


def _member(tmp_path: Path, k: int, poro: NDArray[np.float64]) -> MemberInput:
    return MemberInput(k, {"poro": poro}, work_dir=tmp_path / f"work{k}")


def test_the_input_digest_follows_values_names_and_stop_date_not_layout() -> None:
    a = np.arange(6.0).reshape(2, 3)
    assert input_digest({"x": a}) == input_digest({"x": np.asfortranarray(a)})
    assert input_digest({"x": a}) == input_digest({"x": a.astype(np.float32).astype(float)})
    assert input_digest({"x": a}) != input_digest({"y": a})
    assert input_digest({"x": a}) != input_digest({"x": a.ravel()})  # the shape counts
    assert input_digest({"x": a}) != input_digest({"x": a}, "2024-02-01")
    assert input_digest({"x": a, "y": a}) == input_digest({"y": a, "x": a})


def test_a_recorded_run_reads_back_exactly_and_is_stored_once(tmp_path: Path) -> None:
    pytest.importorskip("resdata")
    store = RunStore(tmp_path / "store")
    inner = SummaryFiles()
    recorder = RecordingSimulator(
        inner, store, DefaultMeta(STACK, producer="collect", source="collect",
                                  extra={"collection": "c1"})
    )  # fmt: skip
    poro = np.array([0.1, 0.2, 0.3])
    member = _member(tmp_path, 7, poro)

    values = recorder.run(member, KEYS)

    digest = input_digest({"poro": poro})
    stored = store.get(STACK, digest)
    assert stored is not None
    np.testing.assert_array_equal(read_summary(stored.case, KEYS), values)
    np.testing.assert_array_equal(stored.inputs()["poro"], poro)
    assert stored.meta.member == 7
    assert stored.meta.extra == {"collection": "c1"}
    stored_files = sorted(p.name for p in (stored.path / "files").iterdir())
    assert stored_files == ["MODEL.SMSPEC", "MODEL.UNSMRY"]
    assert member.work_dir is not None
    assert inner.cleaned == [member.work_dir / "MODEL"]  # stored before the files are pruned
    assert [r.meta.input_digest for r in store.iter(STACK)] == [digest]

    before = (stored.path / "meta.json").read_bytes()
    recorder.run(_member(tmp_path, 8, poro.copy()), KEYS)  # the same inputs again
    assert (stored.path / "meta.json").read_bytes() == before  # kept, not rewritten
    assert len(list(store.iter(STACK))) == 1


def test_a_run_whose_reading_fails_is_not_stored(tmp_path: Path) -> None:
    pytest.importorskip("resdata")
    store = RunStore(tmp_path / "store")
    recorder = RecordingSimulator(
        SummaryFiles(fail_reading=True), store, DefaultMeta(STACK, producer="t", source="prior")
    )
    with pytest.raises(SimulationError):
        recorder.run(_member(tmp_path, 0, np.ones(3)), KEYS)
    assert list(store.iter(STACK)) == []


def test_a_wrapper_over_the_recorder_stores_at_clean(tmp_path: Path) -> None:
    """A model-error simulator stands over the deck: simulate, read, then clean."""
    pytest.importorskip("resdata")
    store = RunStore(tmp_path / "store")
    recorder = RecordingSimulator(SummaryFiles(), store, DefaultMeta(STACK, producer="t",
                                                                     source="prior"))  # fmt: skip
    member = _member(tmp_path, 0, np.ones(3))
    case = recorder.simulate(member)
    recorder.read(case, KEYS)
    assert list(store.iter(STACK)) == []
    recorder.clean(case)
    assert len(list(store.iter(STACK))) == 1


def test_a_failure_to_store_does_not_fail_the_member(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    pytest.importorskip("resdata")

    class Full(RunStore):
        def put(self, *args: object, **kwargs: object) -> Path:
            raise OSError("No space left on device")

    recorder = RecordingSimulator(SummaryFiles(), Full(tmp_path / "s"),
                                  DefaultMeta(STACK, producer="t", source="prior"))  # fmt: skip
    values = recorder.run(_member(tmp_path, 3, np.ones(3)), KEYS)
    np.testing.assert_array_equal(values, [3.0, 6.0])
    assert any(getattr(r, "event", None) == "run_not_stored" for r in caplog.records)


def test_put_refuses_inputs_of_another_digest_and_foreign_file_names(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "store")
    inputs = {"poro": np.ones(3)}
    good = tmp_path / "MODEL.SMSPEC"
    good.write_bytes(b"x")
    with pytest.raises(ValueError, match="digest"):
        store.put(_meta(input_digest({"poro": np.zeros(3)})), inputs, [good])
    other = tmp_path / "OTHER.SMSPEC"
    other.write_bytes(b"x")
    with pytest.raises(ValueError, match="not a file of the case"):
        store.put(_meta(input_digest(inputs)), inputs, [other])
    with pytest.raises(ValueError, match="SHA-256"):
        store.has("../../etc", input_digest(inputs))
    assert not (tmp_path / "store" / STACK / "runs").exists()


def test_concurrent_writers_of_one_run_leave_one_complete_run(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "store")
    inputs = {"poro": np.arange(1000.0)}
    digest = input_digest(inputs)
    files = []
    for name in ("MODEL.SMSPEC", "MODEL.UNSMRY"):
        (tmp_path / name).write_bytes(np.random.default_rng(0).bytes(100_000))
        files.append(tmp_path / name)
    paths: list[Path] = []
    threads = [
        threading.Thread(target=lambda: paths.append(store.put(_meta(digest), inputs, files)))
        for _ in range(8)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(paths) == 8
    assert len(set(paths)) == 1
    assert [r.meta.input_digest for r in store.iter(STACK)] == [digest]
    assert list((tmp_path / "store" / STACK / "tmp").iterdir()) == []  # no leftovers
    stored = store.get(STACK, digest)
    assert stored is not None
    assert (stored.path / "files" / "MODEL.UNSMRY").read_bytes() == files[1].read_bytes()


def test_summary_files_are_the_cases_own(tmp_path: Path) -> None:
    for name in ("MODEL.SMSPEC", "MODEL.UNSMRY", "MODEL.S0001", "MODEL.DATA", "MODEL.PRT",
                 "OTHER.SMSPEC", "MODEL_X.UNSMRY"):  # fmt: skip
        (tmp_path / name).write_text("")
    assert [p.name for p in summary_files(tmp_path / "MODEL")] == [
        "MODEL.S0001", "MODEL.SMSPEC", "MODEL.UNSMRY"
    ]  # fmt: skip


def test_runs_recorded_in_worker_processes_are_all_stored(tmp_path: Path) -> None:
    """The recorder goes to the process executor's workers (pickled) and stores from there."""
    pytest.importorskip("resdata")
    from apex.execution.local import LocalProcessExecutor

    store = RunStore(tmp_path / "store")
    recorder = RecordingSimulator(SummaryFiles(), store, DefaultMeta(STACK, producer="t",
                                                                     source="prior"))  # fmt: skip
    members = [_member(tmp_path, k, np.full(3, 0.1 * (k + 1))) for k in range(4)]
    outputs = LocalProcessExecutor(workers=2, retries=0).run_all(recorder, members, KEYS)
    for k, output in enumerate(outputs):
        assert not isinstance(output, MemberFailure)
        np.testing.assert_allclose(output, np.array([0.3, 0.6]) * (k + 1))
    stored = {int(r.meta.member or 0): r for r in store.iter(STACK)}
    assert sorted(stored) == [0, 1, 2, 3]
    for k, run in stored.items():
        np.testing.assert_array_equal(read_summary(run.case, KEYS), outputs[k])


def test_the_recorder_forwards_the_inner_simulators_capabilities(tmp_path: Path) -> None:
    """The reviewer's finding: the ssh executor probes ``executable``, members keep their
    ``timeout_s``, and a series run is recorded only through a recorder that has one."""
    from apex.simulation.recording import RecordingSeriesSimulator, recorder

    class Flow(SummaryFiles):
        executable = "/opt/flow_wrapper.sh"
        version_command = ("--version",)
        timeout_s = 7200.0
        accepts_runner = True

    meta = DefaultMeta(STACK, producer="t", source="prior")
    plain = recorder(Flow(), RunStore(tmp_path / "s"), meta)
    assert type(plain) is RecordingSimulator
    assert plain.executable == "/opt/flow_wrapper.sh"
    assert plain.timeout_s == 7200.0
    assert plain.accepts_runner is True
    assert plain.needs_work_dir is True
    assert not hasattr(plain, "run_series")  # parameterized() looks for it with hasattr

    class SeriesFlow(Flow):
        def run_series(self, member: MemberInput, request: object) -> object:
            raise AssertionError("the recorder runs simulate/read_series itself")

        def read_series(self, case: Path, request: object) -> str:
            return "series"

    pytest.importorskip("resdata")
    store = RunStore(tmp_path / "series")
    series = recorder(SeriesFlow(), store, meta)
    assert isinstance(series, RecordingSeriesSimulator)
    assert series.run_series(_member(tmp_path, 0, np.ones(3)), None) == "series"  # type: ignore[arg-type,comparison-overlap]
    assert len(list(store.iter(STACK))) == 1


def test_any_variable_name_is_stored_and_case_names_are_checked(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "store")
    inputs = {"file": np.ones(2), "allow_pickle": np.zeros(2)}
    (tmp_path / "MODEL.SMSPEC").write_bytes(b"x")
    path = store.put(_meta(input_digest(inputs)), inputs, [tmp_path / "MODEL.SMSPEC"])
    stored = store.get(STACK, input_digest(inputs))
    assert stored is not None
    assert stored.path == path
    np.testing.assert_array_equal(stored.inputs()["file"], np.ones(2))
    with pytest.raises(ValueError, match="case_name"):
        _meta(input_digest(inputs), case_name="../x")
    (tmp_path / "MODEL_X.UNSMRY").write_bytes(b"x")
    other = {"x": np.ones(1)}
    with pytest.raises(ValueError, match="not a file of the case"):
        store.put(_meta(input_digest(other)), other, [tmp_path / "MODEL_X.UNSMRY"])
    with pytest.raises(ValueError, match="input_digest"):
        _meta("x" + input_digest(other))  # anchored: no digest inside a longer string


def test_the_esmry_copy_is_left_out_when_the_summary_is_there(tmp_path: Path) -> None:
    """OPM's .ESMRY repeats the .UNSMRY: a third of a stored field-case run (2026-11-28)."""
    for name in ("MODEL.SMSPEC", "MODEL.UNSMRY", "MODEL.ESMRY"):
        (tmp_path / name).write_text("")
    assert [p.name for p in summary_files(tmp_path / "MODEL")] == ["MODEL.SMSPEC", "MODEL.UNSMRY"]
    (tmp_path / "MODEL.UNSMRY").unlink()  # only the compact form: it is kept
    assert [p.name for p in summary_files(tmp_path / "MODEL")] == ["MODEL.ESMRY", "MODEL.SMSPEC"]
