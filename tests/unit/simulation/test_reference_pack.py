"""The record a build keeps of its deck runs for the reference pack."""

import datetime as dt
import re
from collections.abc import Callable, Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
from numpy.typing import NDArray

from apex.core.errors import ConfigError
from apex.domain.case_state import StateTime
from apex.domain.reference_pack import reference_pack_arrays, reference_pack_from_arrays
from apex.simulation import reference_pack
from apex.simulation.eclipse_files import EclipseFiles
from apex.simulation.reference_pack import (
    collect_pack,
    has_record,
    record_run,
    run_states,
    snapshot_states,
)

SHAPE = (3, 2, 2)
START, LATER = dt.date(2020, 1, 1), dt.date(2020, 7, 1)
TIMES = ("2020-07-01",)


@pytest.fixture
def run(tmp_path: Path, write_case: Callable[..., Path]) -> Callable[..., EclipseFiles]:
    """Return a writer of a deck run, given what differs from the first."""
    count = iter(range(100))

    def write(
        initial: Mapping[str, float] | None = None,
        first: dt.date = START,
        **more: Any,  # noqa: ANN401
    ) -> EclipseFiles:
        states = {"PRESSURE": 250.0, "SWAT": 0.5, "RPORV": 10.0, **(initial or {})}
        restarts = {first: states, LATER: states}
        return EclipseFiles(
            write_case(tmp_path / f"run_{next(count)}" / "MODEL", SHAPE, restarts, **more)
        )

    return write


def _run(name: str) -> dict[tuple[str, str], NDArray[np.float64]]:
    """A run's fields as read, its own by ``name``."""
    own = float(sum(name.encode()))
    return {("2020-07-01", "SWAT"): np.array([own, 1.0]), ("2020-07-01", "SGAS"): np.zeros(2)}


def _snapshots(*names: str) -> list[dict[str, str]]:
    return [run_states(_run(name)) for name in names]


def test_only_what_every_run_shares_is_in_the_pack(
    tmp_path: Path, run: Callable[..., EclipseFiles]
) -> None:
    """A static or initial array that differs in one run, or is missing in one, is left out,
    whatever its name (Eclipse's need not be file names)."""
    record = tmp_path / "record"
    record_run(run({"1/BG": 2.0}, init_arrays={"NTG": 1.0, "PVTNUM": 1.0}), record, _run("a"))
    record_run(run({"RPORV": 11.0, "1/BG": 2.0}, porosity=0.2, init_arrays={"NTG": 1.0}),
               record, _run("b"))  # fmt: skip
    found = collect_pack(record, TIMES, _snapshots("a", "b"))
    assert found.pack is not None
    assert set(found.pack.statics) == {"DEPTH", "NTG"}
    assert found.pack.differing == ("PORO", "PVTNUM")
    assert set(found.pack.initial) == {"PRESSURE", "SWAT", "1/BG"}
    assert found.pack.initial_equal
    assert found.pack.start == "2020-01-01"
    assert found.pack.field_times == TIMES
    # Its arrays read back as the same pack.
    again = reference_pack_from_arrays(reference_pack_arrays(found.pack))
    first, second = reference_pack_arrays(found.pack), reference_pack_arrays(again)
    assert first.keys() == second.keys()
    for name, values in first.items():
        np.testing.assert_array_equal(values, second[name])


def test_a_run_of_the_snapshots_without_its_own_record_gives_no_pack(
    tmp_path: Path, run: Callable[..., EclipseFiles]
) -> None:
    """Runs recorded in part, or another build's records, never pass for these runs'; the
    records of runs outside the snapshots neither help nor hurt."""
    record = tmp_path / "record"
    assert not has_record(record)
    assert "no run was recorded" in collect_pack(record, TIMES, _snapshots("a")).reason
    record_run(run(), record, _run("a"))
    assert (
        "1 of 2 runs were not recorded" in collect_pack(record, TIMES, _snapshots("a", "b")).reason
    )
    assert "not told apart" in collect_pack(record, TIMES, _snapshots("a", "a")).reason
    record_run(run(porosity=0.2), record, _run("other"))
    found = collect_pack(record, TIMES, _snapshots("a"))
    assert found.pack is not None
    assert "PORO" in found.pack.statics
    # Snapshots of some of the fields; of one equal in every run, which tells none apart.
    fewer = [{"2020-07-01 SWAT": s["2020-07-01 SWAT"]} for s in _snapshots("a", "other")]
    assert collect_pack(record, TIMES, fewer).pack is not None
    equal = [{"2020-07-01 SGAS": s["2020-07-01 SGAS"]} for s in _snapshots("a", "other")]
    assert "not told apart" in collect_pack(record, TIMES, equal).reason
    # The kept arrays are another run's: what is not these runs' is left out, never taken.
    other = tmp_path / "second"
    record_run(run(porosity=0.2), other, _run("other"))
    record_run(run(), other, _run("a"))
    found = collect_pack(other, TIMES, _snapshots("a"))
    assert found.pack is not None
    assert set(found.pack.statics) == {"DEPTH"}


def test_a_runs_states_are_the_snapshots() -> None:
    """The digests of the states read and of the same states in the snapshots, bit for bit."""
    rng = np.random.default_rng(1)
    fields = {n: rng.normal(size=(5, 2, 3)) for n in ("PRESSURE", "SWAT")}
    fields["SWAT"][0, 0] = [-0.0, 0.0, np.nan]
    times = ("2020-01-01", "2020-07-01")
    found = snapshot_states(fields, times)
    for r in range(3):
        states = {(t, n): fields[n][:, j, r].copy() for j, t in enumerate(times)
                  for n in ("SWAT", "PRESSURE")}  # fmt: skip
        assert run_states(states) == found[r]


def test_runs_on_other_grids_or_units_give_no_pack(
    tmp_path: Path, run: Callable[..., EclipseFiles]
) -> None:
    """And when the pack is required the second such run is refused, not the build's end."""
    for name, more, part in (
        ("grid", {"top": 2100.0}, r"grid\.top"),
        ("actnum", {"actnum": np.arange(12) > 0}, r"grid\.actnum"),
        ("phases", {"phases": 7}, "phases"),
    ):
        record = tmp_path / name
        record_run(run(), record, _run("a"))
        other = run(**more)
        with pytest.raises(ConfigError, match=f"cannot be kept: .*differ in.*{part}"):
            record_run(other, record, _run("b"), required=True)
        record_run(other, record, _run("b"))
        found = collect_pack(record, TIMES, _snapshots("a", "b"))
        assert found.pack is None
        assert re.search(f"the runs differ in .*{part}", found.reason)


def test_a_run_that_cannot_be_recorded_leaves_no_pack_and_stands(
    tmp_path: Path, run: Callable[..., EclipseFiles], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Whether every run shares an array cannot be told then: said, never guessed. Nor does a
    folder that cannot be written fail the run, unless the pack is required."""
    record = tmp_path / "record"
    record_run(run(), record, _run("a"))
    mesh = cast(Any, SimpleNamespace(case=Path("mesh/CASE")))
    record_run(mesh, record, _run("b"))
    found = collect_pack(record, TIMES, _snapshots("a", "b"))
    assert found.pack is None
    assert "CASE: the simulator's results give no corner-point grid" in found.reason
    with pytest.raises(ConfigError, match="reference_pack = true cannot be kept"):
        record_run(mesh, record, _run("b"), required=True)

    def full(*args: object) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(reference_pack, "_write", full)
    record_run(run(), record, _run("c"))
    assert collect_pack(record, TIMES, _snapshots("a", "c")).pack is None
    with pytest.raises(ConfigError, match="No space left"):
        record_run(run(), record, _run("c"), required=True)


def test_the_start_is_the_inits(tmp_path: Path, write_case: Callable[..., Path]) -> None:
    """Whatever day the first restart's rounded elapsed time would give."""
    reader = EclipseFiles(write_case(tmp_path / "MODEL", SHAPE, {START: {"SWAT": 0.5}}))
    late = StateTime(1, 30.9999 * 86400.0, dt.date(2020, 2, 1))
    given = SimpleNamespace(start_date=START)
    assert reference_pack._start_of(cast(Any, given), late) == (START, False)
    assert reference_pack._start_of(reader, reader.times()[0]) == (START, True)


def test_a_damaged_record_and_times_in_seconds(
    tmp_path: Path, run: Callable[..., EclipseFiles]
) -> None:
    record = tmp_path / "record"
    record_run(run(), record, _run("a"))
    assert "not dates" in collect_pack(record, ("86400",), _snapshots("a")).reason
    with np.load(record / "reference.npz") as data:
        arrays = {name: data[name] for name in data.files}
    arrays["static.DEPTH"] = arrays["static.DEPTH"] + 1.0
    np.savez(record / "reference.npz", **arrays)
    with pytest.raises(ConfigError, match="is damaged"):
        collect_pack(record, TIMES, _snapshots("a"))
