"""The EGRID reader: its geometry against resdata's, and damaged files."""

from pathlib import Path

import numpy as np
import pytest

from apex.core.figures import GridGeometryError
from apex.storage.egrid import EgridGeometry

EGRID = Path(__file__).resolve().parents[3] / "examples" / "3dbox_production_avo" / "REF.EGRID"


def _record(name: str, kind: str, values: np.ndarray, per_block: int = 1000) -> bytes:
    raw = values.astype({"INTE": ">i4", "REAL": ">f4"}[kind])
    marker = (16).to_bytes(4, "big")
    found = marker + name.ljust(8).encode() + len(raw).to_bytes(4, "big") + kind.encode() + marker
    for start in range(0, len(raw), per_block):
        block = raw[start : start + per_block].tobytes()
        size = len(block).to_bytes(4, "big")
        found += size + block + size
    return found


def _small(**changed: np.ndarray) -> bytes:
    """Return a 2 x 1 x 2 grid whose middle coordinate line leans, with a fault along it."""
    lines = np.array(
        [[x, y, 0, x + (50 if x == 100 else 0), y, 100] for y in (0, 80) for x in (0, 100, 200)],
        dtype=float,
    )
    top = np.tile([0.0, 0.0, 30.0, 30.0], 2)  # the second column lies 30 lower
    zcorn = np.concatenate([top + depth for depth in (10, 20, 20, 40)])
    arrays = {"FILEHEAD": np.zeros(100), "GRIDHEAD": np.r_[1, 2, 1, 2, np.zeros(96)],
              "COORD": lines.ravel(), "ZCORN": zcorn, "ACTNUM": np.array([1, 1, 0, 1])}  # fmt: skip
    arrays |= changed
    return b"".join(
        _record(name, "REAL" if name in ("COORD", "ZCORN") else "INTE", values)
        for name, values in arrays.items()
    ) + _record("ENDGRID", "INTE", np.zeros(0))


def test_a_leaning_line_and_a_fault_give_the_corners_worked_out_by_hand(tmp_path: Path) -> None:
    path = tmp_path / "SMALL.EGRID"
    path.write_bytes(_small())
    grid = EgridGeometry(path)
    assert grid.dims == (2, 1, 2)
    assert grid.active().tolist() == [True, True, False, True]
    first, second = grid.corners(np.array([0, 1]))
    # At depth z the middle line is at x = 100 + z / 2.
    assert first[:4].tolist() == [[0, 0, 10], [105, 0, 10], [0, 80, 10], [105, 80, 10]]
    assert first[4:, 2].tolist() == [20] * 4
    assert second[0].tolist() == [120, 0, 40]
    assert second[1].tolist() == [200, 0, 40]


def test_the_corners_are_resdatas() -> None:
    pytest.importorskip("resdata")
    from resdata.grid import Grid

    ours, theirs = EgridGeometry(EGRID), Grid(str(EGRID), apply_mapaxes=False)
    assert ours.dims == (theirs.nx, theirs.ny, theirs.nz)
    index = theirs.export_index(active_only=False)
    np.testing.assert_array_equal(ours.active(), index["active"].to_numpy() >= 0)
    cells = np.arange(np.prod(ours.dims))
    expected = np.asarray(theirs.export_corners(index)).reshape(-1, 8, 3)
    np.testing.assert_allclose(ours.corners(cells), expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("share", [0.0, 0.01, 0.1, 0.3, 0.45, 0.55, 0.75, 0.9, 0.99, 0.9999])
@pytest.mark.parametrize("zeros", [True, False])
def test_a_damaged_file_is_refused_not_a_crash(tmp_path: Path, share: float, zeros: bool) -> None:
    """A stopped copy leaves a file truncated, or zero-filled: resdata ended the process."""
    whole = EGRID.read_bytes()
    kept = int(len(whole) * share)
    path = tmp_path / "BROKEN.EGRID"
    path.write_bytes(whole[:kept] + (bytes(len(whole) - kept) if zeros else b""))
    with pytest.raises(GridGeometryError, match=r"BROKEN\.EGRID cannot be read as a grid"):
        EgridGeometry(path)


def test_random_damage_never_raises_anything_else(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    path = tmp_path / "FUZZ.EGRID"
    refused = 0
    for _ in range(300):
        data = np.frombuffer(_small(), np.uint8).copy()
        at = rng.integers(0, len(data), 3)
        data[at] = rng.integers(0, 256, 3)
        path.write_bytes(data.tobytes())
        try:
            grid = EgridGeometry(path)
            grid.active()
            grid.corners(np.arange(np.prod(grid.dims)))
        except GridGeometryError:
            refused += 1
    assert refused > 30


@pytest.mark.parametrize(
    ("changed", "said"),
    [
        ({"GRIDHEAD": np.array([2, 2, 1, 2])}, "not a corner-point grid"),
        ({"GRIDHEAD": np.array([1, 3, 1, 2])}, "its COORD does not match"),
        ({"GRIDHEAD": np.array([1, 0, 1, 2])}, "no cells"),
        ({"ACTNUM": np.ones(3)}, "its ACTNUM does not match"),
        ({"FILEHEAD": np.array([3, 2007, 0, 0, 0, 1])}, "dual porosity"),
        ({"GRIDHEAD": np.r_[1, 2, 1, 2, np.zeros(20), 2]}, "several coordinate systems"),
    ],
)
def test_a_grid_it_cannot_draw_is_refused(
    tmp_path: Path, changed: dict[str, np.ndarray], said: str
) -> None:
    path = tmp_path / "OTHER.EGRID"
    path.write_bytes(_small(**changed))
    with pytest.raises(GridGeometryError, match=said):
        EgridGeometry(path)


def test_a_header_of_reals_is_refused(tmp_path: Path) -> None:
    head = np.r_[1, 2, 1, 2, np.zeros(96)]
    path = tmp_path / "REAL.EGRID"
    whole = _small()
    reals = _record("GRIDHEAD", "REAL", np.r_[1, np.inf, head[2:]])
    path.write_bytes(whole.replace(_record("GRIDHEAD", "INTE", head), reals))
    with pytest.raises(GridGeometryError, match="GRIDHEAD is not of integers"):
        EgridGeometry(path)


def test_coordinates_that_are_not_numbers_are_refused(tmp_path: Path) -> None:
    path = tmp_path / "NAN.EGRID"
    path.write_bytes(_small(ZCORN=np.full(32, np.nan)))
    with pytest.raises(GridGeometryError, match="not numbers"):
        EgridGeometry(path).corners(np.array([0]))
