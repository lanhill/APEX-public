"""``[[field_responses]]``'s operators against sums done by hand."""

import zipfile
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from apex.algorithms.field_operators import GroupSum, field_operators
from apex.core.errors import ConfigError
from apex.core.simulation import FieldOperator

#: A 4 x 2 x 3 grid in Eclipse (F) order.
SHAPE = (4, 2, 3)


def _file(path: Path, **arrays: object) -> Path:
    np.savez(path, **{k: np.asarray(v) for k, v in arrays.items()})  # type: ignore[arg-type]
    return path


def _cell(i: int, j: int, k: int) -> int:
    return i + SHAPE[0] * (j + SHAPE[1] * k)


def _field(n: int = 3) -> NDArray[np.float64]:
    """Return a saturation ``(24, n)``, one random field per member."""
    return np.random.default_rng(0).random((24, n))


def test_a_log_is_its_cells(tmp_path: Path) -> None:
    """One cell per group, weight 1: a well's column from top to bottom."""
    cells = [_cell(2, 1, k) for k in range(3)]
    log = GroupSum("sgas", _file(tmp_path / "g.npz", cell=cells, group=[0, 1, 2], weight=[1.0] * 3))
    assert isinstance(log, FieldOperator)
    assert (log.fields, log.size) == (("SGAS",), 3)
    field = _field()
    cube = field.reshape(*SHAPE, 3, order="F")
    np.testing.assert_array_equal(log.apply({"SGAS": field}), cube[2, 1])


def test_a_section_map_is_the_blocks_means(tmp_path: Path) -> None:
    """Two blocks in x over every layer, the mean over each block's active cells."""
    blocks = [[(i, 0, k) for i in pair for k in range(3)] for pair in ((0, 1), (2, 3))]
    blocks[1].remove((3, 0, 2))  # an inactive cell
    entries = [(_cell(*c), g, 1 / len(b)) for g, b in enumerate(blocks) for c in b]
    cell, group, weight = zip(*entries, strict=True)
    mean = GroupSum("SGAS", _file(tmp_path / "g.npz", cell=cell, group=group, weight=weight))
    field = _field()
    expected = [np.mean([field[_cell(*c)] for c in b], axis=0) for b in blocks]
    np.testing.assert_allclose(mean.apply({"SGAS": field}), expected, rtol=1e-14)


def test_a_column_map_is_the_equivalent_thickness(tmp_path: Path) -> None:
    """Saturation times thickness over a block of 2 x 2 columns, averaged over the columns."""
    thickness = np.random.default_rng(1).uniform(1, 5, 24)
    cells = [_cell(i, j, k) for i in (0, 1) for j in (0, 1) for k in range(3)]
    made = _file(tmp_path / "g.npz", cell=cells, group=[0] * 12, weight=thickness[cells] / 4)
    field = _field()
    cube = (field * thickness[:, None]).reshape(*SHAPE, 3, order="F")
    expected = cube[:2].sum(axis=2).mean(axis=(0, 1))
    np.testing.assert_allclose(GroupSum("SGAS", made).apply({"SGAS": field}), [expected])


def test_a_member_alone_is_that_member_of_the_ensemble(tmp_path: Path) -> None:
    """Simulated one by one or predicted together: the same numbers to the last bit."""
    weight = np.random.default_rng(2).random(24)
    made = _file(tmp_path / "g.npz", cell=np.arange(24), group=np.arange(24) % 5, weight=weight)
    operator, field = GroupSum("SGAS", made), _field(4)
    together = operator.apply({"SGAS": field})
    for n in range(4):
        np.testing.assert_array_equal(operator.apply({"SGAS": field[:, [n]]})[:, 0], together[:, n])


GOOD = {"cell": [0, 1], "group": [0, 1], "weight": [1.0, 1.0]}


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"group": [0, 2]}, "without a gap"),
        ({"cell": [0, 0], "group": [0, 0]}, "twice in one group"),
        ({"cell": [-1, 1]}, "count from 0"),
        ({"cell": [0.0, 1.0]}, "integers"),
        ({"weight": [1, 1]}, "floats"),
        ({"weight": [1.0, np.nan]}, "not finite"),
        ({"weight": [1.0]}, "equal 1-D"),
        ({"cell": np.empty(0, int), "group": np.empty(0, int), "weight": np.empty(0)}, "1-D"),
    ],
)
def test_a_wrong_groups_file_is_refused(
    tmp_path: Path, change: dict[str, object], match: str
) -> None:
    """Each fault is named with the file."""
    path = _file(tmp_path / "g.npz", **(GOOD | change))
    with pytest.raises(ConfigError, match=match) as raised:
        field_operators.create("group_sum", field="SGAS", groups_file=path)
    assert str(path) in str(raised.value)


def test_a_file_that_is_none_is_refused(tmp_path: Path) -> None:
    """Missing, incomplete or not an ``.npz``."""
    with pytest.raises(ConfigError, match="cannot read"):
        GroupSum("SGAS", tmp_path / "none.npz")
    with pytest.raises(ConfigError, match="lacks an array"):
        GroupSum("SGAS", _file(tmp_path / "g.npz", cell=[0], group=[0]))
    for content in (b"text", b"PK\x03\x04cut", b""):
        (tmp_path / "t.npz").write_bytes(content)
        with pytest.raises(ConfigError, match="cannot read"):
            GroupSum("SGAS", tmp_path / "t.npz")
    np.save(tmp_path / "one.npy", np.zeros(3))
    with pytest.raises(ConfigError, match=r"one\.npy is one array"):
        GroupSum("SGAS", tmp_path / "one.npy")


def test_a_damaged_compressed_file_is_refused(tmp_path: Path) -> None:
    """Its data no longer inflate (``zlib.error``)."""
    path = tmp_path / "g.npz"
    np.savez_compressed(path, cell=np.arange(500), group=np.arange(500), weight=np.ones(500))
    with zipfile.ZipFile(path) as archive:
        first = archive.getinfo("cell.npy")
    content = bytearray(path.read_bytes())
    start = first.header_offset + 30 + len("cell.npy") + 20  # past the local header and extra
    content[start : start + 60] = b"\xff" * 60
    path.write_bytes(content)
    with pytest.raises(ConfigError, match="cannot read"):
        GroupSum("SGAS", path)
