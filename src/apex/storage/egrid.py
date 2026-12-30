"""The corner-point geometry of an Eclipse EGRID file, read record by record with NumPy.

A run's grid file may be damaged: a simulation that failed or a copy that stopped leaves a
truncated or zero-filled one. ``resdata``'s reader can crash the whole process on such a file,
which must not happen in the service. This reader checks every record's length markers against
the file before it uses anything, and refuses what does not fit.

It reads the global grid only (local refinements follow its ``ENDGRID``), in the grid's own
coordinates (``MAPAXES`` is not applied), from an unformatted big-endian file.
"""

import math
import struct
from functools import cached_property
from pathlib import Path
from typing import BinaryIO

import numpy as np
from numpy.typing import NDArray

from apex.core.figures import GridGeometryError

#: Bytes per element of the numeric types, and their NumPy types.
_TYPES = {b"INTE": ">i4", b"REAL": ">f4", b"DOUB": ">f8", b"LOGI": ">i4"}
#: Every keyword's header: its marker, name, count, type and marker again.
_HEADER = struct.Struct(">i8si4si")


def _keywords(file: BinaryIO, size: int) -> dict[str, tuple[int, str, list[tuple[int, int]]]]:
    """Return the global grid's keywords: count, type, and each block's place and length.

    Raises
    ------
    ValueError
        If a record does not fit its markers or the file.
    """
    found: dict[str, tuple[int, str, list[tuple[int, int]]]] = {}
    at = 0
    while at < size:
        file.seek(at)
        header = file.read(_HEADER.size)
        if len(header) < _HEADER.size:
            raise ValueError("it ends within a keyword")
        first, raw, count, kind, last = _HEADER.unpack(header)
        if first != 16 or last != 16 or count < 0:
            raise ValueError("a keyword's header is not one")
        name = raw.decode("ascii", "replace").strip()
        at += _HEADER.size
        blocks: list[tuple[int, int]] = []
        length = np.dtype(_TYPES[kind]).itemsize if kind in _TYPES else 8
        left = count * length if kind != b"MESS" else 0
        while left > 0:
            file.seek(at)
            marker = file.read(4)
            block = struct.unpack(">i", marker)[0] if len(marker) == 4 else 0
            if not 0 < block <= left or at + block + 8 > size:
                raise ValueError(f"{name} does not fit the file")
            file.seek(at + 4 + block)
            if file.read(4) != marker:
                raise ValueError(f"a record of {name} is broken")
            blocks.append((at + 4, block))
            left -= block
            at += block + 8
        if name == "ENDGRID":
            return found
        found.setdefault(name, (count, _TYPES.get(kind, ""), blocks))
    raise ValueError("it has no ENDGRID: the file is incomplete")


class EgridGeometry:
    """The :class:`~apex.core.figures.GridGeometry` of an EGRID file.

    The file's structure and dimensions are checked at once; its arrays are read when they
    are first needed.

    Raises
    ------
    GridGeometryError
        If the file is missing, damaged, or not a single corner-point grid.
    """

    def __init__(self, path: Path) -> None:
        self._path = path
        try:
            if not path.is_file():  # raises where its folder may not be entered
                raise GridGeometryError(f"no grid file {path.name}")
            with path.open("rb") as file:
                self._found = _keywords(file, path.stat().st_size)
            for name in ("GRIDHEAD", "FILEHEAD"):
                if self._found.get(name, (0, ">i4"))[1] != ">i4":
                    raise ValueError(f"its {name} is not of integers")
            head, kind = self._read("GRIDHEAD"), self._read("FILEHEAD")
            if len(head) < 4 or head[0] != 1 or (len(kind) > 4 and kind[4] != 0):
                raise ValueError("it is not a corner-point grid")
            if len(kind) > 5 and kind[5] != 0:
                raise ValueError("dual porosity grids are not supported")
            if len(head) > 24 and head[24] > 1:
                raise ValueError("grids of several coordinate systems are not supported")
            self._dims = (int(head[1]), int(head[2]), int(head[3]))
            nx, ny, _ = self._dims
            cells = math.prod(self._dims)
            if min(self._dims) < 1:
                raise ValueError(f"it has no cells: {self._dims}")
            wanted = {"COORD": 6 * (nx + 1) * (ny + 1), "ZCORN": 8 * cells, "ACTNUM": cells}
            for name, count in wanted.items():
                if name == "ACTNUM" and name not in self._found:
                    continue  # every cell is active
                if self._found.get(name, (0,))[0] != count:
                    raise ValueError(f"its {name} does not match its {self._dims} cells")
        except (OSError, ValueError) as error:
            raise self._damaged(error) from None

    def _damaged(self, error: Exception) -> GridGeometryError:
        said = (error.strerror or "") if isinstance(error, OSError) else str(error)
        return GridGeometryError(f"{self._path.name} cannot be read as a grid ({said})")

    def _read(self, name: str) -> NDArray[np.float64]:
        """Return a numeric keyword's values."""
        if name not in self._found:
            raise ValueError(f"it has no {name}")
        _, kind, blocks = self._found[name]
        if not kind:
            raise ValueError(f"its {name} is not numeric")
        parts = []
        with self._path.open("rb") as file:
            for at, length in blocks:
                file.seek(at)
                data = file.read(length)
                if len(data) != length:
                    raise ValueError("it changed while it was read")
                parts.append(np.frombuffer(data, kind))
        return np.concatenate(parts).astype(np.float64) if parts else np.zeros(0)

    @property
    def source(self) -> Path:
        """The EGRID file."""
        return self._path

    @property
    def dims(self) -> tuple[int, int, int]:
        """``(nx, ny, nz)``."""
        return self._dims

    @cached_property
    def _arrays(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """``COORD`` as ``(ny + 1, nx + 1, 6)`` and ``ZCORN`` as ``(2 nz, 2 ny, 2 nx)``."""
        nx, ny, nz = self._dims
        try:
            coord, zcorn = self._read("COORD"), self._read("ZCORN")
        except (OSError, ValueError) as error:
            raise self._damaged(error) from None
        if not (np.isfinite(coord).all() and np.isfinite(zcorn).all()):
            raise self._damaged(ValueError("it has coordinates that are not numbers"))
        return coord.reshape(ny + 1, nx + 1, 6), zcorn.reshape(2 * nz, 2 * ny, 2 * nx)

    def active(self) -> NDArray[np.bool_]:
        """Return the active cells, F order.

        Raises
        ------
        GridGeometryError
            If the file can no longer be read.
        """
        if "ACTNUM" not in self._found:
            return np.ones(math.prod(self._dims), dtype=bool)
        try:
            return np.asarray(self._read("ACTNUM") != 0)
        except (OSError, ValueError) as error:
            raise self._damaged(error) from None

    def corners(self, cells: NDArray[np.int64]) -> NDArray[np.float64]:
        """Return the corners of ``cells`` (F-order indices), ``(n_cells, 8, 3)``: x, y, depth.

        A cell's corners run along i first, then j, then k (downwards). Each lies on its
        coordinate line, at the depth ``ZCORN`` gives.

        Raises
        ------
        GridGeometryError
            If the file can no longer be read, or has coordinates that are not numbers.
        """
        coord, zcorn = self._arrays
        i, j, k = np.unravel_index(np.asarray(cells), self._dims, order="F")
        corners = np.empty((len(i), 8, 3))
        for n in range(8):
            a, b, c = n & 1, n >> 1 & 1, n >> 2
            z = zcorn[2 * k + c, 2 * j + b, 2 * i + a]
            line = coord[j + b, i + a]
            top, bottom = line[:, :3], line[:, 3:]
            height = bottom[:, 2] - top[:, 2]
            flat = height == 0  # both ends at one depth: a vertical line
            along = np.where(flat, 0.0, (z - top[:, 2]) / np.where(flat, 1.0, height))
            corners[:, n, :2] = top[:, :2] + along[:, None] * (bottom - top)[:, :2]
            corners[:, n, 2] = z
        return corners
