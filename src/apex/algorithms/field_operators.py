"""Observations computed from state fields: ``[[field_responses]]``'s operators.

An operator turns the fields a run wrote (a saturation per cell) into the values of one
observed field (a map, a log). It is a pure function of them, so the same code computes a
datum from a simulator's run and from a surrogate's prediction.

Shapes: a field is ``(n_cells, n)``, the ensemble axis last, over the whole structured grid in
Eclipse (F) order, i fastest, or over an unstructured mesh's own cells; the values are
``(size, n)``.
"""

import zipfile
import zlib
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_array

from apex.core.errors import ConfigError
from apex.core.options import TEXT, InputFile
from apex.core.registry import Registry
from apex.core.simulation import FieldOperator

__all__ = ["GroupSum", "field_operators"]

#: Operators from state fields to an observed field's values (``"group_sum"``).
field_operators: "Registry[FieldOperator]" = Registry("field_operators")


@field_operators.register("group_sum")
class GroupSum:
    """Weighted sums of a field over groups of cells: logs, section maps and column maps.

    Parameters
    ----------
    field
        The state field, e.g. ``SGAS``.
    groups_file
        An ``.npz`` with ``cell`` (0-based; i fastest on a structured grid), ``group`` (the
        value's index, from 0, every one used) and ``weight``, one entry per cell of a group:
        weight 1 for a log, 1 / (the block's active cells) for a mean, the cells' thickness
        for a column's equivalent thickness.

    Raises
    ------
    ConfigError
        If the file cannot be read, or its arrays are not as described.
    """

    def __init__(self, field: Annotated[str, TEXT], groups_file: InputFile) -> None:
        self.field = field.upper()
        path = Path(groups_file)
        try:
            stored = np.load(path, allow_pickle=False)
            if not isinstance(stored, np.lib.npyio.NpzFile):
                raise ConfigError(f"group_sum: {path} is one array, not an .npz of three")
            with stored:
                cell, group, weight = (stored[name] for name in ("cell", "group", "weight"))
        except KeyError as error:
            raise ConfigError(f"group_sum: {path} lacks an array: {error}") from error
        except (OSError, EOFError, ValueError, zipfile.BadZipFile, zlib.error) as error:
            raise ConfigError(f"group_sum: cannot read {path}: {error}") from error
        if cell.ndim != 1 or not cell.shape == group.shape == weight.shape or cell.size == 0:
            raise ConfigError(f"group_sum: {path}: cell, group and weight are equal 1-D arrays")
        if cell.dtype.kind not in "iu" or group.dtype.kind not in "iu" or weight.dtype.kind != "f":
            raise ConfigError(f"group_sum: {path}: cell and group are integers, weight is floats")
        if cell.min() < 0 or group.min() < 0:
            raise ConfigError(f"group_sum: {path}: cells and groups count from 0")
        if not np.isfinite(weight).all():
            raise ConfigError(f"group_sum: {path}: a weight is not finite")
        self._cells: NDArray[np.int64] = cell.astype(np.int64)
        self._size = int(group.max()) + 1
        if np.unique(group).size != self._size:
            raise ConfigError(
                f"group_sum: {path}: the groups must be 0 to {self._size - 1} without a gap"
            )
        if np.unique(np.stack([cell, group]).astype(np.int64), axis=1).shape[1] != cell.size:
            raise ConfigError(f"group_sum: {path}: a cell is twice in one group")
        entries = np.arange(cell.size)
        self._weights = csr_array(
            (weight.astype(np.float64), (group.astype(np.int64), entries)),
            shape=(self._size, cell.size),
        )

    @property
    def fields(self) -> tuple[str, ...]:
        """The one field summed."""
        return (self.field,)

    @property
    def size(self) -> int:
        """The number of groups."""
        return self._size

    @property
    def cells(self) -> NDArray[np.int64]:
        """The cells of every group, ``(m,)``."""
        return self._cells

    def apply(self, fields: Mapping[str, NDArray[np.float64]]) -> NDArray[np.float64]:
        """Return each group's weighted sum, ``(size, n)``, of the field ``(n_cells, n)``."""
        values: NDArray[np.float64] = self._weights @ fields[self.field][self._cells]
        return values
