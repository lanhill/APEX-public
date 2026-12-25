"""A reference pack as plain arrays: what its file holds.

:class:`~apex.domain.case_state.ReferencePack` is what a case predicted by a field surrogate
takes from the build's deck runs. :func:`reference_pack_arrays` gives it as named arrays of
numbers and text, and :func:`reference_pack_from_arrays` reads them back: equal packs give
equal arrays. An array is stored in single precision when that loses nothing, as Eclipse-format
files write them.
"""

from collections.abc import Mapping

import numpy as np
from numpy.typing import NDArray

from apex.domain.case_state import CornerGrid, ReferencePack, UnitSystem

__all__ = ["PACK_FORMAT", "reference_pack_arrays", "reference_pack_from_arrays"]

#: The layout's version; any other is refused. 2: the constant inputs' values (1, never
#: released, did not say which inputs its runs had held constant, or not at what values). A
#: build's record of its runs leaves it out: a change of the arrays a run gives needs a
#: number of the record's own.
PACK_FORMAT = 2
_GRID = ("actnum", "top", "bottom", "centres", "boxes", "volume")
_FACTORS = ("pressure", "density", "length", "volume")


def _stored(values: NDArray[np.generic]) -> NDArray[np.generic]:
    """Return ``values`` in single precision when nothing is lost, else as they are."""
    array = np.asarray(values)
    if array.dtype != np.float64:
        return array
    with np.errstate(over="ignore"):
        single = array.astype(np.float32)
    return single if np.array_equal(single, array, equal_nan=True) else array


def reference_pack_arrays(pack: ReferencePack) -> dict[str, NDArray[np.generic]]:
    """Return ``pack`` as named arrays (``allow_pickle=False`` reads them back)."""
    unit = pack.unit_system
    arrays: dict[str, NDArray[np.generic]] = {
        "format": np.array(PACK_FORMAT),
        "shape": np.array(pack.grid.shape, dtype=np.int64),
        "unit_names": np.array([unit.name, unit.temperature]),
        "unit_factors": np.array([getattr(unit, n) for n in _FACTORS], dtype=np.float64),
        "phases": np.array(pack.phases),
        "start": np.array(pack.start),
        "initial_equal": np.array(pack.initial_equal),
        "field_times": np.array(pack.field_times, dtype=np.str_),
        "differing": np.array(pack.differing, dtype=np.str_),
        "inputs": np.array(pack.inputs, dtype=np.str_),
    }
    arrays |= {f"grid.{name}": _stored(getattr(pack.grid, name)) for name in _GRID}
    arrays |= {f"static.{name}": _stored(v) for name, v in pack.statics.items()}
    arrays |= {f"initial.{name}": _stored(v) for name, v in pack.initial.items()}
    arrays |= {f"constant.{name}": _stored(v) for name, v in pack.constant_inputs.items()}
    return arrays


def reference_pack_from_arrays(arrays: Mapping[str, NDArray[np.generic]]) -> ReferencePack:
    """Return the pack of :func:`reference_pack_arrays`' arrays.

    Raises
    ------
    ValueError
        If an array is missing, has another shape than the grid's, or the layout is another one.
    """

    def named(prefix: str) -> dict[str, NDArray[np.float64]]:
        return {
            name.removeprefix(prefix): np.asarray(value, dtype=np.float64)
            for name, value in arrays.items()
            if name.startswith(prefix)
        }

    try:
        version = int(np.asarray(arrays["format"], dtype=np.int64))
        if version != PACK_FORMAT:
            raise ValueError(
                f"a reference pack of layout {version}, not {PACK_FORMAT}: delete the file and "
                "build the surrogate again in its build folder (its runs are kept), then copy or "
                "register it again if this is a copy"
            )
        nx, ny, nz = (int(n) for n in np.asarray(arrays["shape"], dtype=np.int64))
        parts = {name: np.asarray(arrays[f"grid.{name}"]) for name in _GRID}
        name, temperature = (str(v) for v in arrays["unit_names"])
        factors = [float(v) for v in np.asarray(arrays["unit_factors"], dtype=np.float64)]
        if len(factors) != 4:
            raise ValueError("a reference pack's units have four factors")
        phases = tuple(str(p) for p in arrays["phases"])
        start = str(arrays["start"])
        initial_equal = bool(arrays["initial_equal"])
        field_times = tuple(str(t) for t in arrays["field_times"])
        differing = tuple(str(n) for n in arrays["differing"])
        inputs = tuple(str(n) for n in arrays["inputs"])
    except KeyError as error:
        raise ValueError(f"not a reference pack: no array {error}") from None
    shape = (nx, ny, nz)
    for part, tail in (("centres", (3,)), ("boxes", (4,))):
        if parts[part].shape != (*shape, *tail):
            raise ValueError(f"a reference pack's {part} are not its grid's")
    if any(parts[p].shape != shape for p in ("actnum", "top", "bottom", "volume")):
        raise ValueError("a reference pack's grid arrays are not its grid's shape")
    grid = CornerGrid(
        shape=shape,
        actnum=np.asarray(parts["actnum"], dtype=bool),
        top=np.asarray(parts["top"], dtype=np.float64),
        bottom=np.asarray(parts["bottom"], dtype=np.float64),
        centres=np.asarray(parts["centres"], dtype=np.float64),
        boxes=np.asarray(parts["boxes"], dtype=np.float64),
        volume=np.asarray(parts["volume"], dtype=np.float64),
    )
    return ReferencePack(
        grid=grid,
        unit_system=UnitSystem(
            name,
            pressure=factors[0],
            density=factors[1],
            length=factors[2],
            volume=factors[3],
            temperature=temperature,
        ),
        phases=phases,
        statics=named("static."),
        start=start,
        initial=named("initial."),
        initial_equal=initial_equal,
        field_times=field_times,
        differing=differing,
        inputs=inputs,
        constant_inputs=named("constant."),
    )
