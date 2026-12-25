"""A simulated case's state as data: times, meshes, grids and units.

What a :class:`~apex.core.case_state.CaseStateReader` gives, with no I/O: the times a run
wrote a state at (:class:`StateTime`), its cells (:class:`CaseMesh`), a corner-point grid's
geometry (:class:`CornerGrid`, for the consumers that need one), a deck's unit system
(:class:`UnitSystem`), and the one conversion of a unit to SI (:func:`to_si`).

Arrays are in the units the simulator wrote (each simulator's own); a reader
states each array's unit, and :func:`to_si` converts one for a consumer that needs SI.

Shapes: grid arrays are ``(n_x, n_y, n_z)`` in Eclipse (F) order, i fastest; cell arrays
``(n_cells,)``, in the simulator's own (active) order.
"""

import datetime as dt
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "DEFAULT_BYTES_PER_VALUE",
    "SI_UNITS",
    "CaseMesh",
    "CornerGrid",
    "ReferencePack",
    "StateAt",
    "StateOutput",
    "StateTime",
    "UnitSystem",
    "describe_state_time",
    "parse_state_times",
    "same_instant",
    "state_output_bytes",
    "state_window",
    "to_si",
]

#: A time a consumer reads a state at: a date (the run's calendar
#: day) or a number of seconds since the run's start (``StateTime.seconds``).
StateAt = dt.date | float

#: Text that is a number: seconds when it is a field time.
_NUMBER = re.compile(r"[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?")


def parse_state_times(labels: Sequence[str]) -> list[StateAt]:
    """Return field-time labels as dates (ISO) or as seconds (numbers), never a mix.

    A label that reads as a number is seconds since the run's start
    (finite, not negative); any other must be an ISO date (``YYYY-MM-DD``). Eight digits that
    are a valid date in ISO's basic form (``20200101``) are refused as ambiguous.

    Raises
    ------
    ValueError
        If a label is neither, a number is negative or not finite, or the labels mix dates
        and seconds.
    """
    found: list[StateAt] = []
    for label in labels:
        text = str(label).strip()
        if re.fullmatch(r"\d{8}", text) and _compact_date(text):
            # ISO's basic form, which date.fromisoformat reads (and field times once meant):
            # ambiguous with seconds, so neither is guessed.
            raise ValueError(
                f"{label!r} reads both as the date {text[:4]}-{text[4:6]}-{text[6:]} and as "
                f"seconds: write the date as {text[:4]}-{text[4:6]}-{text[6:]}, or the seconds "
                f"with a decimal point ({text}.0)"
            )
        if _NUMBER.fullmatch(text):
            seconds = float(text)
            if not math.isfinite(seconds) or seconds < 0:
                raise ValueError(f"{label!r}: seconds since the run's start must be >= 0")
            found.append(seconds)
        else:
            try:
                found.append(dt.date.fromisoformat(text))
            except ValueError:
                raise ValueError(
                    f"{label!r} is neither an ISO date nor a number of seconds"
                ) from None
    kinds = {isinstance(t, dt.date) for t in found}
    if len(kinds) > 1:
        raise ValueError(
            "the times mix ISO dates and seconds: give all as dates or all as seconds since "
            "the run's start"
        )
    return found


def _compact_date(text: str) -> bool:
    """Whether eight digits are a valid date in ISO's basic form (``YYYYMMDD``)."""
    try:
        dt.date(int(text[:4]), int(text[4:6]), int(text[6:]))
    except ValueError:
        return False
    return True


def state_window(time: StateAt, start: dt.datetime | None) -> tuple[float, float]:
    """Return the seconds ``[low, high)`` since ``start`` in which a state answers ``time``.

    A date asks for its day (``start`` needed); seconds for their millisecond, as the
    readers round a state's seconds to the millisecond before dating it.

    Raises
    ------
    ValueError
        If ``time`` is a date and there is no ``start``.
    """
    if isinstance(time, dt.date):
        if start is None:
            raise ValueError(f"{time.isoformat()} is a date, and the run has no start date")
        low = (dt.datetime.combine(time, dt.time()) - start).total_seconds()
        return low, low + 86400.0
    return time - 0.0005, time + 0.0005


def same_instant(a: float, b: float) -> bool:
    """Whether two times in seconds are equal to the millisecond (see :func:`state_window`)."""
    return round(a * 1000.0) == round(b * 1000.0)


def describe_state_time(time: StateAt) -> str:
    """Return a time for messages: an ISO date, or ``<seconds> s``."""
    return time.isoformat() if isinstance(time, dt.date) else f"{time:.15g} s"


@dataclass(frozen=True)
class StateTime:
    """One state a run wrote.

    Attributes
    ----------
    index
        The simulator's own number of the output: the report step for Eclipse-format runs.
        Two states on one day are two entries with their own indices.
    seconds
        The time since the run's start (s), or ``None`` when the run's files do not state
        its start.
    date
        The state's date when the run has a calendar, else ``None``.
    """

    index: int
    seconds: float | None
    date: dt.date | None

    def describe(self) -> str:
        """Return the time for messages: its date, else its seconds, with its index."""
        if self.date is not None:
            return f"{self.date.isoformat()} (output {self.index})"
        if self.seconds is not None:
            return f"{self.seconds:g} s (output {self.index})"
        return f"output {self.index}"


@dataclass(frozen=True)
class CaseMesh:
    """A case's cells: what every reader gives.

    Attributes
    ----------
    cells
        The number of (active) cells the state arrays hold.
    centres
        ``(cells, 3)``: each cell's x, y and depth or z (m).
    volumes
        ``(cells,)``: each cell's bulk volume (m³).
    dims
        ``(n_x, n_y, n_z)`` of a structured grid, ``None`` for an unstructured mesh.
    active
        ``(n_x * n_y * n_z,)`` in Eclipse (F) order: which of a structured grid's cells the
        arrays hold; ``None`` for an unstructured mesh (its arrays hold every cell, in the
        simulator's own order).
    """

    cells: int
    centres: NDArray[np.float64]
    volumes: NDArray[np.float64]
    dims: tuple[int, int, int] | None = None
    active: NDArray[np.bool_] | None = None

    @property
    def structured(self) -> bool:
        """Whether the mesh is a structured grid (``dims`` given)."""
        return self.dims is not None


@dataclass(frozen=True)
class StateOutput:
    """What a simulator's runs will write for a state reader, known before any run.

    A simulator's answer to the states a consumer asks for: the size of the
    fields its reader gives, and whether its mesh is a structured grid for this case (a
    per-case answer, for a reader that cannot declare ``structured_mesh`` for every case).

    Attributes
    ----------
    cells
        The fields' size: ``n_x * n_y * n_z`` of a structured grid, else the mesh's cells
        (:attr:`CaseMesh.cells`).
    structured
        Whether the reader's :class:`CaseMesh` of this case is a structured grid.
    notes
        What the simulator could not check before the run (its input's expressions, say):
        the reader tells a missing state after the run.
    bytes_per_value
        About how many bytes the runs' files take per value of one field at one written
        state, the format's overhead included (the folders' added size, an
        estimate stated in ``apex validate``'s plan); ``None``: not known, and
        :data:`DEFAULT_BYTES_PER_VALUE` is assumed.
    """

    cells: int
    structured: bool
    notes: tuple[str, ...] = ()
    bytes_per_value: float | None = None


#: The bytes per value assumed when a simulator states none: a 64-bit float.
DEFAULT_BYTES_PER_VALUE = 8.0


def state_output_bytes(cells: int, fields: int, states: int, bytes_per_value: float) -> int:
    """Return about how many bytes one run's state files add for the field snapshots.

    ``cells x fields x states x bytes_per_value``, rounded up. It is an
    estimate: a simulator may write more arrays or states than are read (its template
    decides), and compression may make the files smaller.

    Raises
    ------
    ValueError
        If a count is negative or ``bytes_per_value`` is not positive and finite.
    """
    if min(cells, fields, states) < 0:
        raise ValueError("cells, fields and states must not be negative")
    if not (math.isfinite(bytes_per_value) and bytes_per_value > 0):
        raise ValueError(f"bytes_per_value must be positive and finite, not {bytes_per_value}")
    return math.ceil(cells * fields * states * bytes_per_value)


@dataclass(frozen=True)
class CornerGrid:
    """A corner-point grid's geometry in SI units (the capability ``corner_geometry``).

    Attributes
    ----------
    shape
        ``(n_x, n_y, n_z)``.
    actnum
        ``(n_x, n_y, n_z)``: whether each cell is active.
    top, bottom
        ``(n_x, n_y, n_z)``: each cell's top and base depth (m, positive down), the means
        of its four upper and four lower corners; defined for inactive cells too.
    centres
        ``(n_x, n_y, n_z, 3)``: each cell's x, y and depth (m), the means of its eight
        corners.
    boxes
        ``(n_x, n_y, n_z, 4)``: the horizontal extent of each cell's corners, ``x_min,
        x_max, y_min, y_max`` (m).
    volume
        ``(n_x, n_y, n_z)``: each cell's bulk volume (m³).
    """

    shape: tuple[int, int, int]
    actnum: NDArray[np.bool_]
    top: NDArray[np.float64]
    bottom: NDArray[np.float64]
    centres: NDArray[np.float64]
    boxes: NDArray[np.float64]
    volume: NDArray[np.float64]

    @property
    def active_columns(self) -> NDArray[np.bool_]:
        """``(n_x, n_y)``: whether each column has an active cell."""
        out: NDArray[np.bool_] = self.actnum.any(axis=2)
        return out

    def active(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return a grid array's values ``(n_x, n_y, n_z, ...)`` over the active cells.

        In the simulators' active order, F (i fastest): ``(n_active, ...)``.
        """
        flat = values.reshape(int(np.prod(self.shape)), -1, order="F")
        out: NDArray[np.float64] = flat[self.actnum.ravel(order="F")]
        return out.reshape((-1, *values.shape[3:]))


@dataclass(frozen=True)
class UnitSystem:
    """A deck's unit system, as factors to SI (Pa, kg/m³, m, and m³ of reservoir volume).

    ``temperature`` is the deck's temperature unit (``"C"`` or ``"F"``), which is not a
    factor (an offset too): convert it with :func:`to_si`.
    """

    name: str
    pressure: float
    density: float
    length: float
    volume: float
    temperature: str = "C"


#: The deck phases, in the order readers give them.
_PHASES = ("oil", "water", "gas")


@dataclass(frozen=True, eq=False)
class ReferencePack:
    """What a case predicted by a field surrogate takes from its deck runs.

    A field surrogate predicts state fields (pressures, saturations, ...), not the grid,
    the deck's units or the arrays every member shares; a predicted case
    (``apex.simulation.predicted_case.PredictedCase``) takes those from here, in the units
    the deck wrote them.

    Attributes
    ----------
    grid
        The corner-point geometry (SI); its ``actnum`` fixes the active cells.
    unit_system
        The deck's unit system.
    phases
        The deck's phases, in the order oil, water, gas.
    statics
        ``{name: (n_active,)}``: the INIT arrays equal in every deck run of the build
        (member-independent), as written.
    start
        The initial restart's date (ISO), the runs' start.
    initial
        ``{name: (n_active,)}``: the initial restart's arrays, as written.
    initial_equal
        Whether ``initial`` holds arrays equal in every run (a build's pack leaves out the
        others): then it is every member's exact initial state (an exact baseline); else a
        predicted case predicts its initial state like any other.
    field_times
        The model's field times (ISO dates), in order.
    differing
        The names of the INIT arrays that differed between the runs, or that some lacked.
    inputs
        The names of the values the build gave its decks (the model's inputs); none when not
        recorded. Whatever else a deck reads was the same in every run.
    constant_inputs
        ``{name: (size,)}``, those of ``inputs`` that were equal in every run, with their
        values: the runs say nothing of their effect, so they hold for those values only.

    Raises
    ------
    ValueError
        If an array is not one value per active cell, a phase is unknown or out of order,
        or a time is not an ISO date.
    """

    grid: CornerGrid
    unit_system: UnitSystem
    phases: tuple[str, ...]
    statics: Mapping[str, NDArray[np.float64]]
    start: str
    initial: Mapping[str, NDArray[np.float64]]
    initial_equal: bool
    field_times: tuple[str, ...]
    differing: tuple[str, ...] = ()
    inputs: tuple[str, ...] = ()
    constant_inputs: Mapping[str, NDArray[np.float64]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Check the arrays, phases and times; keep read-only copies of the arrays."""
        phases = tuple(self.phases)
        if not phases or [p for p in _PHASES if p in phases] != list(phases):
            raise ValueError(
                f"a reference pack's phases must be some of {', '.join(_PHASES)}, in that "
                f"order, not {phases}"
            )
        n_active = int(np.count_nonzero(self.grid.actnum))
        arrays: dict[str, dict[str, NDArray[np.float64]]] = {"statics": {}, "initial": {}}
        for what, given in (("statics", self.statics), ("initial", self.initial)):
            for name, values in given.items():
                array = np.array(values, dtype=np.float64, copy=True).reshape(-1)
                if array.size != n_active:
                    raise ValueError(
                        f"a reference pack's {what} array {name} has {array.size} values, the "
                        f"grid {n_active} active cells"
                    )
                array.flags.writeable = False
                arrays[what][str(name)] = array
        constant = {
            str(n): np.array(v, dtype=np.float64, copy=True).reshape(-1)
            for n, v in self.constant_inputs.items()
        }
        for array in constant.values():
            array.flags.writeable = False
        object.__setattr__(self, "constant_inputs", constant)
        times = (self.start, *self.field_times)
        for time in times:
            try:
                dt.date.fromisoformat(str(time))
            except ValueError:
                raise ValueError(f"a reference pack's time {time!r} is not an ISO date") from None
        object.__setattr__(self, "phases", phases)
        # Plain dicts of read-only arrays, not mapping proxies: a pack is pickled with the
        # surrogate simulator that process executors ship to their workers.
        object.__setattr__(self, "statics", arrays["statics"])
        object.__setattr__(self, "initial", arrays["initial"])
        object.__setattr__(self, "initial_equal", bool(self.initial_equal))
        object.__setattr__(self, "start", str(self.start))
        object.__setattr__(self, "field_times", tuple(str(t) for t in self.field_times))

    @property
    def active(self) -> NDArray[np.bool_]:
        """``(n_x * n_y * n_z,)`` in Eclipse (F) order: which cells are active."""
        out: NDArray[np.bool_] = np.asarray(self.grid.actnum, dtype=bool).ravel(order="F")
        return out

    @property
    def n_cells(self) -> int:
        """The grid's cells, active or not: a whole-grid field's size."""
        return int(np.prod(self.grid.shape))

    @property
    def n_active(self) -> int:
        """The active cells: a static or restart array's size."""
        return int(np.count_nonzero(self.grid.actnum))


#: Each unit's conversion to SI, ``(factor, offset)``: ``SI = value * factor + offset``.
#: The factors of the deck unit systems are those the readers have always used (bar
#: 1e5 Pa, psia 6894.757293168361 Pa, ...), so a conversion is bit-identical to theirs.
SI_UNITS: Mapping[str, tuple[float, float]] = MappingProxyType(
    {
        # Dimensionless: fractions (saturations, porosity, net-to-gross).
        "1": (1.0, 0.0),
        # Pressure.
        "Pa": (1.0, 0.0),
        "bar": (1.0e5, 0.0),
        "psia": (6894.757293168361, 0.0),
        "atm": (101325.0, 0.0),
        # Density.
        "kg/m3": (1.0, 0.0),
        "lb/ft3": (16.018463373960138, 0.0),
        "g/cm3": (1000.0, 0.0),
        # Length.
        "m": (1.0, 0.0),
        "ft": (0.3048, 0.0),
        "cm": (0.01, 0.0),
        # Volume (at reservoir conditions, as Eclipse's RPORV).
        "m3": (1.0, 0.0),
        "bbl": (0.158987294928, 0.0),
        "cm3": (1.0e-6, 0.0),
        # Temperature (K).
        "K": (1.0, 0.0),
        "C": (1.0, 273.15),
        "F": (1.0 / 1.8, 459.67 / 1.8),
        # Permeability (m²).
        "m2": (1.0, 0.0),
        "mD": (9.869233e-16, 0.0),
        # Surface volume rates (m³/s at standard conditions; a well's rates W3).
        "sm3/s": (1.0, 0.0),
        "sm3/day": (1.0 / 86400.0, 0.0),
        # Reservoir volume rates (m³/s at reservoir conditions; WVPR, WVIR).
        "rm3/s": (1.0, 0.0),
        "rm3/day": (1.0 / 86400.0, 0.0),
    }
)


def to_si(values: NDArray[np.float64], unit: str | None) -> NDArray[np.float64]:
    """Return ``values`` in SI from ``unit`` (a key of :data:`SI_UNITS`).

    A pure factor is applied alone, never with a zero offset added, so that a conversion is
    bit-identical to ``values * factor`` (adding 0.0 would turn -0.0 into 0.0).

    Raises
    ------
    ValueError
        If the unit is not known (``None``: the reader cannot state it), naming the known.
    """
    if unit is None or unit not in SI_UNITS:
        raise ValueError(
            f"no conversion to SI from {unit!r} (known: {', '.join(SI_UNITS)}); the array is "
            "as its simulator wrote it"
        )
    factor, offset = SI_UNITS[unit]
    out: NDArray[np.float64] = values * factor
    if offset:
        out = out + offset
    return out
