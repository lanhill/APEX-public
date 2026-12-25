"""One member's case as a field surrogate predicts it.

:class:`PredictedCase` is a :class:`~apex.core.case_state.CornerGeometryReader` over a
surrogate's predicted state fields for one member: what the geophysical forward model
(``GeophysicsModel.forecast_reader``) reads of a deck run, without a deck run. What a
field surrogate does not predict comes from a :class:`~apex.domain.case_state.ReferencePack`
of the deck runs it was built from:

- **Geometry, units and phases** are the pack's (deck units, as a deck run's reader states
  them: :func:`~apex.simulation.eclipse_files.deck_unit`).
- **Fields** are whole-grid, in Eclipse (F) order (a surrogate's state fields); the reader
  returns their active cells, ``field[pack.active]``, as :class:`CaseStateReader` defines.
- **Static arrays** come from the member's state where declared (``static_from_state``, e.g.
  ``PORO`` from the state variable ``poro``), else from the pack where they were equal in
  every deck run (member-independent); any other is refused (:class:`ConfigError`), never
  guessed from one run.
- **The initial state** is the pack's when its initial restarts were equal in every run
  (an exact baseline); else the member's predicted fields at that date, if predicted.
- **Saturations are measured, not changed**: the case state settles them as a deck run's
  (a derived phase 1 minus the others, each clipped to [0, 1], the sum normalised), so
  within the allowance a predicted case forecasts exactly what a deck run with the same
  arrays does. How far they move is counted (cells moved by more than :data:`ON_SIMPLEX`,
  the largest change, a sum's deficit or excess included). A value more than
  :data:`~apex.simulation.geophysics.SATURATION_SLACK` (a deck run's own round-off
  allowance) outside 0 to 1, or a sum of the clipped values more than it off 1, is the
  surrogate's artefact and stops the run
  (:class:`~apex.core.errors.SurrogateFieldError`), never dropping the member. So do a
  value that is not finite, every phase predicted and a cell with no fluid, a negative
  pressure or pore volume, and a density that is not positive where its phase is present.
- **Static arrays from the state** are rounded to float32, as a deck's INIT holds them:
  this matches the INIT when the deck template writes the state with at least float32
  precision.

Shapes: fields ``(n_x * n_y * n_z, n_times)`` in F order; cell arrays ``(n_active,)``.
"""

import datetime as dt
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import ClassVar

import numpy as np
from numpy.typing import ArrayLike, NDArray

from apex.core.case_state import MissingState, check_region
from apex.core.errors import ConfigError, SurrogateFieldError
from apex.domain.case_state import (
    CaseMesh,
    CornerGrid,
    ReferencePack,
    StateTime,
    UnitSystem,
    parse_state_times,
)
from apex.domain.surrogate import field_time_position
from apex.simulation.eclipse_files import deck_unit
from apex.simulation.geophysics import SATURATION_SLACK

__all__ = [
    "DENSITY_NAMES",
    "ON_SIMPLEX",
    "SATURATION_NAMES",
    "SURROGATE_STOP_REMEDIES",
    "SUSPECT_CHANGE",
    "PredictedCase",
    "SaturationProjection",
    "limits_advice",
    "member_name",
]


type Array = NDArray[np.float64]

#: Each phase's saturation array.
SATURATION_NAMES = {"oil": "SOIL", "water": "SWAT", "gas": "SGAS"}

#: Each phase's density array.
DENSITY_NAMES = {"oil": "OIL_DEN", "water": "WAT_DEN", "gas": "GAS_DEN"}

#: Predicted arrays that are never negative (a pressure in the deck's absolute unit).
_NON_NEGATIVE = ("PRESSURE", "RPORV")

#: A saturation moved by at most this is on the simplex (round-off, e.g. of float32
#: predictions): not counted as projected.
ON_SIMPLEX = 1e-6

#: A saturation moved by more than this makes the prediction suspect: a refusal that mixes
#: predicted and static quantities is then the surrogate's (``predicted_geophysics``).
SUSPECT_CHANGE = 1e-4

#: What a user can do when a member's predicted fields stop the run.
#: Only what works on this path: a resume keeps the run's model and
#: configuration, and a refit is refused when data are computed from the fields.
SURROGATE_STOP_REMEDIES = (
    "The run stops at its last checkpoint; resuming it would predict the same. What you "
    "can do: check the model on more runs of the case it was built on (apex surrogate "
    "check MODEL --against FLOW_CASE, the "
    "build's [case] config_file, which has no [geophysics]); build a better one (more "
    "training runs in its [design]) and start a new run with it; if the run lets the "
    'surrogate extrapolate ([surrogate] outside = "surrogate"), this member may lie outside '
    'the model\'s training domain: start a new run with outside = "simulator", so that '
    "such members are run by the simulator; or start a new run without [surrogate], by the "
    "simulator alone."
)


def _with_derived(predicted: Sequence[Array], *, derived: bool) -> list[Array]:
    """Return the predicted phases, and the one not predicted as 1 minus them."""
    raw = list(predicted)
    return [*raw, 1.0 - np.sum(raw, axis=0)] if derived else raw


def _beyond_deck(raw: Sequence[Array]) -> NDArray[np.bool_]:
    """Return the cells beyond a deck run's allowance, by its own comparisons.

    (``v <= 1 + slack``, ``v >= -slack``, ``|sum of the clipped - 1| <= slack``), so that the
    boundary values agree to the last bit.
    """
    total = np.sum([np.clip(v, 0.0, 1.0) for v in raw], axis=0)
    outside = np.any([(v > 1.0 + SATURATION_SLACK) | (v < -SATURATION_SLACK) for v in raw], axis=0)
    return np.asarray(outside | (np.abs(total - 1.0) > SATURATION_SLACK), dtype=np.bool_)


def limits_advice(setting: str | None, *, cures: bool) -> str:
    """Say what a surrogate's limits of 0 to 1 on its saturations do for a stopped run.

    A run stopped by the bound tells how to turn the limits on.

    Parameters
    ----------
    setting
        The model option that turns them on; ``""`` when they are on already; ``None``
        (nothing is said) when the model has none.
    cures
        Whether the saturations would pass with the predicted ones held within 0 to 1.
    """
    if setting is None:
        return ""
    if not cures:
        return (
            "The model's limits of 0 to 1 on its saturations "
            + ("are on already and do" if not setting else "would")
            + " not cure this stop: they hold each predicted saturation by itself, and these "
            f"would still have a sum more than {SATURATION_SLACK:g} off 1. "
        )
    if not setting:
        return (
            "The model's limits of 0 to 1 on its saturations are on already, but were not "
            "applied to this value (a model may leave alone the cells that were equal in every "
            "training run). "
        )
    return (
        "Clipping is therefore your choice, and off by default. To go on with this surrogate, "
        f"turn on its limits of 0 to 1: set {setting} in the options of the build's "
        "[surrogate], give the build a new name (and output_dir, if it has one), and build it "
        'from the runs the model already has: [design] plan = "snapshots", snapshots_file = the '
        "first build's snapshots.npz, and runs_file = a JSON file with the ids of its training "
        'and held_out runs ("Several models from the same runs" in docs/surrogates.md). No '
        "simulator run is needed. Then start a new run with the new model. Its summary says how "
        "many values the limits changed and by how much; if that is a lot, the model is too far "
        "off for these data. The limits do not cure saturations whose sum is more than "
        f"{SATURATION_SLACK:g} off 1: the run still stops for those. "
    )


class SaturationProjection:
    """What the projection of one date's predicted saturations changed.

    Attributes
    ----------
    cells
        The active cells any phase's saturation moved in.
    largest
        The largest change of a saturation (a derived phase's included).
    """

    __slots__ = ("cells", "largest")

    def __init__(self, cells: int, largest: float) -> None:
        self.cells = cells
        self.largest = largest


def member_name(member_id: int) -> str:
    """Name a member in messages: ``member 3``, or ``the mean model`` (a negative id)."""
    return "the mean model" if member_id < 0 else f"member {member_id}"


class PredictedCase:
    """A member's predicted case as a corner-point case-state reader (see the module).

    Parameters
    ----------
    pack
        The deck runs' reference pack.
    fields
        ``{name: (n_x * n_y * n_z, len(times))}``: the member's predicted fields, whole
        grid in F order (inactive cells' values are not read).
    times
        The fields' columns, ISO dates among the pack's field times.
    state
        The member's state ``{variable: values}``, for ``static_from_state``.
    static_from_state
        ``{static array: state variable}``: the static arrays that are the member's own;
        a variable's values are whole-grid (F order) or one per active cell.
    member_id
        The member, for messages.
    limits_setting
        The option that holds the surrogate's saturations within 0 to 1, for the stop's
        message (:func:`limits_advice`).

    Raises
    ------
    ConfigError
        If a field is not one value per grid cell at each time, or a time is not one of the
        pack's field times.
    """

    capabilities: ClassVar[frozenset[str]] = frozenset({"corner_geometry"})

    def __init__(
        self,
        pack: ReferencePack,
        fields: Mapping[str, ArrayLike],
        times: Sequence[str],
        *,
        state: Mapping[str, ArrayLike] | None = None,
        static_from_state: Mapping[str, str] | None = None,
        member_id: int = 0,
        limits_setting: str | None = None,
    ) -> None:
        self.pack = pack
        self._limits_setting = limits_setting
        self.member_id = int(member_id)
        self._who = member_name(self.member_id)
        self._case = Path(f"predicted {self._who}")
        self._state = dict(state or {})
        self._from_state = dict(static_from_state or {})
        # By place on the time axis, not by spelling (as the surrogate's domain compares them).
        known = {field_time_position(t) for t in pack.field_times}
        labels = [str(t) for t in times]
        try:
            unknown = [t for t in labels if field_time_position(t) not in known]
        except ValueError as error:
            raise ConfigError(f"{self._case.name}: {error}") from error
        if unknown:
            raise ConfigError(
                f"{self._case.name}: {', '.join(unknown)} are not field times of the reference "
                f"pack ({', '.join(pack.field_times) or 'none'})"
            )
        self._fields: dict[str, Array] = {}
        for name, values in fields.items():
            array = np.asarray(values, dtype=np.float64)
            if array.shape != (pack.n_cells, len(labels)):
                raise ConfigError(
                    f"{self._case.name}: the predicted field {name} is {array.shape}, not "
                    f"(the grid's {pack.n_cells} cells, {len(labels)} times)"
                )
            self._fields[str(name).upper()] = array
        start = dt.date.fromisoformat(pack.start)
        # The pack serves its start date when every run began alike: an exact baseline.
        exact = pack.initial_equal
        # Every label is one of the pack's, so a date (the pack's times are ISO dates).
        parsed = parse_state_times(labels)
        columns = {d: j for j, d in enumerate(parsed) if isinstance(d, dt.date)}
        dates = sorted(set(columns) | ({start} if exact else set()))
        #: Each state's column of the fields; ``None``: the pack's initial restart.
        self._columns: dict[int, int | None] = {}
        found = []
        for index, date in enumerate(dates):
            seconds = float((date - start).days) * 86400.0
            found.append(StateTime(index, seconds, date))
            self._columns[index] = None if exact and date == start else columns[date]
        self._times = tuple(found)
        self._checked: dict[int, dict[str, Array]] = {}
        #: Each predicted state's projection of its saturations, by date.
        self.projections: dict[dt.date, SaturationProjection] = {}

    # -- CaseStateReader ---------------------------------------------------------------

    @property
    def case(self) -> Path:
        """The member's name, for messages (no files exist)."""
        return self._case

    def regions(self) -> tuple[str, ...]:
        """Return no names: a predicted case is one region."""
        return ()

    def mesh(self, region: str | None = None) -> CaseMesh:
        """Return the pack's active cells: their centres and volumes (SI), and its shape."""
        grid = self.corner_geometry(region)
        return CaseMesh(
            cells=self.pack.n_active,
            centres=grid.active(grid.centres),
            volumes=grid.active(grid.volume).reshape(-1),
            dims=grid.shape,
            active=self.pack.active,
        )

    def static_names(self, region: str | None = None) -> frozenset[str]:
        """Return the static arrays the case has: the member's own and the pack's shared."""
        check_region(self._case, (), region)
        return frozenset(self.pack.statics) | frozenset(self._from_state)

    def static(self, name: str, region: str | None = None) -> Array:
        """Return a static array over the active cells (deck units).

        Raises
        ------
        ConfigError
            If the array is neither declared to come from the member's state nor equal in
            every deck run of the pack (every member would lack it), or the member lacks
            the declared variable, or its values are not one per cell.
        """
        check_region(self._case, (), region)
        if name in self._from_state:
            variable = self._from_state[name]
            if variable not in self._state:
                raise ConfigError(
                    f"{self._case.name}: the static array {name} comes from the state variable "
                    f"{variable!r}, which the member does not have"
                )
            values = np.asarray(self._state[variable], dtype=np.float64).reshape(-1)
            if values.size == self.pack.n_cells:
                values = values[self.pack.active]
            elif values.size != self.pack.n_active:
                raise ConfigError(
                    f"{self._case.name}: the state variable {variable!r} has {values.size} "
                    f"values, not the grid's {self.pack.n_cells} cells or {self.pack.n_active} "
                    f"active cells (for the static array {name})"
                )
            # As a deck's INIT holds it (written in float32): a member's static array reads the
            # same from its state as from its run's files.
            return values.astype(np.float32).astype(np.float64)
        if name in self.pack.statics:
            return np.array(self.pack.statics[name], dtype=np.float64, copy=True)
        raise ConfigError(
            f"{self._case.name}: the static array {name} is neither declared to come from the "
            "member's state nor equal in every deck run of the reference pack; declare its "
            "state variable, or rebuild the pack from runs that share it"
        )

    def times(self, region: str | None = None) -> tuple[StateTime, ...]:
        """Return the predicted states (and the pack's initial one), in date order."""
        check_region(self._case, (), region)
        return self._times

    def names(self, time: StateTime, region: str | None = None) -> frozenset[str]:
        """Return the names of the arrays at ``time``."""
        check_region(self._case, (), region)
        if self._column(time) is None:
            return frozenset(self.pack.initial)
        return frozenset(self._fields)

    def at_step(self, step: int) -> StateTime:
        """Return the state with index ``step``.

        Raises
        ------
        MissingState
            If there is none.
        """
        if not 0 <= step < len(self._times):
            raise MissingState(f"{self._case.name} has no state {step}")
        return self._times[step]

    def state(
        self,
        time: StateTime,
        names: Sequence[str],
        region: str | None = None,
        *,
        skip_missing: bool = False,
    ) -> dict[str, Array]:
        """Return the arrays ``names`` at ``time`` over the active cells (deck units).

        Predicted saturations are the projected ones (module).

        Raises
        ------
        MissingState
            If the case has no state with ``time``'s index.
        ConfigError
            If an array is neither predicted nor in the pack's initial restart (unless
            ``skip_missing``): every member would lack it.
        SurrogateFieldError
            If a predicted value is not finite, or a saturation's projection moves it
            beyond the round-off allowance.
        """
        check_region(self._case, (), region)
        column = self._column(time)
        if column is None:
            source: Mapping[str, Array] = self.pack.initial
            where = f"the reference pack's initial restart ({self.pack.start})"
        else:
            source = self._predicted(time, column)
            where = f"the surrogate's fields at {time.describe()}"
        absent = [n for n in names if n not in source]
        if absent and not skip_missing:
            raise ConfigError(f"{self._case.name}: {where} has no {', '.join(absent)}")
        return {n: np.array(source[n], dtype=np.float64, copy=True) for n in names if n in source}

    def unit(self, name: str) -> str | None:
        """Return an array's deck unit, as a deck run's reader states it."""
        return deck_unit(name, self.pack.unit_system)

    def reached(self) -> StateTime | None:
        """Return the last state: a predicted case ends where its fields do."""
        last = self._times[-1] if self._times else None
        return None if last is None else StateTime(-1, last.seconds, last.date)

    # -- CornerGeometryReader ----------------------------------------------------------

    @property
    def unit_system(self) -> UnitSystem:
        """The pack's deck unit system."""
        return self.pack.unit_system

    @property
    def phases(self) -> tuple[str, ...]:
        """The pack's deck phases."""
        return self.pack.phases

    def corner_geometry(self, region: str | None = None) -> CornerGrid:
        """Return the pack's grid (SI)."""
        check_region(self._case, (), region)
        return self.pack.grid

    # -- the projection ----------------------------------------------------------------

    @property
    def projected_cells(self) -> int:
        """The cells moved by more than :data:`ON_SIMPLEX`, summed over the dates read so far."""
        return sum(p.cells for p in self.projections.values())

    @property
    def largest_change(self) -> float:
        """The largest change of a saturation by the projection over the dates read so far."""
        return max((p.largest for p in self.projections.values()), default=0.0)

    @property
    def suspect(self) -> bool:
        """Whether the saturations moved more than round-off (:data:`SUSPECT_CHANGE`)."""
        return self.largest_change > SUSPECT_CHANGE

    def from_pack(self, date: dt.date) -> bool | None:
        """Whether the state at ``date`` is the pack's initial restart, not a prediction.

        ``None`` when the case has no state at ``date``.
        """
        found = [self._columns[t.index] is None for t in self._times if t.date == date]
        return found[0] if found else None

    def _column(self, time: StateTime) -> int | None:
        if time.index not in self._columns:
            raise MissingState(f"{self._case.name} has no state {time.describe()}")
        return self._columns[time.index]

    def _predicted(self, time: StateTime, column: int) -> dict[str, Array]:
        """Return every predicted array at ``column`` over the active cells, checked once."""
        if column in self._checked:
            return self._checked[column]
        active = self.pack.active
        arrays = {name: np.ascontiguousarray(f[active, column]) for name, f in self._fields.items()}
        bad = sorted(name for name, a in arrays.items() if not np.isfinite(a).all())
        if bad:
            raise SurrogateFieldError(
                f"{self._case.name} at {time.describe()}: the surrogate predicts values that are "
                f"not finite in {', '.join(bad)}.\nWhy the run stops: no geophysical data can be "
                "computed from them, and they are the surrogate's error, not the member's "
                "physics; dropping the member would bias the ensemble. " + SURROGATE_STOP_REMEDIES,
                (self.member_id,),
            )
        assert time.date is not None  # a predicted case's states are dated
        self._measure(arrays, time.date)
        self._refuse_negative(arrays, time)
        self._checked[column] = arrays
        return arrays

    def _refuse_negative(self, arrays: Mapping[str, Array], time: StateTime) -> None:
        """Refuse a negative pressure or pore volume, or a density not positive where read.

        A density is read only where its phase is present (a restart may hold anything for
        an absent phase); a derived phase is present where the others sum below 1.

        Raises
        ------
        SurrogateFieldError
            Naming the array and its smallest value.
        """
        checked: dict[str, NDArray[np.bool_]] = {}
        for name in _NON_NEGATIVE:
            if name in arrays:
                checked[name] = arrays[name] < 0
        saturations = {p: arrays[SATURATION_NAMES[p]] for p in self.pack.phases
                       if SATURATION_NAMES[p] in arrays}  # fmt: skip
        for phase, name in DENSITY_NAMES.items():
            if name not in arrays or phase not in self.pack.phases:
                continue
            if phase in saturations:
                present = saturations[phase] > 0
            elif len(saturations) == len(self.pack.phases) - 1:
                present = np.sum(list(saturations.values()), axis=0) < 1.0
            else:
                present = np.ones(arrays[name].shape, dtype=bool)
            checked[name] = present & ~(arrays[name] > 0)
        bad = sorted(name for name, b in checked.items() if b.any())
        if bad:
            worst = ", ".join(f"{n} {float(arrays[n][checked[n]].min()):.4g}" for n in bad)
            raise SurrogateFieldError(
                f"{self._case.name} at {time.describe()}: the surrogate predicts values out of "
                f"range ({worst}).\nWhy the run stops: no simulator run gives a negative "
                "pressure or pore volume, or a density that is not positive where its phase "
                "is; it is the surrogate's error, not the member's physics, and dropping the "
                "member would bias the ensemble. " + SURROGATE_STOP_REMEDIES,
                (self.member_id,),
            )

    def _measure(self, arrays: Mapping[str, Array], date: dt.date) -> None:
        """Measure how far the case state will settle the predicted saturations (module).

        The values are not changed here: the case state settles them as it does a deck
        run's (:meth:`~apex.simulation.geophysics.CaseState.flow_state`: a derived phase is
        1 minus the others, each is clipped to [0, 1], and the sum normalised), so a
        prediction within its allowance forecasts exactly what a deck run with the same
        arrays would. Only the deck's phases take part; with more than one phase not
        predicted nothing is measured (the forward model refuses the state, as a deck
        run's).

        Raises
        ------
        SurrogateFieldError
            If a saturation lies outside 0 to 1, or the clipped ones' sum off 1, by more
            than the deck's allowance (with a message saying which, where, why and what
            can be done), or, every phase
            predicted, an active cell holds no fluid (each saturation 0 or below).
        """
        written = [p for p in self.pack.phases if SATURATION_NAMES[p] in arrays]
        derived = [p for p in self.pack.phases if p not in written]
        if not written or len(derived) > 1:
            return
        raw = _with_derived([arrays[SATURATION_NAMES[p]] for p in written], derived=bool(derived))
        clipped = [np.clip(v, 0.0, 1.0) for v in raw]
        total = np.sum(clipped, axis=0)
        names = [SATURATION_NAMES[p] for p in written + derived]
        if not derived and not (total > 0).all():
            # Normalising cannot place fluid in an empty cell, and gravity would read no
            # fluid mass there: refused, whatever the allowance.
            bad = ~(total > 0)
            cell = int(np.flatnonzero(bad)[0])
            values = ", ".join(
                f"{n} = {float(v[cell]):.4g}" for n, v in zip(names, raw, strict=True)
            )
            raise SurrogateFieldError(
                f"{self._who} at {date.isoformat()}: the surrogate's predicted "
                f"saturations are all 0 or below in {int(np.count_nonzero(bad))} of "
                f"{bad.size} active cells, so those cells hold no fluid (e.g. cell "
                f"{self._cell(cell)}: {values}).\n"
                "Why the run stops: a cell must hold some fluid; scaling the saturations to add "
                "up to 1 cannot put fluid into an empty cell, and the seismic and gravity data "
                "computed from the prediction would be wrong there. " + SURROGATE_STOP_REMEDIES,
                (self.member_id,),
            )
        settled = [v / total for v in clipped]
        # A sum's deficit or excess counts in full (beyond the allowance the case state
        # would not normalise it, so it would not be moved but read as it is).
        change = np.maximum(
            np.max([np.abs(a - b) for a, b in zip(settled, raw, strict=True)], axis=0),
            np.abs(total - 1.0),
        )
        cells = int(np.count_nonzero(change > ON_SIMPLEX))
        largest = float(change.max()) if change.size else 0.0
        self.projections[date] = SaturationProjection(cells, largest)
        # The limit, as a deck run's (CaseState.flow_state): a value
        # more than SATURATION_SLACK outside 0 to 1, or a sum of the clipped values more
        # than it off 1, stops the run; within it the case state clips and normalises (a
        # value 0.02 above 1 with its sum 0.02 above 1 moves by up to about 0.04 then).
        outside = np.max([np.maximum(np.maximum(v - 1.0, -v), 0.0) for v in raw], axis=0)
        off = np.maximum(outside, np.abs(total - 1.0))
        if np.any(_beyond_deck(raw)):
            held = [np.clip(v, 0.0, 1.0) for v in raw[: len(written)]]
            cures = not np.any(_beyond_deck(_with_derived(held, derived=bool(derived))))
            raise SurrogateFieldError(
                self._beyond(
                    date,
                    names,
                    raw,
                    off,
                    derived=bool(derived),
                    cures=cures,
                ),
                (self.member_id,),
            )

    def _cell(self, active: int) -> str:
        """Return an active cell's grid indices ``(i, j, k)``, from 1, for messages."""
        grid = self.pack.grid
        cells = np.flatnonzero(np.asarray(grid.actnum).ravel(order="F"))
        if active >= cells.size:
            return f"{active + 1} of the active cells"
        i, j, k = np.unravel_index(int(cells[active]), grid.shape, order="F")
        return f"({int(i) + 1}, {int(j) + 1}, {int(k) + 1})"

    def _beyond(
        self,
        date: dt.date,
        names: Sequence[str],
        raw: Sequence[Array],
        off: Array,
        *,
        derived: bool,
        cures: bool,
    ) -> str:
        """Explain predicted saturations beyond the allowance.

        Which it is (a value outside 0 to 1, or a sum other than 1), for which phase, the
        worst value and its cell, how many active cells are beyond the allowance, why the
        run stops and what can be done. ``off``: each active cell's value outside 0 to 1, or
        clipped sum off 1, whichever is larger.
        """
        n_active = int(off.size)
        beyond = int(np.count_nonzero(off > SATURATION_SLACK))
        # The cell furthest off: the one that stopped the run, described as it is.
        at = int(np.argmax(off))
        here = np.array([float(v[at]) for v in raw])
        # How far each phase lies outside [0, 1] there; a derived phase (1 minus the
        # others) is outside when the predicted ones add up to more than 1.
        outside = np.maximum(np.maximum(here - 1.0, -here), 0.0)
        if float(outside.max()) > SATURATION_SLACK:
            phase = int(np.argmax(outside))
            name = names[phase]
            what = f"are outside 0 to 1: worst {name} = {here[phase]:.4g} in cell {self._cell(at)}"
            if derived and phase == len(names) - 1:
                what += f" ({name} is 1 minus the predicted saturations)"
        else:
            values = ", ".join(f"{n} = {v:.4g}" for n, v in zip(names, here, strict=True))
            clipped = float(np.clip(here, 0.0, 1.0).sum())
            what = (
                f"do not add up to 1: worst sum {clipped:.4g} in cell {self._cell(at)} "
                f"({values}"
                + ("; values below 0 or above 1 counted as 0 or 1" if (outside > 0).any() else "")
                + ")"
            )
        return (
            f"{self._who} at {date.isoformat()}: the surrogate's predicted "
            f"saturations {what}. {beyond} of {n_active} active cells are off by more "
            f"than {SATURATION_SLACK:g}.\n"
            f"Why the run stops: within {SATURATION_SLACK:g} the saturations are clipped to "
            "0 to 1 and scaled to add up to 1, as a simulator run's are (the solver's own "
            "round-off); beyond it the prediction is too far off to compute seismic or "
            "gravity data from, and clipping it would hide the error. "
            + limits_advice(self._limits_setting, cures=cures)
            + SURROGATE_STOP_REMEDIES
        )
