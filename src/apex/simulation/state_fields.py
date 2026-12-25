"""State fields of a simulated case, as field keys: field surrogates' snapshots.

A surrogate build with ``[case] fields = ["PRESSURE", "SWAT"]`` and ``field_times`` wraps the
simulator in a :class:`~apex.simulation.geophysics.GeophysicsSimulator` with
:class:`StateFieldModel`: the summary keys go to the simulator, and the field keys
``DataKey(time, name, cell)`` are read here from the run's states through the simulator's
case-state reader (which the services choose), by its ``mesh()``, ``times()`` and
``state()`` alone: no corner geometry is needed. The user approved
this core change on 2026-11-02, for the field surrogates.

- **A structured grid** (``CaseMesh.dims``; the deck simulators' Eclipse-format files): each
  field is given on the whole grid ``(nx * ny * nz,)``, in Eclipse (F) order, i fastest;
  inactive cells are 0.
- **An unstructured mesh** (``dims`` ``None``): each field is given over the mesh's cells in
  the reader's own order, with no padding (decision 5: never mapped onto a grid).

Values are as the simulator wrote them, in its units (a deck's pressure in bar
or psia, saturations as fractions). A field time is a date: the state written on it, the
later of two on one day (as geophysics takes them, the summary's report step's last); or a
number of seconds since the run's start (for a run without a calendar):
the state whose ``StateTime.seconds`` equals it to the millisecond, the later of two. A
build's times are all dates or all seconds. ``region`` names the region of a multi-region
case the states are read from (``[case] field_region``); ``None`` is a single region's.

``connectivity_file``: for a surrogate that takes the runs' cells and
faces (``uses_connectivity``), the first run read whose reader gives its ``connectivity``
writes its mesh and cell graph there (``apex.domain.cell_graph.cell_graph_arrays``, a
``.npz`` written whole or not at all); later runs leave it as it is (one mesh for every
run: the snapshots' cell counts are checked per run). A reader that cannot give its faces
leaves no file, and the member's fields stand (logged). A build without fields records the
same file through :class:`CellGraphRecorder`, which wraps the simulator for that alone.
"""

import datetime as dt
import hashlib
import logging
import os
import tempfile
from collections.abc import Collection, Iterable, Mapping, Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from apex.core.case_state import CaseStateReader, CaseStateReaderFactory, ConnectivityReader
from apex.core.errors import ConfigError, SimulationError
from apex.core.simulation import FieldOperator, Simulator
from apex.domain.case_state import (
    CaseMesh,
    StateAt,
    StateTime,
    describe_state_time,
    parse_state_times,
    same_instant,
)
from apex.domain.cell_graph import cell_graph_arrays
from apex.domain.observations import DataKey
from apex.domain.surrogate import field_time_position
from apex.simulation.geophysics import GeophysicsSimulator
from apex.simulation.reference_pack import record_run

__all__ = [
    "CellGraphRecorder",
    "StateFieldModel",
    "StateResponseModel",
    "begin_activity",
    "field_keys",
    "field_response_values",
    "read_activity",
    "read_states",
    "record_activity",
    "record_cell_graph",
    "split_fields",
]

logger = logging.getLogger(__name__)


def field_keys(names: Sequence[str], times: Sequence[str], cells: int) -> tuple[DataKey, ...]:
    """Return the field keys of ``names`` at ``times``, each over ``cells``, field-major.

    Order: field, then time, then cell: the order :func:`split_fields` reads back.
    """
    return tuple(
        DataKey(time, name, cell) for name in names for time in times for cell in range(cells)
    )


def split_fields(
    values: NDArray[np.float64], names: Sequence[str], times: Sequence[str], cells: int
) -> dict[str, NDArray[np.float64]]:
    """Return ``{name: (cells, len(times), n)}`` from values ``(n_field_keys, n)`` in key order."""
    array = np.asarray(values, dtype=np.float64)
    n = array.shape[-1] if array.ndim == 2 else 1
    shaped = array.reshape(len(names), len(times), cells, n)
    return {
        name: np.ascontiguousarray(shaped[i].transpose(1, 0, 2)) for i, name in enumerate(names)
    }


def read_states(
    reader: CaseStateReader,
    mesh: CaseMesh,
    names: Sequence[str],
    times: Mapping[str, StateAt],
    region: str | None = None,
    *,
    wanted: Collection[tuple[str, str]] | None = None,
) -> dict[tuple[str, str], NDArray[np.float64]]:
    """Return the fields ``names`` of a case's states at ``times``, by (time, name).

    Each is ``(nx * ny * nz,)`` on a structured grid, its inactive cells 0, or over an
    unstructured mesh's cells (module docstring). ``mesh`` is the reader's.
    ``wanted`` limits the pairs returned.

    Raises
    ------
    ConfigError
        If a state lacks an array, or has another number of values than the mesh (every
        member's would).
    SimulationError
        If the run ended before a time, or its files are broken (this member).
    """
    active: NDArray[np.bool_] | None = None
    if mesh.dims is not None:
        size = int(np.prod(mesh.dims))
        active = np.ones(size, dtype=bool) if mesh.active is None else mesh.active
    n_cells = mesh.cells if active is None else int(active.sum())
    written = reader.times(region) if region is not None else reader.times()
    full: dict[tuple[str, str], NDArray[np.float64]] = {}
    for time, when in times.items():
        at = _state_at(reader, written, when)
        arrays = (
            reader.state(at, names, region, skip_missing=True)
            if region is not None
            else reader.state(at, names, skip_missing=True)
        )
        for name in names:
            if wanted is not None and (time, name) not in wanted:
                continue
            if name not in arrays:
                raise ConfigError(
                    f"state fields: the state at {time} has no {name}: the simulator must "
                    "write it (for a deck, its RPTRST: e.g. RPTRST BASIC=2 with the "
                    "field's mnemonic)"
                )
            found = np.asarray(arrays[name], dtype=np.float64).reshape(-1)
            if found.size != n_cells:
                raise ConfigError(
                    f"state fields: {name} at {time} has {found.size} values, the mesh "
                    f"{n_cells} active cells (dual porosity, local grids or another "
                    "grid's states are not read)"
                )
            if active is None:
                values = found
            else:
                values = np.zeros(active.size)
                values[active] = found
            full[time, name] = values
    return full


def field_response_values(
    operators: Mapping[str, FieldOperator],
    keys: Sequence[DataKey],
    fields: Mapping[str, NDArray[np.float64]],
    times: Sequence[str],
) -> NDArray[np.float64]:
    """Return ``[[field_responses]]`` data ``(len(keys), n)`` from fields by time.

    ``fields`` are ``{name: (n_cells, n_times, n)}`` at ``times``, a surrogate's prediction or
    a snapshot set's: what :class:`StateResponseModel` computes from a run's states.

    Raises
    ------
    ConfigError
        If a time is not one of ``times``, an index not the operator's, or an operator reads a
        cell the fields lack.
    """
    n = next(iter(fields.values())).shape[2]
    found: dict[tuple[str, str], NDArray[np.float64]] = {}
    at = {field_time_position(t): j for j, t in enumerate(times)}
    for datatype, time in dict.fromkeys((k.datatype, k.time) for k in keys):
        operator = operators[datatype]
        column = at.get(field_time_position(time))
        if column is None:
            raise ConfigError(
                f"field responses: {datatype} is observed at {time}, where the surrogate has no "
                f"fields (it has {', '.join(times)})"
            )
        size = min(fields[name].shape[0] for name in operator.fields)
        if operator.cells.max() >= size:
            raise ConfigError(
                f"field responses: {datatype} reads cell {operator.cells.max()}, the "
                f"surrogate's fields have {size} (counted from 0)"
            )
        read = {name: fields[name][:, column, :] for name in operator.fields}
        found[datatype, time] = operator.apply(read)
    values = np.empty((len(keys), n))
    for row, key in enumerate(keys):
        index = int(key.index or 0)
        if not 0 <= index < operators[key.datatype].size:
            raise ConfigError(f"field responses: {key.datatype} has no value {index}")
        values[row] = found[key.datatype, key.time][index]
    return values


def _check_cells(
    mesh: CaseMesh, operators: Mapping[str, FieldOperator], datatypes: Iterable[str]
) -> None:
    """Refuse an operator's cells that are not active cells of the mesh: they would read 0.

    The grid is every member's, but its active cells may not be (``MINPV``, a porosity of
    0): an inactive cell is this member's failure.
    """
    size = mesh.cells if mesh.dims is None else int(np.prod(mesh.dims))
    for datatype in datatypes:
        cells = operators[datatype].cells
        if cells.max() >= size:
            raise ConfigError(
                f"field responses: {datatype} reads cell {cells.max()}, the run's mesh has "
                f"{size} (counted from 0)"
            )
        if mesh.dims is None or mesh.active is None:
            continue
        if off := int((~np.asarray(mesh.active).reshape(-1)[cells]).sum()):
            raise SimulationError(
                f"field responses: {datatype} reads {off} inactive cell(s) of this run, which "
                "hold no value (if every member fails so, leave them out of its groups)"
            )


class StateResponseModel:
    """Observed fields computed from a run's states: ``[[field_responses]]``.

    A :class:`~apex.core.simulation.CaseFieldModel`, so
    :class:`~apex.simulation.geophysics.GeophysicsSimulator` wraps a deck simulator with it.

    Parameters
    ----------
    operators
        Each observed datatype's operator.
    times
        The times they are observed at: all dates (ISO) or all seconds since the run's start.
    reader
        The simulator's case-state reader; ``None`` reads the Eclipse-format files.

    Raises
    ------
    ConfigError
        If there is no operator, or a time is neither a date nor seconds, or they are mixed.
    """

    def __init__(
        self,
        operators: Mapping[str, FieldOperator],
        times: Sequence[str],
        reader: CaseStateReaderFactory | None = None,
    ) -> None:
        if not operators:
            raise ConfigError("field responses: name at least one")
        self.operators = dict(operators)
        self.reader = reader
        try:
            parsed = parse_state_times(tuple(times))
        except ValueError as error:
            raise ConfigError(
                f"field responses: observed times must be ISO dates or seconds ({error})"
            ) from None
        self._times: dict[str, StateAt] = dict(zip(times, parsed, strict=True))

    def owns(self, key: DataKey) -> bool:
        """Return whether ``key`` is a value of one of the observed fields."""
        return key.index is not None and key.datatype in self.operators

    def forecast(self, case: Path, keys: Sequence[DataKey]) -> NDArray[np.float64]:
        """Return the observed fields' values at ``keys`` from the case's states.

        Raises
        ------
        ConfigError
            If a time or index is none of the observed ones, an operator reads a cell the mesh
            lacks, or a state lacks a field (every member's would).
        SimulationError
            If the run ended before a time, its files are broken, an operator reads a cell
            inactive in it, or a value is not finite (this member).
        """
        reader = self.reader(case) if self.reader is not None else _eclipse_files(case)
        wanted: dict[str, set[str]] = {}
        for key in keys:
            operator = self.operators[key.datatype]
            if key.time not in self._times or not 0 <= int(key.index or 0) < operator.size:
                raise ConfigError(
                    f"field responses: {key.datatype} has no value {key.index} at {key.time} "
                    f"(values 0 to {operator.size - 1}, times {', '.join(self._times)})"
                )
            wanted.setdefault(key.datatype, set()).add(key.time)
        mesh = reader.mesh()
        _check_cells(mesh, self.operators, wanted)
        pairs = {(t, f) for d, at in wanted.items() for t in at for f in self.operators[d].fields}
        times = {t: self._times[t] for t in self._times if any(t == p[0] for p in pairs)}
        states = read_states(reader, mesh, sorted({f for _, f in pairs}), times, wanted=pairs)
        values = {}
        for datatype, at in wanted.items():
            operator = self.operators[datatype]
            for time in at:
                found = operator.apply({f: states[time, f][:, None] for f in operator.fields})
                if not np.isfinite(found).all():
                    raise SimulationError(
                        f"{reader.case.name}: {datatype} at {time} has a value that is not finite"
                    )
                values[datatype, time] = found[:, 0]
        return np.array([values[k.datatype, k.time][int(k.index or 0)] for k in keys])


def _eclipse_files(case: Path) -> CaseStateReader:
    from apex.simulation.eclipse_files import EclipseFiles

    return EclipseFiles(case)


class StateFieldModel:
    """States' arrays at given dates as field keys (module docstring).

    Parameters
    ----------
    names
        The state arrays (``PRESSURE``, ``SWAT``, ``SGAS``, ...).
    times
        The times the states are read at: all dates (ISO, ``YYYY-MM-DD``) or all seconds
        since the run's start (numbers as text).
    cells
        A structured grid's cells ``nx * ny * nz``, or an unstructured mesh's cells.
    reader
        The simulator's case-state reader, chosen by the services; ``None``
        reads the Eclipse-format files.
    structured
        Whether the build's surrogate needs a structured grid (the services' choice, from
        the plugin): an unstructured mesh is then refused, naming the reason.
    region
        The case's region the states are read from (``None``: its only one).
    connectivity_file
        Where the first run read writes its mesh and cell graph (module docstring), when its
        reader gives them; ``None``: not written.
    operators
        The ``[[field_responses]]`` operators that will read the fields: a run in which one of
        their cells is inactive (a 0 in the fields) fails, as in a history match.
    activity_dir
        Where the runs' active cells are recorded, a file per distinct set of them
        (:func:`read_activity`), so that operators chosen later can be checked against runs
        made before; ``None``: not recorded.
    pack_dir
        Where each run is recorded for the surrogate's reference pack
        (``apex.simulation.reference_pack``); ``None``: not recorded.
    pack_required
        Whether a run that gives no such record stops the build.

    Raises
    ------
    ConfigError
        If a time is neither a date nor seconds, the times mix them, or no field is named.
    """

    def __init__(
        self,
        names: Sequence[str],
        times: Sequence[str],
        cells: int,
        reader: CaseStateReaderFactory | None = None,
        *,
        structured: bool = False,
        region: str | None = None,
        connectivity_file: Path | None = None,
        operators: Mapping[str, FieldOperator] | None = None,
        activity_dir: Path | None = None,
        pack_dir: Path | None = None,
        pack_required: bool = False,
    ) -> None:
        if not names:
            raise ConfigError("state fields: name at least one restart array")
        self.names = tuple(str(n).upper() for n in names)
        self.times = tuple(str(t) for t in times)
        self.cells = int(cells)
        self.reader = reader
        self.structured = structured
        self.region = region
        self.connectivity_file = None if connectivity_file is None else Path(connectivity_file)
        self.operators = dict(operators or {})
        self.activity_dir = None if activity_dir is None else Path(activity_dir)
        self.pack_dir = None if pack_dir is None else Path(pack_dir)
        self.pack_required = pack_required
        try:
            parsed = parse_state_times(self.times)
        except ValueError as error:
            raise ConfigError(
                f"state fields: field_times must be ISO dates or seconds ({error})"
            ) from None
        self._times: dict[str, StateAt] = dict(zip(self.times, parsed, strict=True))

    def owns(self, key: DataKey) -> bool:
        """Return whether ``key`` is one of the fields' keys."""
        return key.datatype in self.names and key.index is not None and key.time in self._times

    def _open(self, case: Path) -> CaseStateReader:
        return self.reader(case) if self.reader is not None else _eclipse_files(case)

    def forecast(self, case: Path, keys: Sequence[DataKey]) -> NDArray[np.float64]:
        """Return the fields' values at ``keys`` from the case's states, ``(len(keys),)``.

        Raises
        ------
        ConfigError
            If the mesh is not the one the keys assume (or not a structured grid when the
            surrogate needs one), or a state lacks an array (every member's would: the
            simulator's output must write it).
        SimulationError
            If the run ended before a date, or its files are broken (this member).
        """
        reader = self._open(case)
        region = self.region
        mesh = reader.mesh(region) if region is not None else reader.mesh()
        if mesh.dims is None:
            if self.structured:
                raise ConfigError(
                    f"state fields: {reader.case.name}'s mesh is unstructured, and the build's "
                    "surrogate needs a structured grid (decision 5: never mapped onto "
                    "one)"
                )
            size = mesh.cells
            if size != self.cells:
                raise ConfigError(
                    f"state fields: the run's mesh has {size} cells, the build {self.cells}"
                )
        else:
            size = int(np.prod(mesh.dims))
            if size != self.cells:
                raise ConfigError(
                    f"state fields: the run's grid has {size} cells, the build {self.cells}"
                )
        _check_cells(mesh, self.operators, self.operators)
        if self.activity_dir is not None:
            record_activity(mesh, size, self.activity_dir)
        self._record_connectivity(reader)
        times = sorted({k.time for k in keys})
        fields = read_states(reader, mesh, self.names, {t: self._times[t] for t in times}, region,
                             wanted={(k.time, k.datatype) for k in keys})  # fmt: skip
        if self.pack_dir is not None:  # last: a run whose states cannot be read is no run
            record_run(reader, self.pack_dir, fields, required=self.pack_required)
        return np.array([fields[k.time, k.datatype][int(k.index or 0)] for k in keys])

    def _record_connectivity(self, reader: CaseStateReader) -> None:
        """Write the run's mesh and cell graph to ``connectivity_file`` once (module docstring)."""
        if self.connectivity_file is not None:
            record_cell_graph(reader, self.connectivity_file, self.region)


#: Marks a record of active cells that was kept from the first run on (:func:`begin_activity`).
ACTIVITY_COMPLETE = "from_the_first_run"


def record_activity(mesh: CaseMesh, size: int, folder: Path) -> None:
    """Record a run's active cells in ``folder``: one file per distinct set of them.

    Named by its content, so members that share one, read in parallel, write one file.
    """
    active = (
        np.ones(size, dtype=bool)
        if mesh.dims is None or mesh.active is None
        else np.asarray(mesh.active, dtype=bool).reshape(-1)
    )
    packed = np.packbits(active)
    target = folder / f"{size}_{hashlib.sha256(packed.tobytes()).hexdigest()[:24]}.npy"
    if target.exists():
        return
    folder.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(prefix=".active-", suffix=".npy", dir=folder)
    try:
        with os.fdopen(handle, "wb") as stream:
            np.save(stream, packed, allow_pickle=False)
        os.replace(name, target)
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise


def begin_activity(folder: Path) -> None:
    """State that ``folder`` records every run to come: call it before the first one.

    A build that an earlier version began has runs it did not record, and their inactive
    cells would go unnoticed: without this mark :func:`read_activity` gives nothing.
    """
    folder.mkdir(parents=True, exist_ok=True)
    (folder / ACTIVITY_COMPLETE).touch()


def read_activity(folder: Path) -> NDArray[np.bool_] | None:
    """Return the cells active in every run; ``None``: not recorded, or not for every run.

    Raises
    ------
    ConfigError
        If a record cannot be read, or two are of other grids.
    """
    if not (folder / ACTIVITY_COMPLETE).is_file():
        return None
    common: NDArray[np.bool_] | None = None
    for path in sorted(folder.glob("[0-9]*_*.npy")):
        try:
            size = int(path.name.split("_", 1)[0])
            packed = np.load(path, allow_pickle=False)
            active = np.unpackbits(packed, count=size).astype(bool)
        except (OSError, ValueError, TypeError) as error:
            raise ConfigError(f"cannot read the runs' active cells {path}: {error}") from error
        if common is not None and common.size != active.size:
            raise ConfigError(f"{folder} holds the active cells of runs on two grids")
        common = active if common is None else common & active
    return common


def record_cell_graph(reader: CaseStateReader, target: Path, region: str | None = None) -> None:
    """Write ``reader``'s mesh and cell graph to ``target`` unless it exists (module docstring).

    Nothing is written when the reader does not declare ``connectivity``, or when it cannot
    give its faces (logged: the member stands, and a surrogate that needs the faces refuses
    with its own reason).
    """
    if target.exists() or not isinstance(reader, ConnectivityReader):
        return
    if "connectivity" not in frozenset(getattr(type(reader), "capabilities", ())):
        return  # the method alone is no declared capability
    try:
        mesh = reader.mesh(region) if region is not None else reader.mesh()
        graph = reader.connectivity(region) if region is not None else reader.connectivity()
        arrays = cell_graph_arrays(mesh, graph)
    except (ConfigError, SimulationError, ValueError, OSError, LookupError) as error:
        logger.warning(
            "state fields: %s gives no cell graph (%s); none is recorded",
            reader.case.name,
            error,
        )
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    # Written beside the target and renamed: members read in parallel never see half a file.
    handle, name = tempfile.mkstemp(prefix=".connectivity-", suffix=".npz", dir=target.parent)
    try:
        with os.fdopen(handle, "wb") as stream:
            np.savez(stream, allow_pickle=False, **arrays)
        os.replace(name, target)
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise


class _NoFields:
    """A case-field model that owns no key: :class:`CellGraphRecorder` reads no field."""

    def owns(self, key: DataKey) -> bool:
        """Return ``False``: every key is the wrapped simulator's."""
        return False

    def forecast(self, case: Path, keys: Sequence[DataKey]) -> NDArray[np.float64]:
        """Never called (no key is owned)."""
        raise AssertionError("a cell-graph recorder owns no keys")


class CellGraphRecorder(GeophysicsSimulator):
    """A case-file simulator whose first run read also records its cell graph.

    For a surrogate build without ``[case] fields`` whose plugin takes the runs' cells and
    faces (``uses_connectivity``): every key is the wrapped simulator's, and after a member's
    reading, while its files are still there, the case-state ``reader`` is opened on the
    case and its mesh and cell graph written to ``target`` (:func:`record_cell_graph`; once,
    the first run read). Everything about where and how the run happens is the wrapped
    simulator's, as for :class:`StateFieldModel`'s stack.
    """

    def __init__(self, inner: Simulator, reader: CaseStateReaderFactory, target: Path) -> None:
        super().__init__(inner, _NoFields())
        self.reader = reader
        self.target = Path(target)
        # What executors read of the simulator stays the wrapped one's (its work directories,
        # its members' time limit), so a field-less build runs as it did unwrapped.
        self.needs_work_dir = bool(getattr(inner, "needs_work_dir", False))
        if hasattr(inner, "timeout_s"):
            self.timeout_s = getattr(inner, "timeout_s")  # noqa: B009 (the protocol has none)

    @property
    def stops_at_report_dates(self) -> bool:
        """The wrapped simulator's: a member's stop date reaches it unchanged."""
        return bool(getattr(self.inner, "stops_at_report_dates", False))

    def read(self, case: Path, keys: Sequence[DataKey]) -> NDArray[np.float64]:
        """Return the wrapped simulator's values, recording the cell graph the first time.

        The member never fails for the graph: a case the reader cannot open, or whatever goes
        wrong in reading or writing it, is logged and records none (the next member's may).
        """
        values = super().read(case, keys)
        try:
            if not self.target.exists():
                record_cell_graph(self.reader(case), self.target)
        except Exception as error:  # noqa: BLE001 (a finished simulation is never lost for it)
            logger.warning(
                "state fields: %s cannot be read for its cell graph (%s: %s); none is recorded",
                case.name,
                type(error).__name__,
                error,
            )
        return values


def _by_date(written: Sequence[StateTime]) -> dict[dt.date, StateTime]:
    """Each date's state: the later of two on one day, as geophysics' ``CaseState``.

    The summary's values are its report steps' last (``deck.report_values``), so the later
    state of a day is the one that matches them.
    """
    found: dict[dt.date, StateTime] = {}
    for time in written:
        if time.date is not None:
            found[time.date] = time
    return found


def _state_at(reader: CaseStateReader, written: Sequence[StateTime], time: StateAt) -> StateTime:
    """Return the state at a date or at seconds, or tell whose error its absence is."""
    if isinstance(time, dt.date):
        return _state_on(reader, _by_date(written), time)
    found = [t for t in written if t.seconds is not None and same_instant(t.seconds, time)]
    if found:
        return found[-1]  # the later of two at one millisecond, as of two on one day
    shown = ", ".join(f"{t.seconds:.15g}" for t in written if t.seconds is not None) or "none"
    message = f"{reader.case.name} has no state at {describe_state_time(time)} (written: {shown})"
    reached = reader.reached()
    end = None if reached is None else reached.seconds
    if end is None:
        raise SimulationError(
            f"{message}, and nothing tells how far it ran (if every member fails so, check "
            "that the simulator writes a state at every field time)"
        )
    if end < time and not same_instant(end, time):
        raise SimulationError(f"{message}; the run ended at {end:.15g} s")
    raise ConfigError(f"{message}; the simulator must write a state at every field time")


def _state_on(
    reader: CaseStateReader, states: dict[dt.date, StateTime], date: dt.date
) -> StateTime:
    """Return the state at ``date``, or tell whose error its absence is.

    Raises
    ------
    ConfigError
        If the run reached ``date`` but wrote no state there: its input does not ask for one,
        so every member would fail the same way.
    SimulationError
        If the run ended before ``date`` (this member), or nothing tells how far it ran.
    """
    if date in states:
        return states[date]
    written = ", ".join(d.isoformat() for d in sorted(states)) or "none"
    message = f"{reader.case.name} has no state at {date.isoformat()} (written: {written})"
    reached = reader.reached()
    end = None if reached is None else reached.date
    if end is None:
        raise SimulationError(
            f"{message}, and nothing tells how far it ran (if every member fails so, check "
            "that the simulator writes a state at every field time)"
        )
    if end < date:
        raise SimulationError(f"{message}; the run ended on {end.isoformat()}")
    raise ConfigError(
        f"{message}; the simulator must write a state at every field time (for a deck, "
        "RPTRST BASIC=2 with a report step at each date)"
    )
