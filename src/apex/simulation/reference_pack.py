"""Recording a build's deck runs for its reference pack.

A surrogate that predicts state fields can give geophysical data only with what every deck
run shares: the grid, the units, the phases, the static arrays and the initial state
(:class:`~apex.domain.case_state.ReferencePack`). A build keeps no run's files, so each run
is recorded here while its files exist, by the worker that reads it:

- :func:`record_run` writes ``run_<digest>.json``, a digest of each array in that run and of
  each of its state fields as read (:func:`run_states`), and ``reference.npz``, one run's
  arrays. The fields tell which run of the snapshots a record is of, wherever either is
  copied, whichever version or option made the others, and when only some of the fields or
  times are used;
- :func:`collect_pack` compares the runs of the snapshots, every one of which must be
  recorded: an array is shared when its digest is the same in all. The others are left out:
  a static one (the porosity of a case that estimates it, say) a predicted case takes from
  the member's state (``[geophysics] static_from_state``), an initial state's is predicted.

A run that could not be recorded has no record, so there is no pack ("equal in every run"
could not be told); ``unrecorded_*.txt`` gives the reason. The run itself stands, unless the
pack is required: then the build stops there.
"""

import dataclasses
import datetime as dt
import hashlib
import json
import logging
import os
import tempfile
import zipfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import IO

import numpy as np
from numpy.typing import NDArray

from apex.core.case_state import CaseStateReader, CornerGeometryReader
from apex.core.errors import ConfigError, SimulationError, TransientSimulationError
from apex.domain.case_state import CornerGrid, ReferencePack, StateTime
from apex.domain.reference_pack import (
    PACK_FORMAT,
    reference_pack_arrays,
    reference_pack_from_arrays,
)

__all__ = [
    "CollectedPack",
    "collect_pack",
    "has_record",
    "record_run",
    "recorded_runs",
    "run_states",
    "snapshot_states",
]

logger = logging.getLogger(__name__)

_REFERENCE = "reference.npz"
#: Entries of a pack that are not a run's own (``constant_inputs``: layout 1's, the names).
_BUILDS = frozenset({"format", "inputs", "constant_inputs"})


@dataclass(frozen=True)
class CollectedPack:
    """A build's reference pack, or why there is none.

    Attributes
    ----------
    pack
        The pack, or ``None``.
    reason
        Without a pack, why; with one, ``""``.
    """

    pack: ReferencePack | None
    reason: str = ""


def has_record(folder: Path) -> bool:
    """Return whether ``folder`` records any run."""
    return any(folder.glob("run_*.json"))


def recorded_runs(folder: Path) -> int:
    """Return how many runs ``folder`` records (a run made twice may count twice)."""
    return len(list(folder.glob("run_*.json")))


def run_states(states: Mapping[tuple[str, str], NDArray[np.float64]]) -> dict[str, str]:
    """Return a digest of each of a run's state fields, given by (time, name)."""
    return {f"{time} {name}": _digest(np.asarray(v, "<f8")) for (time, name), v in states.items()}


def snapshot_states(
    fields: Mapping[str, NDArray[np.float64]], times: Sequence[str]
) -> tuple[dict[str, str], ...]:
    """Return each run's :func:`run_states` from snapshots' fields.

    ``fields`` is ``{name: (n_cells, n_times, n_runs)}``.
    """
    n_runs = next(iter(fields.values())).shape[-1] if fields else 0
    return tuple(
        run_states(
            {(t, name): v[:, j, run] for name, v in fields.items() for j, t in enumerate(times)}
        )
        for run in range(n_runs)
    )


def _runs_own[T](arrays: Mapping[str, T]) -> dict[str, T]:
    """Return a record's entries without the pack's layout and what the build adds to it.

    So a record made with an earlier layout of the pack still gives one of the present
    layout: its runs' own arrays are the same in both.
    """
    return {n: v for n, v in arrays.items() if n not in _BUILDS}


def _digest(values: NDArray[np.generic]) -> str:
    array = np.ascontiguousarray(values)
    head = f"{array.dtype.str}{array.shape}".encode()
    return hashlib.sha256(head + array.tobytes()).hexdigest()


def _write(target: Path, write: Callable[[IO[bytes]], None]) -> None:
    """Write ``target`` whole or not at all: members read in parallel write at once."""
    handle, name = tempfile.mkstemp(prefix=".pack-", dir=target.parent)
    try:
        with os.fdopen(handle, "wb") as stream:
            write(stream)
        os.replace(name, target)
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise


def _cells_only(
    names: Sequence[str], read: Callable[[str], NDArray[np.float64]], n_active: int
) -> dict[str, NDArray[np.float64]]:
    """Return the arrays of ``names`` with one number per active cell (not headers, text)."""
    found = {}
    for name in sorted(names):
        try:
            values = read(name)
        except TransientSimulationError:
            raise
        except (SimulationError, ConfigError, ValueError, TypeError):
            continue  # text or logical arrays, which no forward model reads
        if values.size == n_active:
            found[name.upper()] = np.asarray(values, dtype=np.float64).reshape(-1)
    return found


def _start_of(reader: CornerGeometryReader, first: StateTime) -> tuple[dt.date, bool]:
    """Return the run's start date, and whether ``first`` is the state at it."""
    own = getattr(reader, "start_date", None)  # the INIT's, where the reader gives one
    if first.date is not None and first.seconds is not None:
        elapsed = dt.timedelta(days=int(first.seconds // 86400))
        return own or first.date - elapsed, first.seconds == 0.0
    if first.date is not None and first.index == 0:  # output 0 is the initial state
        return own or first.date, own in (None, first.date)
    raise ConfigError("the date its first state gives is not known to be the run's start")


def _pack_of(reader: CornerGeometryReader) -> ReferencePack:
    """Return one run's pack: every static array and its initial restart (none: no arrays)."""
    found = reader.corner_geometry()
    grid = CornerGrid(**{f.name: getattr(found, f.name) for f in dataclasses.fields(CornerGrid)})
    n_active = int(np.count_nonzero(grid.actnum))
    times = reader.times()
    if not times:
        raise ConfigError("it wrote no restart")
    start, initial = _start_of(reader, times[0])
    states: dict[str, NDArray[np.float64]] = {}
    if initial:
        first = times[0]
        states = _cells_only(
            list(reader.names(first)), lambda n: reader.state(first, [n])[n], n_active
        )
    return ReferencePack(
        grid=grid,
        unit_system=reader.unit_system,
        phases=reader.phases,
        statics=_cells_only(list(reader.static_names()), reader.static, n_active),
        start=start.isoformat(),
        initial=states,
        initial_equal=initial,
        field_times=(),
    )


def record_run(
    reader: CaseStateReader,
    folder: Path,
    states: Mapping[tuple[str, str], NDArray[np.float64]],
    *,
    required: bool = False,
) -> None:
    """Record a run in ``folder`` (module docstring); ``states`` are its fields as read.

    Whatever goes wrong is logged and leaves the run without a record, unless ``required``.

    Raises
    ------
    TransientSimulationError
        If its files could not be read for a reason that may not recur: the member is read
        again.
    ConfigError
        If the pack is ``required`` and this run gives none (or is on another grid than an
        earlier one): the build stops, since no later run could mend it.
    """
    try:
        if not isinstance(reader, CornerGeometryReader):
            raise ConfigError("the simulator's results give no corner-point grid")
        arrays = _runs_own(reference_pack_arrays(_pack_of(reader)))
        digests = {name: _digest(v) for name, v in arrays.items()}
        document = {"arrays": digests, "states": run_states(states)}
        text = json.dumps(document, sort_keys=True, indent=1)
        folder.mkdir(parents=True, exist_ok=True)
        if required:
            _refuse_apart(digests, folder)
        name = f"run_{hashlib.sha256(text.encode()).hexdigest()[:24]}.json"
        _write(folder / name, lambda s: _text(s, text))
        if not (folder / _REFERENCE).is_file():
            _write(folder / _REFERENCE, lambda s: np.savez(s, allow_pickle=False, **arrays))
    except TransientSimulationError:
        raise
    except Exception as error:
        reason = f"{reader.case.name}: {error}"
        if required:
            raise ConfigError(f"[case] reference_pack = true cannot be kept: {reason}") from error
        _note_unrecorded(folder, reason)


def _note_unrecorded(folder: Path, reason: str) -> None:
    """Log a reason and leave it in ``folder``, once, not for every run."""
    target = folder / f"unrecorded_{hashlib.sha256(reason.encode()).hexdigest()[:24]}.txt"
    try:
        if target.is_file():
            return
        logger.warning("the surrogate's reference pack: a run is not recorded (%s)", reason)
        folder.mkdir(parents=True, exist_ok=True)
        _write(target, lambda s: _text(s, reason))
    except OSError:
        pass  # logged above; without a record of the run there is no pack either way


def _refuse_apart(digests: Mapping[str, str], folder: Path) -> None:
    """Refuse a run on another grid, in other units or of another start than a recorded one."""
    first = next(iter(sorted(folder.glob("run_*.json"))), None)
    if first is not None:
        apart = _parts_apart([_runs_own(json.loads(first.read_text())["arrays"]), digests])
        if apart:
            raise ConfigError(f"the runs differ in {', '.join(apart)}")


def _text(stream: IO[bytes], text: str) -> None:
    stream.write((text + "\n").encode())


def _parts_apart(runs: Sequence[Mapping[str, str]]) -> list[str]:
    """Return the runs' grid, unit, phase and start entries that are not the same in all."""
    parts = {n for run in runs for n in run if not n.startswith(("static.", "initial."))}
    return sorted(parts - _shared(runs))


def collect_pack(
    folder: Path, field_times: Sequence[str], snapshots: Sequence[Mapping[str, str]]
) -> CollectedPack:
    """Return the reference pack of the snapshots' runs, from their records in ``folder``.

    ``snapshots`` are the runs' fields (:func:`snapshot_states`), some of the recorded ones
    or all; records of other runs give nothing. ``field_times`` are the build's (ISO dates;
    seconds give no pack).

    Raises
    ------
    ConfigError
        If the record is damaged.
    """
    try:
        for time in field_times:
            dt.date.fromisoformat(time)
    except ValueError:
        return CollectedPack(None, "the fields' times are not dates")
    try:
        records = [json.loads(p.read_text()) for p in sorted(folder.glob("run_*.json"))]
        for record in records:
            record["arrays"] = _runs_own(record["arrays"])
        if not records or not snapshots:
            return CollectedPack(None, _unrecorded("no run was recorded for one", folder))
        pairs = sorted(snapshots[0])
        wanted = {tuple(run[p] for p in pairs) for run in snapshots}
        if len(wanted) != len(snapshots):
            # A record of one would pass for the other's.
            return CollectedPack(
                None, "some runs' state fields are equal, so their records are not told apart"
            )
        found: dict[tuple[str | None, ...], list[dict[str, str]]] = {}
        for record in records:
            found.setdefault(tuple(record["states"].get(p) for p in pairs), []).append(
                record["arrays"]
            )
        missing = len(wanted - found.keys())
        if missing:
            what = f"{missing} of {len(wanted)} runs were not recorded for one"
            return CollectedPack(None, _unrecorded(what, folder))
        runs = [arrays for key in wanted for arrays in found[key]]
        if not (folder / _REFERENCE).is_file():
            return CollectedPack(None, "no run's arrays were recorded")
        with np.load(folder / _REFERENCE, allow_pickle=False) as data:
            arrays = _runs_own({name: data[name] for name in data.files})
        reference = {name: _digest(v) for name, v in arrays.items()}
        if not any(record["arrays"] == reference for record in records):
            raise ConfigError(
                f"the runs' record {folder} is damaged: {_REFERENCE} is none of its runs' arrays"
            )
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
        raise ConfigError(f"cannot read the runs' record {folder}: {error}") from error
    apart = _parts_apart([*runs, reference])
    if apart:
        return CollectedPack(None, f"the runs differ in {', '.join(apart)}")
    # The reference is one of the folder's runs, maybe not of these: held to them as well.
    shared = _shared([*runs, reference])
    statics = {k for run in runs for k in run if k.startswith("static.")}
    differing = tuple(sorted(n.removeprefix("static.") for n in statics - shared))
    try:
        pack = reference_pack_from_arrays(
            {n: v for n, v in arrays.items() if n in shared}
            | {"format": np.array(PACK_FORMAT), "inputs": np.array((), dtype=np.str_)}
        )
    except ValueError as error:
        raise ConfigError(f"cannot read the runs' record {folder}: {error}") from error
    return CollectedPack(
        dataclasses.replace(
            pack,
            initial_equal=bool(pack.initial),
            field_times=tuple(field_times),
            differing=differing,
        )
    )


def _unrecorded(what: str, folder: Path) -> str:
    """Return ``what`` with why: a reason left in ``folder``, else the usual ones."""
    notes = sorted(folder.glob("unrecorded_*.txt"))
    if notes:
        return f"{what} ({notes[0].read_text().strip()})"
    return f"{what} (made with reference_pack = false, by an earlier version, or kept elsewhere)"


def _shared(runs: Sequence[Mapping[str, str]]) -> set[str]:
    """Return the arrays every run has with the same digest."""
    first = runs[0]
    return {name for name, digest in first.items() if all(r.get(name) == digest for r in runs)}
