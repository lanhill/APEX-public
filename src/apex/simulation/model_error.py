"""Model error characterization: well features and the effective simulator.

The effective simulator ``g(m) + r(m, theta)`` runs a file-based simulator
(:class:`~apex.core.simulation.CaseFileSimulator`: ``opm_flow``, ``eclipse``) and adds the
residuals of a model-error model, whose parameters ``theta`` are a state variable the deck
never sees. This module also reads what the PG-LSTM model (``apex.workflows.model_error``)
needs: the wells' perforations and status from the schedule, and the well-block features
of a run from its INIT, restart and summary files.

Ported from PET-fork
-----------------------
PET module : Examples/.../Brugge/ml_model_error.py (``ModelErrorProd``: schedule
             reading, ``get_props_at_wells``, the input sequences of
             ``initialize_lstm_models``) and simulator/eclipse.py (``add_me_residual``),
             the checkout's working copy
PET commit : 1348861b08314b8b3f3e1ccf886c7c095273e202 (not public)
Reference  : Luo, X. (2026). Dealing with model errors in ensemble-based history
             matching through a LSTM-based network. SPE Europe Subsurface Conference,
             SPE-231898-MS, https://doi.org/10.2118/231898-MS.
Differences: the schedule is read with a general record tokenizer (PET-fork splits
             lines at tabs); SOIL is read when the restart has it (PET-fork fails then);
             files are read with resdata instead of PET-fork's ``misc.ecl``.
"""

import fnmatch
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import cast

import numpy as np
from numpy.typing import NDArray

from apex.core.case_state import (
    CornerGeometryReader,
    MissingState,
    WellControlsReader,
    WellsReader,
)
from apex.core.errors import ConfigError, SimulationError, TransientSimulationError
from apex.core.simulation import (
    SAVED_INPUT_PREFIX,
    BlockStateModel,
    BlockStates,
    BlockStateSimulator,
    CaseFileSimulator,
    DatumInputModel,
    ExtrapolatingModel,
    MemberInput,
    MemberSeries,
    ModelErrorInputs,
    ModelErrorModel,
    SeriesRequest,
    Simulator,
    StateInputModel,
    StepStates,
    extrapolates,
)
from apex.domain.case_state import SI_UNITS, StateTime, to_si
from apex.domain.observations import DataKey
from apex.domain.wells import PHASES, STATIC, WellSchedule, feature_names
from apex.simulation.deck import report_values

__all__ = [
    "INPUT_PREFIX",
    "ONE_ATMOSPHERE",
    "PHASES",
    "RESIDUAL_PREFIX",
    "STATIC",
    "CaseFiles",
    "ModelErrorSimulator",
    "ProducerControls",
    "WellSchedule",
    "feature_names",
    "install_prior_fit",
    "producer_controls",
    "read_schedule",
    "well_features",
    "well_schedules",
]

#: The features that are 0 without oil: :func:`feature_names` keeps them in the layout.
OIL_FEATURES = frozenset(PHASES["oil"])


#: Datatype prefix of the residual keys an effective simulator also answers.
RESIDUAL_PREFIX = "MEC:"
#: Datatype of a model's saved inputs, ``MEC:X<j>:<well>`` (feature ``j`` of a well's
#: inputs at a report time; ``save_inputs``).
INPUT_PREFIX = SAVED_INPUT_PREFIX.removeprefix(RESIDUAL_PREFIX)

#: A quoted item, a record's end ``/`` (also when it ends an item, as in ``100/``), or an
#: item.
_TOKEN = re.compile(r"'[^']*'|/|[^\s/']+")


def _tokens(line: str) -> list[str]:
    """Split a deck line into tokens, dropping a ``--`` comment outside quotes."""
    tokens: list[str] = []
    for token in _TOKEN.findall(line):
        if token.startswith("--"):
            break
        tokens.append(token)
    return tokens


#: Schedule keywords :func:`read_schedule` reads; the others are skipped.
SCHEDULE_KEYWORDS = (
    "COMPDAT", "WCONHIST", "WCONINJH", "WCONPROD", "WCONINJE", "WELOPEN", "TSTEP", "DATES",
)  # fmt: skip


#: Keywords whose ``n*v`` items expand to ``n`` copies of ``v`` (rates the control-aware
#: correction reads); others keep such an item as it is, as before.
_REPEATED_VALUES = frozenset({"WCONHIST", "WCONPROD", "WELTARG"})
#: Keywords of one record, which has no closing ``/`` line.
_SINGLE_RECORD = frozenset({"TSTEP", "WHISTCTL"})


def read_schedule(
    path: Path, keywords: Sequence[str] = SCHEDULE_KEYWORDS
) -> list[tuple[str, list[list[str | None]]]]:
    """Return the schedule's keywords of ``keywords`` (by default :data:`SCHEDULE_KEYWORDS`).

    In order, with their records.

    A record is its items up to ``/``, quotes stripped, with ``n*`` expanded to ``n``
    defaults (``None``); a block ends at a line that starts with ``/``. ``TSTEP`` and
    ``WHISTCTL`` are one record. ``n*v`` items of :data:`_REPEATED_VALUES`' keywords
    expand to ``n`` copies of ``v`` (an unquoted ``*NAME``, a well list, stays as it is).
    Text after a record's ``/`` and ``--`` comments are ignored.
    """
    lines = path.read_text(errors="replace").splitlines()
    result: list[tuple[str, list[list[str | None]]]] = []
    i = 0
    while i < len(lines):
        tokens = _tokens(lines[i])
        i += 1
        if len(tokens) != 1 or tokens[0] not in keywords:
            continue
        keyword = tokens[0]
        records: list[list[str | None]] = []
        record: list[str | None] = []
        while i < len(lines):
            tokens = _tokens(lines[i])
            i += 1
            if not tokens:
                continue
            if tokens[0] == "/" and not record and keyword not in _SINGLE_RECORD:
                break
            ended = False
            for token in tokens:
                if token == "/":
                    records.append(record)
                    record, ended = [], True
                    break
                star = re.fullmatch(r"(\d*)\*(.*)", token)
                if star and keyword == "TSTEP":
                    record.extend([star.group(2)] * int(star.group(1) or 1))
                elif star and not star.group(2):
                    record.extend([None] * int(star.group(1) or 1))
                elif star and star.group(1) and keyword in _REPEATED_VALUES:  # n copies of v
                    record.extend([star.group(2).strip("'")] * int(star.group(1)))
                else:
                    record.append(token.strip("'"))
            if ended and keyword in _SINGLE_RECORD:
                break
        result.append((keyword, records))
    return result


#: Item (0-based) holding the well's status in each well-control keyword.
_STATUS_ITEM = {"WCONHIST": 1, "WCONPROD": 1, "WCONINJH": 2, "WCONINJE": 2, "WELOPEN": 1}


def well_schedules(
    schedule_file: Path | Sequence[Path],
    report_steps: Sequence[int],
    wells: Sequence[tuple[str, str, Sequence[str]]],
) -> list[WellSchedule]:
    """Read each well's perforations and status at the given report steps.

    ``schedule_file`` may be several files, read in order as one schedule (e.g. the deck's
    own SCHEDULE section before its included history). The schedule is walked in order:
    each ``TSTEP`` value and each ``DATES`` record ends a report step (1-based). As in
    Eclipse, ``COMPDAT`` adds connections to a well (a cell named again keeps its place),
    so a well's blocks at a report step are every cell connected so far, open or shut, as
    PET-fork counts them. Its status is that of its last well-control record
    (``WCONHIST``, ``WCONPROD``, ``WCONINJH``, ``WCONINJE``) or well-level ``WELOPEN``. On
    PET-fork's Brugge schedule (every block re-lists every connection) this is its
    reader's ``rpt_idx``-th block.

    Raises
    ------
    ValueError
        If the schedule ends before a report step, or a well has no perforation or status
        there.
    """
    names = {name for name, _, _ in wells}
    cells: dict[str, list[tuple[int, int, int]]] = {}
    status: dict[str, bool] = {}
    snapshots: dict[int, tuple[dict[str, list[tuple[int, int, int]]], dict[str, bool]]] = {}
    wanted, step = set(report_steps), 0

    def advance(n: int) -> None:
        nonlocal step
        for _ in range(n):
            step += 1
            if step in wanted:
                snapshots[step] = ({w: list(c) for w, c in cells.items()}, dict(status))

    files = [schedule_file] if isinstance(schedule_file, Path) else list(schedule_file)
    for keyword, records in (entry for file in files for entry in read_schedule(file)):
        if keyword == "COMPDAT":
            for record in records:
                if record and record[0] in names:
                    if len(record) < 5 or any(v is None for v in record[1:5]):
                        # Defaulted I, J (the WELSPECS location) or K1, K2 are not read.
                        raise ValueError(
                            f"COMPDAT of {record[0]} defaults its I, J, K1 or K2; give them "
                            "explicitly for the model-error model's well blocks"
                        )
                    i, j, k1, k2 = (int(str(v)) for v in record[1:5])
                    connected = cells.setdefault(str(record[0]), [])
                    connected += [
                        (i, j, k) for k in range(k1, k2 + 1) if (i, j, k) not in connected
                    ]
        elif keyword in _STATUS_ITEM:
            item = _STATUS_ITEM[keyword]
            for record in records:
                # Cell or completion items (0 counts as a default, as in Eclipse): a
                # connection's status, not the well's.
                if keyword == "WELOPEN" and any(v not in (None, "0") for v in record[2:]):
                    continue  # its cell stays one of the well's blocks
                if record and record[0] in names:
                    # A defaulted status (1*) is OPEN, Eclipse's default.
                    value = record[item] if len(record) > item else None
                    status[str(record[0])] = value is None or value.lower() == "open"
        elif keyword == "TSTEP":
            advance(len(records[0]) if records else 0)
        else:  # DATES: one report step per date
            advance(len(records))
    missing = sorted(wanted - set(snapshots))
    if missing:
        raise ValueError(
            f"{files[-1].name} has {step} report steps; report steps {missing} are beyond"
        )
    result = []
    for name, kind, outputs in wells:
        per_step: list[list[tuple[int, int, int]]] = []
        opened: list[bool] = []
        for s in report_steps:
            step_cells, step_status = snapshots[s]
            if not step_cells.get(name):
                raise ValueError(f"{name} has no COMPDAT perforation at report step {s}")
            if name not in step_status:
                raise ValueError(f"{name} has no well-control status at report step {s}")
            per_step.append(step_cells[name])
            opened.append(step_status[name])
        union: list[tuple[int, int, int]] = []
        for c in per_step:
            union += [b for b in c if b not in union]
        perforated = np.array([[b in c for b in union] for c in per_step], dtype=bool)
        result.append(
            WellSchedule(name, kind, tuple(outputs), tuple(union), perforated, np.array(opened))
        )
    return result


#: One atmosphere, the BHP limit OPM Flow and Eclipse give a history-matching producer
#: (``WCONHIST``) unless ``WELTARG`` sets one, in each unit system's pressure unit:
#: 101325 Pa in bar and in psia (6894.757293168 Pa).
ONE_ATMOSPHERE = {"metric": 1.01325, "field": 101325.0 / 6894.757293168}
#: The schedule keywords :func:`producer_controls` reads.
_CONTROL_KEYWORDS = ("WCONHIST", "WCONPROD", "WELTARG", "WHISTCTL", "TSTEP", "DATES")
#: The history control modes :func:`producer_controls` supports.
SUPPORTED_HISTORY_CONTROLS = ("LRAT",)


@dataclass(frozen=True)
class ProducerControls:
    """A history producer's liquid-rate target and BHP floor at each report step.

    Attributes
    ----------
    name
        The well.
    liquid_target
        ``(n_steps,)``: its ``WCONHIST`` oil plus water rate at each report step, in the
        deck's surface rate unit (sm3/day or stb/day); 0 while it has none.
    bhp_floor
        ``(n_steps,)``: its BHP limit, one atmosphere in the deck's pressure unit.
    """

    name: str
    liquid_target: NDArray[np.float64]
    bhp_floor: NDArray[np.float64]


def producer_controls(
    schedule_file: Path | Sequence[Path],
    report_steps: Sequence[int],
    producers: Sequence[str],
    *,
    unit_system: str,
    history_control: Sequence[str] = (),
) -> list[ProducerControls]:
    """Read each history producer's liquid-rate target and BHP floor by report step.

    The schedule is
    walked as :func:`well_schedules` walks it. A producer's target at a report step is the
    oil plus water rate (items 4 and 5) of its last ``WCONHIST`` record; its BHP floor is
    one atmosphere, OPM Flow's and Eclipse's limit of a ``WCONHIST`` producer
    (:data:`ONE_ATMOSPHERE`). Fails closed: anything else that could change either is
    refused rather than guessed.

    Parameters
    ----------
    schedule_file
        The schedule's files, in order (as :func:`well_schedules`).
    report_steps
        1-based report steps.
    producers
        The producers' names.
    unit_system
        ``"metric"`` or ``"field"``: the deck's, for the floor's value.
    history_control
        The deck's ``WHISTCTL`` modes (its first item), in order, taken to precede these
        files' records (the deck sets it before including its history, as Brugge's; the
        deck's reader refuses one after a ``WCONHIST`` it can read); a ``WHISTCTL`` in the
        files is read in place too. A mode other than ``NONE`` overrides every
        ``WCONHIST`` record's control mode.

    Raises
    ------
    ValueError
        If the unit system is neither; a producer's effective control mode is not one of
        :data:`SUPPORTED_HISTORY_CONTROLS`; a producer has a ``WCONPROD`` record (prediction
        controls) or a ``WELTARG`` record (a changed target or limit), or is matched by a
        well-name pattern in one; a record names a well list (``*LIST``); a rate is not a
        number (a template expression); or the schedule ends before a report step.
    """
    if unit_system not in ONE_ATMOSPHERE:
        raise ValueError(
            f"the deck's unit system must be metric or field for the BHP floor, got {unit_system!r}"
        )
    floor = ONE_ATMOSPHERE[unit_system]
    names = set(producers)
    modes = [str(m).upper() for m in history_control]
    overriding: str | None = next((m for m in reversed(modes) if m != "NONE"), None)
    target: dict[str, float] = {}
    snapshots: dict[int, dict[str, float]] = {}
    wanted, step = set(report_steps), 0

    def advance(n: int) -> None:
        nonlocal step
        for _ in range(n):
            step += 1
            if step in wanted:
                snapshots[step] = dict(target)

    def number(value: str | None, what: str) -> float:
        if value is None:
            return 0.0  # a defaulted rate is 0 (Eclipse's default)
        try:
            return float(value)
        except ValueError:
            raise ValueError(
                f"{what} is {value!r}, not a number (a template expression?)"
            ) from None

    def named(record: list[str | None]) -> str | None:
        """Return the producer a record names, exactly or by a well-name pattern."""
        well = str(record[0]) if record and record[0] is not None else ""
        if well in names:
            return well
        if well.startswith("*"):
            # A well list (WLIST) may hold producers: its members are not read here.
            raise ValueError(f"a {keyword} record names the well list {well!r}, not read")
        if any(c in well for c in "*?"):
            matches = sorted(p for p in names if fnmatch.fnmatchcase(p, well))
            return matches[0] if matches else None
        return None

    files = [schedule_file] if isinstance(schedule_file, Path) else list(schedule_file)
    keyword = ""
    for keyword, records in (
        entry for file in files for entry in read_schedule(file, _CONTROL_KEYWORDS)
    ):
        if keyword == "WHISTCTL":
            mode = records[0][0] if records and records[0] else None
            overriding = None if mode is None or str(mode).upper() == "NONE" else str(mode).upper()
        elif keyword == "WCONHIST":
            for record in records:
                well = named(record)
                if well is None:
                    continue
                if any(c in str(record[0]) for c in "*?"):
                    raise ValueError(f"WCONHIST names {well} by the pattern {record[0]!r}")
                own = record[2] if len(record) > 2 else None
                mode = overriding or (str(own).upper() if own is not None else "ORAT")
                if mode not in SUPPORTED_HISTORY_CONTROLS:
                    raise ValueError(
                        f"{well} is history-controlled by {mode} (WCONHIST or WHISTCTL); "
                        f"only {', '.join(SUPPORTED_HISTORY_CONTROLS)} is supported"
                    )
                oil = number(record[3] if len(record) > 3 else None, f"{well}'s WCONHIST ORAT")
                water = number(record[4] if len(record) > 4 else None, f"{well}'s WCONHIST WRAT")
                target[well] = oil + water
        elif keyword in ("WCONPROD", "WELTARG"):
            for record in records:
                well = named(record)
                if well is not None:
                    raise ValueError(
                        f"{well} has a {keyword} record ({' '.join(str(v) for v in record)}): "
                        "only WCONHIST history controls with the default BHP limit are read"
                    )
        elif keyword == "TSTEP":
            advance(len(records[0]) if records else 0)
        else:  # DATES: one report step per date
            advance(len(records))
    missing = sorted(wanted - set(snapshots))
    if missing:
        raise ValueError(
            f"{files[-1].name} has {step} report steps; report steps {missing} are beyond"
        )
    return [
        ProducerControls(
            name,
            np.array([snapshots[s].get(name, 0.0) for s in report_steps], dtype=np.float64),
            np.full(len(report_steps), floor),
        )
        for name in producers
    ]


class CaseFiles:
    """Reads one simulated case's INIT, restart and summary files (ECLIPSE format).

    The INIT and restarts are read through a case-state reader: the
    Eclipse-format reader (:class:`~apex.simulation.eclipse_files.EclipseFiles`) unless the
    services chose another for the simulator; arrays stay in the deck's units, by report
    step (``BlockStates``). The grid's active indices and the summary are read here.
    """

    def __init__(self, case: Path, reader: CornerGeometryReader | None = None) -> None:
        from resdata.grid import Grid  # optional dependency (the reservoir extra)
        from resdata.summary import Summary

        from apex.simulation.eclipse_files import EclipseFiles

        self.case = case
        try:
            self.grid = Grid(f"{case}.EGRID")
            self.files: CornerGeometryReader = EclipseFiles(case) if reader is None else reader
            self.summary = Summary(str(case))
        except TransientSimulationError:
            raise  # retried by the executors as it is (an I/O error, a stale file handle)
        # The reader's own SimulationError (an unreadable INIT, an unknown unit system) is
        # told as before: this member's grid, INIT or summary cannot be read.
        except (OSError, ValueError, SimulationError) as error:
            raise SimulationError(
                f"cannot read the grid, INIT or summary of {case}: {error}"
            ) from error
        self._vectors: dict[str, NDArray[np.float64]] = {}

    @property
    def label(self) -> str:
        """The case's name, for messages (``BlockStates``)."""
        return self.case.name

    def active(self, block: tuple[int, int, int] | int) -> int:
        """Return the active index of a 1-based block, ``-1`` if inactive."""
        if not isinstance(block, tuple):
            raise SimulationError(
                f"{self.case.name}: a deck's well block is (i, j, k), not {block}"
            )
        i, j, k = block
        return int(self.grid.get_active_index(ijk=(i - 1, j - 1, k - 1)))

    def static(self, name: str) -> NDArray[np.float64]:
        """Return an INIT array over the active cells."""
        return self.files.static(name)

    def restart(self, step: int) -> dict[str, NDArray[np.float64]]:
        """Return the dynamic arrays at report step ``step``."""
        # Straight to the step (no other restart, nor any date, is read), as before.
        try:
            time = self.files.at_step(step)
        except MissingState:
            raise SimulationError(
                f"{self.case.name} has no restart at report step {step} (the deck needs "
                "RPTRST BASIC=2 DEN, so that restarts hold the densities)"
            ) from None
        names = ("PRESSURE", "SOIL", "SWAT", "SGAS", "OIL_DEN", "WAT_DEN", "GAS_DEN")
        arrays = self.files.state(time, names, skip_missing=True)
        if "PRESSURE" not in arrays:
            raise SimulationError(f"{self.case.name}: no PRESSURE at report step {step}")
        if "SOIL" not in arrays:  # PET-fork: the unwritten saturation is 1 - the others
            others = [arrays[n] for n in ("SWAT", "SGAS") if n in arrays]
            saturation = np.sum(others, axis=0) if others else np.zeros_like(arrays["PRESSURE"])
            arrays["SOIL"] = 1.0 - saturation
        return arrays

    def wbhp(self, well: str, step: int) -> float:
        """Return the well's bottom-hole pressure at report step ``step``."""
        return self.well_vector("WBHP", well, step)

    def well_vector(self, keyword: str, well: str, step: int) -> float:
        """Return a well's summary vector ``keyword`` at report step ``step``.

        Raises
        ------
        SimulationError
            If the summary has no such vector.
        """
        key = f"{keyword}:{well}"
        if not self.summary.has_key(key):
            raise SimulationError(f"summary {self.case.name} has no {key}")
        if key not in self._vectors:
            self._vectors[key] = report_values(self.summary, key)
        # report_values follows report_dates, which start at the summary's first report.
        return float(self._vectors[key][step - self.summary.first_report])

    def report_dates(self, steps: Sequence[int]) -> list[str]:
        """Return the ISO dates of report steps (1-based)."""
        dates = list(self.summary.report_dates)
        first = int(self.summary.first_report)
        if min(steps) < first or max(steps) - first >= len(dates):
            raise SimulationError(
                f"{self.case.name} reports steps {first} to {first + len(dates) - 1}, "
                f"not {min(steps)} to {max(steps)}"
            )
        return [dates[s - first].isoformat()[:10] for s in steps]


#: The metric deck units model error's networks were fitted in (the deck's units,
#: never converted), for a reader of another simulator (the user's
#: choice of 2026-11-21: GEOS and PFLOTRAN write SI, converted to these).
METRIC_FEATURE_UNITS = {
    **dict.fromkeys(("PRESSURE", "WBHP"), "bar"),
    **dict.fromkeys(("OIL_DEN", "WAT_DEN", "GAS_DEN"), "kg/m3"),
    **dict.fromkeys(("DX", "DY", "DZ"), "m"),
    **dict.fromkeys(("PERMX", "PERMY", "PERMZ"), "mD"),
    **dict.fromkeys(("PORO", "SWAT", "SGAS", "SOIL"), "1"),
}
#: The metric deck units of a well's summary vectors (what the
#: lab's forecasting model reads through ``well_controls``); ``WMCTL``, a code, is never
#: converted.
METRIC_WELL_UNITS = {
    **dict.fromkeys(("WBHP", "WTHP"), "bar"),
    **dict.fromkeys(("WOPR", "WWPR", "WGPR", "WLPR", "WWIR", "WGIR", "WOIR"), "sm3/day"),
    **dict.fromkeys(("WVPR", "WVIR"), "rm3/day"),
}


class ReaderBlockStates:
    """A :class:`BlockStates` over any case-state reader with wells.

    What model error reads of one member's run, by report step, from a :class:`WellsReader`:
    the static arrays, the restart's dynamic arrays (``SOIL`` filled as ``CaseFiles`` fills
    it, ``1 - SWAT - SGAS``), the wells' bottom-hole pressures and the report dates. With
    ``metric`` every array is converted from the unit its reader states to the metric deck
    units of :data:`METRIC_FEATURE_UNITS` (a simulator that writes SI); without it, the
    arrays are as written (an Eclipse-format deck's own units, never converted), so that
    the features are those ``CaseFiles`` gives, byte for byte.
    """

    def __init__(self, reader: WellsReader, *, metric: bool = False) -> None:
        self.reader = reader
        self.metric = metric

    @property
    def label(self) -> str:
        """The case's name, for messages."""
        return self.reader.case.name

    def _converted(self, name: str, values: NDArray[np.float64]) -> NDArray[np.float64]:
        if not self.metric:
            return values
        target = METRIC_FEATURE_UNITS.get(name)
        if target is None:
            return values
        unit = self.reader.unit(name)
        if unit == target:
            return values
        try:
            si = to_si(np.asarray(values, dtype=np.float64), unit)
        except ValueError as error:  # an unstated or unknown unit (to_si)
            raise SimulationError(f"{self.label}: {name}: {error}") from error
        factor, offset = SI_UNITS[target]
        return np.ascontiguousarray((si - offset) / factor)

    def active(self, block: tuple[int, int, int] | int) -> int:
        """Return a well block's index into the arrays, ``-1`` if inactive."""
        return self.reader.block_cell(block)

    def static(self, name: str) -> NDArray[np.float64]:
        """Return a static array over the state's cells (converted with ``metric``)."""
        return self._converted(name, self.reader.static(name))

    def restart(self, step: int) -> dict[str, NDArray[np.float64]]:
        """Return the dynamic arrays at report step ``step`` (converted with ``metric``)."""
        try:
            time = self.reader.at_step(step)
        except MissingState:
            raise SimulationError(
                f"{self.label} has no state at report step {step} (the run must write "
                "pressure, saturations and densities at every report step)"
            ) from None
        return self._dynamic(time, f"report step {step}")

    def _dynamic(self, time: StateTime, where: str) -> dict[str, NDArray[np.float64]]:
        names = ("PRESSURE", "SOIL", "SWAT", "SGAS", "OIL_DEN", "WAT_DEN", "GAS_DEN")
        arrays = self.reader.state(time, names, skip_missing=True)
        if "PRESSURE" not in arrays:
            raise SimulationError(f"{self.label}: no PRESSURE at {where}")
        # Converted as read; the filled SOIL is a fraction already (no reader states its unit).
        arrays = {name: self._converted(name, values) for name, values in arrays.items()}
        if "SOIL" not in arrays:  # as CaseFiles: the unwritten saturation is 1 - the others
            others = [arrays[n] for n in ("SWAT", "SGAS") if n in arrays]
            saturation = np.sum(others, axis=0) if others else np.zeros_like(arrays["PRESSURE"])
            arrays["SOIL"] = 1.0 - saturation
        return arrays

    def wbhp(self, well: str, step: int) -> float:
        """Return the well's bottom-hole pressure at report step ``step``."""
        try:
            time = self.reader.at_step(step)
        except MissingState:
            raise SimulationError(f"{self.label} has no state at report step {step}") from None
        value = np.array([self.reader.bottom_hole_pressure(well, time)], dtype=np.float64)
        return float(self._converted("WBHP", value)[0])

    def report_dates(self, steps: Sequence[int]) -> list[str]:
        """Return the ISO dates of report steps (1-based)."""
        return self.reader.report_dates(steps)


class ReaderDatedStates(ReaderBlockStates):
    """A :class:`DatedStates` over a case-state reader with wells.

    For a simulator whose states are not numbered by report step (GEOS's cycles): a state
    is found by its date among the reader's :meth:`~CaseStateReader.times` (the later of
    two on one day, as the field snapshots take it), and a model sees it by report step
    through :class:`~apex.core.simulation.StepStates` with the model's report dates.
    Arrays are converted as :class:`ReaderBlockStates`' (``metric``).
    """

    def state_at(self, date: str) -> StateTime:
        """Return the reader's state on an ISO report date (the later of two on one day).

        Raises
        ------
        SimulationError
            If the run wrote no state on that date.
        """
        times = self.reader.times()
        found = [t for t in times if t.date is not None and t.date.isoformat() == date]
        if not found:
            written = ", ".join(sorted({t.date.isoformat() for t in times if t.date})) or "none"
            raise SimulationError(
                f"{self.label} has no state on {date} (states on {written}): the run must "
                "write its states at every report date"
            )
        return found[-1]

    def dynamic(self, date: str) -> dict[str, NDArray[np.float64]]:
        """Return the dynamic arrays at an ISO report date (``SOIL`` filled, converted)."""
        return self._dynamic(self.state_at(date), date)

    def has_well_vector(self, well: str, name: str) -> bool:
        """Return whether the reader reports a well's vector (``well_controls``)."""
        return isinstance(self.reader, WellControlsReader) and self.reader.has_well_vector(
            well, name
        )

    def well_vector(self, well: str, name: str, date: str) -> float:
        """Return a well's vector at an ISO report date (``well_controls``; converted).

        With ``metric``, a rate or pressure is converted from the unit its reader states to
        :data:`METRIC_WELL_UNITS`', and any other name but ``WMCTL`` (the control code, as
        given) is refused.

        Raises
        ------
        ConfigError
            If the reader has no ``well_controls``.
        SimulationError
            If the vector is not reported, its unit is not stated, or (with ``metric``) it
            has no metric unit.
        """
        if not isinstance(self.reader, WellControlsReader):
            raise ConfigError(
                f"{self.label}: its {type(self.reader).__name__} reader gives no well "
                "vectors (the capability well_controls)"
            )
        value = self.reader.well_vector(well, name, self.state_at(date))
        if not self.metric or name == "WMCTL":
            return float(value)
        target = METRIC_WELL_UNITS.get(name)
        if target is None:
            # Never passed through in the reader's own unit (an SI rate would be read as a
            # metric one, 86400 times too small).
            raise SimulationError(
                f"{self.label}: no metric unit is known for {name} of {well} (known: WMCTL, "
                f"{', '.join(METRIC_WELL_UNITS)})"
            )
        unit = self.reader.unit(name)
        if unit == target:
            return float(value)
        try:
            si = to_si(np.array([value], dtype=np.float64), unit)
        except ValueError as error:
            raise SimulationError(f"{self.label}: {name} of {well}: {error}") from error
        factor, offset = SI_UNITS[target]
        return float((si[0] - offset) / factor)

    def wbhp(self, well: str, date: str) -> float:  # type: ignore[override]
        """Return a well's bottom-hole pressure at an ISO report date (converted)."""
        value = np.array(
            [self.reader.bottom_hole_pressure(well, self.state_at(date))], dtype=np.float64
        )
        return float(self._converted("WBHP", value)[0])


def _label(states: BlockStates) -> str:
    """Return a states source's name for messages (its ``label``, else its case's)."""
    label = getattr(states, "label", None)
    if isinstance(label, str):
        return label
    case = getattr(states, "case", None)
    return Path(str(case)).name if case is not None else type(states).__name__


def well_features(
    files: BlockStates,
    wells: Sequence[WellSchedule],
    report_steps: Sequence[int],
    phases: Sequence[str] = ("oil", "water"),
) -> list[NDArray[np.float64]]:
    """Return each well's input sequence ``(n_steps, n_features)`` from a simulated case.

    Feature-major, then block (PET-fork's order): every feature of
    :func:`feature_names` at every block of :attr:`WellSchedule.blocks`; a block the well
    does not perforate at a report time (or an inactive one) is 0, PET-fork's padding.
    Without oil in ``phases``, OIL_DEN and SOIL are 0.

    Raises
    ------
    SimulationError
        If a file lacks a feature (restarts need ``RPTRST BASIC=2 DEN``).
    """
    names = feature_names(phases)
    # Without oil its density and saturation are 0, whatever the restarts hold (a SOIL
    # computed as 1 - SWAT - SGAS would be rounding noise).
    absent = OIL_FEATURES if "oil" not in [p.lower() for p in phases] else frozenset()
    static = {name: files.static(name) for name in STATIC}
    restarts = [files.restart(step) for step in report_steps]
    for step, arrays in zip(report_steps, restarts, strict=True):
        missing = [n for n in names[len(STATIC) : -1] if n not in arrays and n not in absent]
        if missing:
            raise SimulationError(
                f"{_label(files)}: no {', '.join(missing)} at report step {step} (the deck "
                "needs RPTRST BASIC=2 DEN, so that restarts hold the densities)"
            )
    sequences = []
    for well in wells:
        # A deck's schedule gives (i, j, k) blocks; a simulator's layout, mesh cells, which
        # only a reader with wells (ReaderBlockStates, ReaderDatedStates) takes.
        index = [files.active(cast(tuple[int, int, int], b)) for b in well.blocks]
        x = np.zeros((len(report_steps), len(names), len(well.blocks)))
        for t, step in enumerate(report_steps):
            bhp = files.wbhp(well.name, step)
            dyn = restarts[t]
            for b, cell in enumerate(index):
                if not well.perforated[t, b] or cell < 0:
                    continue
                x[t, :, b] = [
                    *(static[n][cell] for n in STATIC),
                    *(0.0 if n in absent else dyn[n][cell] for n in names[len(STATIC) : -1]),
                    bhp - dyn["PRESSURE"][cell],
                ]
        sequences.append(x.reshape(len(report_steps), -1))
    return sequences


def residual_keys(keys: Sequence[DataKey]) -> list[DataKey]:
    """Return the ``MEC:`` key of each data key: where :meth:`ModelErrorSimulator.run` gives r."""
    return [DataKey(k.time, f"{RESIDUAL_PREFIX}{k.datatype}", k.index) for k in keys]


def install_prior_fit(model: StateInputModel, path: Path | None) -> None:
    """Install a run's prior fit (``model_error_prior_fit.npz``) in a state-input model.

    The history-matching workflow writes the file once, before the
    first forecast; every other build of the model (a worker, a resume, a prediction) reads
    it here and never refits.

    Raises
    ------
    SimulationError
        If no file is named or it does not exist (a run started before the model was
        fitted, or a deleted file): the model's inputs would otherwise be unscaled.
    """
    if path is None or not Path(path).is_file():
        raise SimulationError(
            f"{type(model).__name__} reads the member's state with the run's prior fit, and "
            f"there is none ({path}): start the run again (a resume never refits)"
        )
    with np.load(path, allow_pickle=False) as fit:
        model.use_prior_fit({name: np.array(fit[name]) for name in fit.files})


class ModelErrorSimulator:
    """The effective simulator ``g(m) + r(m, theta)``.

    Runs ``inner`` on the member's state without ``theta`` (the deck never sees it), reads
    its summary at the requested keys, adds the model's residuals from the run's files, and
    then lets ``inner`` prune them. Keys ``MEC:<type>`` (:meth:`auxiliary_keys`) give the
    residuals themselves.
    """

    #: A prediction saves each member's residuals beside its forecast: from ``run_series``'
    #: ``residuals``, or from :func:`residual_keys` in the same ``run`` (2026-11-21).
    gives_residuals = True

    def __init__(
        self,
        inner: Simulator,
        model: ModelErrorModel,
        *,
        step_dates: Mapping[int, str] | None = None,
    ) -> None:
        # A simulator whose runs leave files (a deck), or one that gives
        # block states (a surrogate whose model predicts them), read by a model that can.
        # ``step_dates``: the deck's report dates by step (from its text), which a surrogate
        # is asked at; given, a deck run's own dates are checked against them once.
        self._step_dates = None if step_dates is None else dict(step_dates)
        self._dates_checked = False
        # a model whose residuals come from the member's state reads no
        # simulation, so it wraps any simulator: g from it, r from the state.
        self.state_inputs = isinstance(model, StateInputModel)
        self._prior_installed = False
        # a model whose residuals come from the simulator's per-datum input rows
        # (kernel_rbf's inputs = "state") wraps a simulator that gives them.
        self.datum_inputs = isinstance(model, DatumInputModel) and bool(model.uses_datum_inputs)
        if self.datum_inputs:
            if not isinstance(inner, ModelErrorInputs):
                raise ValueError(
                    f"{type(model).__name__} reads each datum's input row from the simulator "
                    f"(datum_inputs), which {type(inner).__name__} does not give"
                )
            self.proxy = False
        elif self.state_inputs:
            if extrapolates(model):
                raise ValueError(
                    f"{type(model).__name__} reads the member's state and extrapolates its "
                    "parameters past the history: not supported together"
                )
            self.proxy = False
        elif isinstance(inner, CaseFileSimulator):
            self.proxy = False
        elif isinstance(inner, BlockStateSimulator) and inner.gives_block_states():
            if not isinstance(model, BlockStateModel):
                raise ValueError(
                    f"model error on a surrogate needs a model that reads block states "
                    f"(state_residuals); {type(model).__name__} reads a run's files only"
                )
            if extrapolates(model):
                raise ValueError(
                    f"model error on a surrogate: {type(model).__name__} extrapolates its "
                    "parameters past the history, which is not supported on a surrogate"
                )
            if getattr(model, "needs_case_summary", False):
                # Its correction reads the run's summary vectors, which
                # a surrogate's block states do not give.
                raise ValueError(
                    f"model error on a surrogate: {type(model).__name__}'s control-aware "
                    "correction reads a deck run's summary, which a surrogate does not give"
                )
            missing = [s for s in model.report_steps if s not in (self._step_dates or {})]
            if missing:
                raise ValueError(
                    "model error on a surrogate needs the deck's report date of every report "
                    f"step the model reads; none for steps {missing[:5]}"
                )
            self.proxy = True
        elif isinstance(inner, BlockStateSimulator):
            raise ValueError(
                "model error on a surrogate needs its model to give block states "
                "(predict_block_states), from the member alone: this one has none, or "
                "predicts from companion runs (coarse-corrected or early-start)"
            )
        else:
            raise ValueError(
                f"model error needs a simulator whose runs leave files to read (opm_flow, "
                f"eclipse), or a surrogate whose model gives block states; "
                f"{type(inner).__name__} has neither"
            )
        self.inner = inner
        self.model = model
        # a model whose residuals apply past the history (it declares
        # ``forecasts``) forecasts whole series, when the inner simulator can read them from
        # a simulated case; otherwise no ``run_series`` (predictions list keys or refuse).
        reader = None if self.proxy or self.state_inputs else getattr(inner, "read_series", None)
        self._read_series: Callable[[Path, SeriesRequest], MemberSeries] | None = (
            reader if callable(reader) else None
        )
        if getattr(model, "forecasts", False) is True and self._read_series is not None:
            self.run_series = self._run_series

    def expect_dates(self, step_dates: Mapping[int, str]) -> None:
        """Check every deck run's report dates against these.

        A run whose model error is also computed on a surrogate's states, asked at the
        deck's dates read from its text: a deck run reporting others stops the run. Checked
        once per process (each worker process checks its first run).
        """
        self._step_dates = dict(step_dates)
        self._dates_checked = False

    @property
    def needs_work_dir(self) -> bool:
        """A deck's runs write files in a work directory; a surrogate's predictions none.

        With a state-input model (revision 8) or one reading the simulator's per-datum
        inputs, whatever the wrapped simulator needs.
        """
        if self.state_inputs or self.datum_inputs:
            return bool(getattr(self.inner, "needs_work_dir", True))
        return not self.proxy

    def _deck(self) -> CaseFileSimulator:
        assert isinstance(self.inner, CaseFileSimulator)
        return self.inner

    def state_names_read(self) -> frozenset[str] | None:
        """Return the wrapped simulator's (its members' state reaches it unchanged).

        None (every variable) with a state-input model (revision 8), which reads the
        state itself.
        """
        if self.state_inputs:
            return None
        read = getattr(self.inner, "state_names_read", None)
        return read() if callable(read) else None

    @property
    def resources(self) -> Mapping[str, int]:
        """The inner simulator's machine-wide tokens."""
        return dict(getattr(self.inner, "resources", {}))

    @property
    def max_parallel_runs(self) -> int | None:
        """The inner simulator's cap on parallel runs, if any."""
        return getattr(self.inner, "max_parallel_runs", None)

    @property
    def accepts_runner(self) -> bool:
        """Whether the inner simulator can run its program elsewhere."""
        return bool(getattr(self.inner, "accepts_runner", False))

    @property
    def executable(self) -> str | None:
        """The inner simulator's program, which an executor checks on its hosts."""
        return getattr(self.inner, "executable", None)

    @property
    def version_command(self) -> Callable[[str], str] | None:
        """The inner simulator's shell command for its version on a host, if it has one.

        An executor probing its hosts runs it in place of ``<program> --version`` (ADR
        0060; PFLOTRAN has no ``--version``).
        """
        found = getattr(self.inner, "version_command", None)
        return found if callable(found) else None

    @property
    def required_programs(self) -> tuple[str, ...]:
        """The inner simulator's other programs (an MPI launcher), which hosts must have."""
        return tuple(getattr(self.inner, "required_programs", ()))

    def version(self) -> str | None:
        """Return the inner simulator's version, for provenance."""
        version = getattr(self.inner, "version", None)
        return version() if callable(version) else None

    def auxiliary_keys(self, keys: Sequence[DataKey]) -> list[DataKey]:
        """Return the residual keys the workflow may also request (saved, not assimilated)."""
        return self.model.residual_keys(keys)

    def _run_series(self, member: MemberInput, request: SeriesRequest) -> MemberSeries:
        """Return ``g(m) + r(m, theta)`` as whole series (a forecasting model's; revision 2).

        The inner simulator's series at ``request`` from the simulated case, and the model's
        residuals at every vector and time of it from the same case (0 where it corrects
        none).
        """
        name = self.model.state_variable
        if name not in member.state:
            raise SimulationError(f"member {member.member_id} has no state variable {name!r}")
        theta = np.asarray(member.state[name], dtype=np.float64)
        physical = replace(member, state={k: v for k, v in member.state.items() if k != name})
        case = self._deck().simulate(physical)
        try:
            assert self._read_series is not None  # run_series is set only with it
            series = self._read_series(case, request)
            keys = [DataKey(t, v) for v in series.vectors for t in series.times]
            residuals = self._residuals(member, case, theta, keys).reshape(
                len(series.vectors), len(series.times)
            )
            values = np.asarray(series.values, dtype=np.float64) + residuals
        except BaseException:
            release = getattr(self.inner, "release", None)
            if callable(release):
                release(case)
            raise
        self._deck().clean(case)
        return MemberSeries(
            series.times,
            series.vectors,
            np.ascontiguousarray(values),
            np.ascontiguousarray(residuals, dtype=np.float64),
        )

    def _residuals(
        self, member: MemberInput, case: Path, theta: NDArray[np.float64], keys: Sequence[DataKey]
    ) -> NDArray[np.float64]:
        """Return the model's residuals for the member.

        A member a prediction keyed (``stream_key``) of a model that extrapolates gets its
        own blocks past the history (:meth:`ExtrapolatingModel.member_residuals`); any
        other member, and any other model, the residuals of before.
        """
        if member.stream_key and extrapolates(self.model):
            assert isinstance(self.model, ExtrapolatingModel)
            return self.model.member_residuals(case, theta, keys, member.stream_key)
        return self.model.residuals(case, theta, keys)

    def run(self, member: MemberInput, keys: Sequence[DataKey]) -> NDArray[np.float64]:
        """Return ``g(m) + r(m, theta)`` at ``keys`` (and ``r`` at ``MEC:`` keys)."""
        name = self.model.state_variable
        if name not in member.state:
            raise SimulationError(f"member {member.member_id} has no state variable {name!r}")
        theta = np.asarray(member.state[name], dtype=np.float64)
        # replace(), not a new MemberInput: the member keeps where it runs.
        physical = replace(member, state={k: v for k, v in member.state.items() if k != name})
        data_rows = [i for i, k in enumerate(keys) if not k.datatype.startswith(RESIDUAL_PREFIX)]
        if self.datum_inputs:
            return self._run_datum(physical, theta, keys, data_rows)
        if self.state_inputs:
            return self._run_state(physical, theta, keys, data_rows)
        if self.proxy:
            return self._run_proxy(member, physical, theta, keys, data_rows)
        case = self._deck().simulate(physical)
        try:
            if self._step_dates is not None and not self._dates_checked:
                self._check_dates(case)
            # One reading of the run's files gives r at every key: added to the simulated
            # data at the data keys, as is at the MEC: keys.
            values = self._residuals(member, case, theta, keys)
            values[data_rows] += self._deck().read(case, [keys[i] for i in data_rows])
        except BaseException:
            # A failed member's files stay for diagnosis (keep_simulations); only what the
            # inner simulator holds for the case (the geophysics' member model) goes.
            release = getattr(self.inner, "release", None)
            if callable(release):
                release(case)
            raise
        self._deck().clean(case)
        return values

    def _run_state(
        self,
        physical: MemberInput,
        theta: NDArray[np.float64],
        keys: Sequence[DataKey],
        data_rows: list[int],
    ) -> NDArray[np.float64]:
        """``g`` from the wrapped simulator, ``r`` from the member's state (revision 8)."""
        self._ensure_prior_fit()
        model = cast(StateInputModel, self.model)
        state = {k: np.asarray(v, dtype=np.float64) for k, v in physical.state.items()}
        values = np.array(model.input_residuals(state, theta, keys), dtype=np.float64)
        if values.shape != (len(keys),):
            raise SimulationError(
                f"{type(model).__name__}.input_residuals returned {values.shape} for "
                f"{len(keys)} keys"
            )
        if data_rows:
            g = np.asarray(self.inner.run(physical, [keys[i] for i in data_rows]), dtype=float)
            values[data_rows] += g
        return values

    def _run_datum(
        self,
        physical: MemberInput,
        theta: NDArray[np.float64],
        keys: Sequence[DataKey],
        data_rows: list[int],
    ) -> NDArray[np.float64]:
        """``g`` from the wrapped simulator, ``r`` from its per-datum inputs."""
        model = cast(DatumInputModel, self.model)
        inner = cast(ModelErrorInputs, self.inner)
        data_keys = [keys[i] for i in data_rows]
        g = (
            np.asarray(self.inner.run(physical, data_keys), dtype=np.float64)
            if data_rows
            else np.zeros(0)
        )
        input_keys = model.datum_input_keys(keys)
        rows = (
            np.asarray(inner.datum_inputs(physical, input_keys), dtype=np.float64)
            if input_keys
            else np.zeros((0, 0))
        )
        simulated = dict(zip(data_keys, g.tolist(), strict=True))
        values = np.array(
            model.datum_residuals(keys, input_keys, rows, simulated, theta), dtype=np.float64
        )
        if values.shape != (len(keys),):
            raise SimulationError(
                f"{type(model).__name__}.datum_residuals returned {values.shape} for "
                f"{len(keys)} keys"
            )
        values[data_rows] += g
        return values

    def _ensure_prior_fit(self) -> None:
        """Install the run's prior fit in this instance's model, once (revision 8)."""
        if not self._prior_installed:
            install_prior_fit(
                cast(StateInputModel, self.model), getattr(self.model, "prior_fit_file", None)
            )
            self._prior_installed = True

    def _run_proxy(
        self,
        member: MemberInput,
        physical: MemberInput,
        theta: NDArray[np.float64],
        keys: Sequence[DataKey],
        data_rows: Sequence[int],
    ) -> NDArray[np.float64]:
        """Return ``p(m) + r(m, theta)`` on a surrogate.

        One source: the surrogate's prediction gives ``p`` and the states ``r`` reads, for
        this member and forecast (never a deck run's files).
        """
        assert isinstance(self.inner, BlockStateSimulator)
        assert isinstance(self.model, BlockStateModel)
        assert self._step_dates is not None  # checked when built
        steps = {int(s): self._step_dates[int(s)] for s in self.model.report_steps}
        dated = self.inner.block_states(physical, list(steps.values()))
        states = StepStates(dated, steps, name=f"surrogate states of member {member.member_id}")
        values = np.asarray(
            self.model.state_residuals(states, theta, keys), dtype=np.float64
        ).copy()
        if data_rows:
            values[list(data_rows)] += self.inner.run(physical, [keys[i] for i in data_rows])
        return values

    def _check_dates(self, case: Path) -> None:
        """Refuse a deck run whose report dates differ from the deck text's (revision 5).

        The surrogate's states are asked at the dates read from the deck's text; a run of
        the deck reports its own. They must agree at the steps the model reads.
        """
        assert self._step_dates is not None
        if not isinstance(self.model, BlockStateModel):
            self._dates_checked = True
            return
        steps = list(self.model.report_steps)
        if steps:
            try:
                found = self.model.case_states(case).report_dates(steps)
            except SimulationError as error:
                # Fewer report steps than the model reads: a date error too, not a member's.
                raise ConfigError(
                    f"{case.name}: the deck's run does not report the model's report steps "
                    f"read from its text: {error}"
                ) from error
            expected = [self._step_dates.get(s) for s in steps]
            if found != expected:
                differ = [
                    (s, e, f) for s, e, f in zip(steps, expected, found, strict=True) if e != f
                ]
                # Not a member's failure: every member would read its states at wrong dates.
                raise ConfigError(
                    f"{case.name}: the deck's report dates read from its text differ from "
                    f"the run's at {len(differ)} step(s), e.g. step {differ[0][0]}: text "
                    f"{differ[0][1]}, run {differ[0][2]}"
                )
        self._dates_checked = True


class WithoutModelError:
    """A simulator given members whose model-error parameters are left out of their state.

    A ``physics_only`` prediction of a model-error run forecasts
    ``g(m)`` with the run's simulator alone; the members' state still holds the model's
    parameters (``nn_params``), which a deck must not see, as
    :class:`ModelErrorSimulator` leaves them out. Everything else is the simulator's own.
    """

    def __init__(self, simulator: object, state_variable: str) -> None:
        self.simulator = simulator
        self.state_variable = state_variable

    def __getattr__(self, name: str) -> object:
        # Not for "simulator" itself: an unpickled instance has no attributes yet. Not the
        # case-file capability either (simulate, read, clean): it would hand the deck the
        # member's whole state, nn_params included (the review); only run (and run_series)
        # leave them out.
        if name in ("simulator", "state_variable", "simulate", "read", "clean"):
            raise AttributeError(name)
        return getattr(self.simulator, name)

    def _physical(self, member: MemberInput) -> MemberInput:
        # replace(), not a new MemberInput: the member keeps where it runs.
        return replace(
            member, state={k: v for k, v in member.state.items() if k != self.state_variable}
        )

    def run(self, member: MemberInput, keys: Sequence[DataKey]) -> NDArray[np.float64]:
        """Return ``g(m)`` at ``keys``."""
        return np.asarray(self.simulator.run(self._physical(member), keys))  # type: ignore[attr-defined]


class SeriesWithoutModelError(WithoutModelError):
    """:class:`WithoutModelError` of a simulator that gives whole series (``run_series``)."""

    def run_series(self, member: MemberInput, request: SeriesRequest) -> MemberSeries:
        """Return the member's series of ``g(m)``."""
        series: MemberSeries = self.simulator.run_series(self._physical(member), request)  # type: ignore[attr-defined]
        return series


def without_model_error(simulator: object, state_variable: str) -> WithoutModelError:
    """Wrap ``simulator`` so its members' ``state_variable`` is left out (physics only)."""
    if hasattr(simulator, "run_series"):
        return SeriesWithoutModelError(simulator, state_variable)
    return WithoutModelError(simulator, state_variable)
