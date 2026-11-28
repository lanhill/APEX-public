"""A simulator wrapper that keeps each successful run in the run store.

:class:`RecordingSimulator` is the innermost wrapper over a file-based simulator
(:class:`~apex.core.simulation.CaseFileSimulator`): it sees the member's inputs as the
simulator gets them (after the parameterizations) and, after the run's values are read and
before the files are pruned, puts the run's summary files (tier T1) and inputs in the store.
Fields (T2) and restart files (T3) are not stored yet.

It never changes a result: a run is stored only once it has succeeded, and a failure to
store is logged loudly but does not fail the member, whose values are already read.
"""

import logging
import socket
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from apex.core.simulation import (
    CaseFileSimulator,
    MemberInput,
    MemberSeries,
    RunRecorder,
    SeriesRequest,
)
from apex.domain.observations import DataKey
from apex.domain.run_store import StoredRunMeta, input_digest
from apex.simulation.deck import is_summary_file

logger = logging.getLogger(__name__)

#: Given a member, its input digest and the case's name: the stored run's description.
MetaFor = Callable[[MemberInput, str, str], StoredRunMeta]


def summary_files(case: Path) -> list[Path]:
    """Return a deck case's summary files: ``CASE.SMSPEC``, ``.UNSMRY``, ``.Snnnn``, ``.ESMRY``.

    OPM Flow's ``.ESMRY`` repeats the ``.UNSMRY`` (or ``.Snnnn``) in another form, which APEX's
    reading does not use: it is left out when they are there (a third of a stored run on a
    large field case, measured 2026-11-28). A simulator whose summaries are other files
    declares ``stored_files(case)`` instead.
    """
    if not case.parent.is_dir():
        return []
    found = sorted(
        p
        for p in case.parent.iterdir()
        if p.is_file() and p.stem == case.name and is_summary_file(p)
    )
    if any(p.suffix.upper() != ".ESMRY" and p.suffix.upper() != ".SMSPEC" for p in found):
        found = [p for p in found if p.suffix.upper() != ".ESMRY"]
    return found


@dataclass(frozen=True)
class DefaultMeta:
    """A :data:`MetaFor` filling in the member, the time and the host (picklable).

    Attributes
    ----------
    stack_id, producer, source, run, apex_commit, extra
        As in :class:`~apex.storage.run_store.StoredRunMeta`.
    """

    stack_id: str
    producer: str
    source: str
    run: str | None = None
    apex_commit: str | None = None
    extra: Mapping[str, str | int | float | bool] = field(default_factory=dict)

    def __call__(self, member: MemberInput, digest: str, case_name: str) -> StoredRunMeta:
        """Return the stored run's description."""
        return StoredRunMeta(
            stack_id=self.stack_id,
            input_digest=digest,
            producer=self.producer,
            source=self.source,
            member=member.member_id,
            run=self.run,
            stop_at=member.stop_at,
            case_name=case_name,
            apex_commit=self.apex_commit,
            created=datetime.now(UTC).isoformat(timespec="seconds"),
            host=socket.gethostname(),
            extra=dict(self.extra),
        )


class RecordingSimulator:
    """Runs a file-based simulator and stores each successful run.

    Parameters
    ----------
    inner
        The simulator: it must have ``simulate``, ``read`` and ``clean``.
    store
        Where runs go.
    meta_for
        Each run's description (:class:`DefaultMeta`).

    Raises
    ------
    TypeError
        If ``inner`` is not a :class:`~apex.core.simulation.CaseFileSimulator`.
    """

    def __init__(self, inner: object, store: RunRecorder, meta_for: MetaFor) -> None:
        if not isinstance(inner, CaseFileSimulator):
            raise TypeError(
                f"{type(inner).__name__} leaves no files to store: the run store records "
                "simulators with simulate/read/clean (opm_flow, eclipse, ...)"
            )
        self.inner = inner
        self.store = store
        self.meta_for = meta_for
        # Members simulated through simulate() by an outer wrapper, until their clean().
        self._members: dict[Path, MemberInput] = {}

    #: Names never forwarded: a series run must be recorded too, so only
    #: :class:`RecordingSeriesSimulator` (made when the inner simulator has one) offers it.
    _NOT_FORWARDED = frozenset({"run_series", "run_with_sensitivities"})

    def __getattr__(self, name: str) -> Any:  # noqa: ANN401 (the inner simulator's attribute)
        """Forward every other capability to the inner simulator (as wrappers do).

        Executors and workflows read them with ``getattr``: ``needs_work_dir``,
        ``accepts_runner``, ``executable``, ``version_command``, ``required_programs``,
        ``timeout_s``, ``resources``, ``template_path``, ``read_series``, ...
        """
        if name.startswith("__") or name in {"inner", "store", "meta_for", "_members"}:
            raise AttributeError(name)  # unpickling looks these up before __init__
        if name in self._NOT_FORWARDED:
            raise AttributeError(f"{name} is not recorded: the run store records run()")
        return getattr(self.inner, name)

    # The file-based capability, so that another wrapper may stand over this one.
    def simulate(self, member: MemberInput) -> Path:
        """Run the member; it is stored at :meth:`clean`, once read."""
        case = self.inner.simulate(member)
        self._members[case] = member
        return case

    def read(self, case: Path, keys: Sequence[DataKey]) -> NDArray[np.float64]:
        """Read the case's values (the inner simulator's)."""
        return self.inner.read(case, keys)

    def clean(self, case: Path) -> None:
        """Store the case, if it was simulated here, then prune it."""
        member = self._members.pop(case, None)
        if member is not None:
            self._store(member, case)
        self.inner.clean(case)

    def release(self, case: Path) -> None:
        """Forget a case whose reading failed: it is not stored."""
        self._members.pop(case, None)
        release = getattr(self.inner, "release", None)
        if callable(release):
            release(case)

    def run(self, member: MemberInput, keys: Sequence[DataKey]) -> NDArray[np.float64]:
        """Run, read and store the member; return its values at ``keys``."""
        case = self.inner.simulate(member)
        try:
            values = self.inner.read(case, keys)
        except BaseException:
            release = getattr(self.inner, "release", None)
            if callable(release):
                release(case)
            raise
        self._store(member, case)
        self.inner.clean(case)
        return values

    def _store(self, member: MemberInput, case: Path) -> None:
        try:
            digest = input_digest(member.state, member.stop_at)
            meta = self.meta_for(member, digest, case.name)
            if self.store.has(meta.stack_id, digest):
                return
            files_of = getattr(self.inner, "stored_files", None)
            files = files_of(case) if callable(files_of) else summary_files(case)
            if not files:
                raise ValueError(f"the case {case} has no summary files to store")
            self.store.put(meta, member.state, files)
        except Exception as error:  # noqa: BLE001 (storing never fails a member, said below)
            # The member's values are read: storing is a by-product, so it is not failed;
            # a producer that needs the run checks the store (collect's not_stored).
            logger.error(
                "member %d: not stored in the run store: %r",
                member.member_id, error,
                extra={"event": "run_not_stored", "member_id": member.member_id},
            )  # fmt: skip


class RecordingSeriesSimulator(RecordingSimulator):
    """A :class:`RecordingSimulator` over a simulator with ``run_series``."""

    def run_series(self, member: MemberInput, request: SeriesRequest) -> MemberSeries:
        """Run, read the series and store the member (``read_series`` on the case)."""
        case = self.inner.simulate(member)
        try:
            series: MemberSeries = self.inner.read_series(case, request)  # type: ignore[attr-defined]
        except BaseException:
            release = getattr(self.inner, "release", None)
            if callable(release):
                release(case)
            raise
        self._store(member, case)
        self.inner.clean(case)
        return series


def recorder(inner: object, store: RunRecorder, meta_for: MetaFor) -> RecordingSimulator:
    """Return the recorder for ``inner``, with ``run_series`` when ``inner`` has it.

    With it only when ``inner`` has both ``run_series`` and ``read_series``: a series run
    is then recorded too.

    Raises
    ------
    TypeError
        If ``inner`` leaves no files (no simulate/read/clean).
    """
    if callable(getattr(inner, "run_series", None)) and callable(
        getattr(inner, "read_series", None)
    ):
        return RecordingSeriesSimulator(inner, store, meta_for)
    return RecordingSimulator(inner, store, meta_for)
