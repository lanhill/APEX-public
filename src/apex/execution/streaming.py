"""Running candidates until a rule says stop, on any executor.

:func:`run_until` uses an executor's own ``run_until`` (the optional capability
:class:`~apex.core.simulation.StreamingExecutor`: candidates launched one at a time as slots
free) and otherwise runs waves through ``run_all``, each as wide as the executor runs
members at once. Waves leave slots idle at each wave's tail; the capability does not.
"""

from collections.abc import Sequence
from types import MappingProxyType

from apex.core.simulation import (
    Executor,
    LaunchRule,
    MemberCallback,
    MemberInput,
    MemberResult,
    Simulator,
    StreamingExecutor,
)
from apex.domain.observations import DataKey


def parallel_width(executor: Executor, simulator: object = None) -> int | None:
    """Return how many members an executor runs at once, if it says (``None``: unknown).

    Its ``parallel_width`` (an optional capability: a number, or a method of the simulator,
    as the ssh executor's, whose width is its hosts' slots over a member's threads), else
    its ``workers`` (the local executors'), capped by the simulator's ``max_parallel_runs``
    (an Eclipse licence count), as the executor caps its pool.
    """
    width = None
    for name in ("parallel_width", "workers"):
        value = getattr(executor, name, None)
        if callable(value):
            value = value(simulator)
        if isinstance(value, int) and value > 0:
            width = value
            break
    cap = getattr(simulator, "max_parallel_runs", None)
    if width is not None and isinstance(cap, int) and cap > 0:
        width = min(width, cap)
    return width


def run_until(
    executor: Executor,
    simulator: Simulator,
    candidates: Sequence[MemberInput],
    keys: Sequence[DataKey],
    *,
    launch: LaunchRule,
    on_result: MemberCallback | None = None,
) -> dict[int, MemberResult]:
    """Run ``candidates`` in their order while ``launch`` allows; return results by id.

    The rule of :meth:`~apex.core.simulation.StreamingExecutor.run_until`: ``launch`` is
    asked before each launch with the finished results and the ids in flight, members in
    flight are never cancelled, and the call returns once nothing is in flight and either
    ``launch`` is ``False`` or the candidates have run out. Without the capability, each
    wave holds the candidates ``launch`` allows in turn (counting the wave's earlier ones as
    in flight), up to the executor's width (one when unknown), and runs through
    ``run_all``; its results are recorded in id order.

    Raises
    ------
    ValueError
        If two candidates share a ``member_id``.
    """
    ids = [m.member_id for m in candidates]
    if len(set(ids)) != len(ids):
        repeated = sorted({i for i in ids if ids.count(i) > 1})
        raise ValueError(f"candidates' member ids must be distinct; repeated: {repeated[:10]}")
    if isinstance(executor, StreamingExecutor):
        return executor.run_until(simulator, candidates, keys, launch=launch, on_result=on_result)
    width = parallel_width(executor, simulator) or 1
    finished: dict[int, MemberResult] = {}
    position = 0
    while position < len(candidates):
        wave: list[MemberInput] = []
        while position < len(candidates) and len(wave) < width:
            in_flight = frozenset(m.member_id for m in wave)
            if not launch(MappingProxyType(finished), in_flight):
                break
            wave.append(candidates[position])
            position += 1
        if not wave:
            break
        outputs = executor.run_all(simulator, wave, keys, on_result=on_result)
        for member, output in sorted(
            zip(wave, outputs, strict=True), key=lambda pair: pair[0].member_id
        ):
            finished[member.member_id] = output
    return finished
