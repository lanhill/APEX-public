"""Running candidates until a rule says stop: streaming executors and waves."""

from collections.abc import Mapping, Sequence

import numpy as np
import pytest
from numpy.typing import NDArray

from apex.core.simulation import MemberCallback, MemberFailure, MemberInput, MemberResult
from apex.domain import DataKey
from apex.execution.local import LocalProcessExecutor, SerialExecutor
from apex.execution.streaming import run_until
from apex.simulation.analytic import LinearModel

KEYS = [DataKey("t0", "y"), DataKey("t1", "y")]
FAILING = [1, 4, 5]


def _model() -> LinearModel:
    return LinearModel(
        outputs=[["t0", "y"], ["t1", "y"]], variables=["x"], matrix=[[1.0, 0.0], [0.0, 2.0]],
        fail_members=FAILING,
    )  # fmt: skip


def _candidates(n: int) -> list[MemberInput]:
    return [MemberInput(i, {"x": np.array([float(i), 1.0])}) for i in range(n)]


def _until(k: int) -> object:
    """Collect's rule: launch while successes + in flight < k."""

    def launch(finished: Mapping[int, MemberResult], in_flight: frozenset[int]) -> bool:
        ok = sum(not isinstance(r, MemberFailure) for r in finished.values())
        return ok + len(in_flight) < k

    return launch


class _WavesOnly:
    """An executor with run_all only, two at a time: run_until falls back to waves."""

    workers = 2

    def __init__(self) -> None:
        self.waves: list[list[int]] = []

    def run_all(
        self,
        simulator: LinearModel,
        members: Sequence[MemberInput],
        keys: Sequence[DataKey],
        *,
        on_result: MemberCallback | None = None,
    ) -> list[NDArray[np.float64] | MemberFailure]:
        self.waves.append([m.member_id for m in members])
        return SerialExecutor(retries=0).run_all(simulator, members, keys, on_result=on_result)


@pytest.mark.parametrize(
    "executor",
    [SerialExecutor(retries=0), LocalProcessExecutor(workers=3, retries=0), _WavesOnly()],
    ids=["serial", "process", "waves"],
)
def test_candidates_run_in_order_until_k_succeed_and_none_is_cancelled(executor: object) -> None:
    calls: list[int] = []
    finished = run_until(
        executor,  # type: ignore[arg-type]
        _model(),
        _candidates(20),
        KEYS,
        launch=_until(4),  # type: ignore[arg-type]
        on_result=lambda member, ok: calls.append(member),
    )
    successes = sorted(i for i, r in finished.items() if not isinstance(r, MemberFailure))
    failures = sorted(i for i, r in finished.items() if isinstance(r, MemberFailure))
    # The first four successes are 0, 2, 3, 6; failures 1, 4, 5 come between them.
    assert successes[:4] == [0, 2, 3, 6]
    assert failures == [1, 4, 5]
    # Never more than K pending: nothing past the 4th success is launched once it is sure.
    assert len(successes) == 4
    assert sorted(finished) == list(range(7))  # an id prefix, every member finished
    assert sorted(calls) == sorted(finished)
    for i in successes:
        np.testing.assert_array_equal(finished[i], [float(i), 2.0])


def test_waves_hold_the_candidates_the_rule_allows() -> None:
    executor = _WavesOnly()
    run_until(executor, _model(), _candidates(20), KEYS, launch=_until(4))  # type: ignore[arg-type]
    # After 0, 2, 3 succeed only one more may be pending: 4 and 5 fail, 6 completes K.
    assert executor.waves == [[0, 1], [2, 3], [4], [5], [6]]


def test_run_until_stops_when_the_candidates_run_out() -> None:
    finished = run_until(
        LocalProcessExecutor(workers=2, retries=0), _model(), _candidates(6), KEYS,
        launch=_until(10),  # type: ignore[arg-type]
    )  # fmt: skip
    assert sorted(finished) == list(range(6))


def test_repeated_member_ids_are_refused() -> None:
    twice = [*_candidates(2), *_candidates(1)]
    with pytest.raises(ValueError, match="distinct"):
        run_until(SerialExecutor(), _model(), twice, KEYS, launch=_until(3))  # type: ignore[arg-type]


def test_the_rule_sees_results_and_members_in_flight() -> None:
    seen: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    def launch(finished: Mapping[int, MemberResult], in_flight: frozenset[int]) -> bool:
        seen.append((tuple(sorted(finished)), tuple(sorted(in_flight))))
        return len(finished) + len(in_flight) < 3

    run_until(LocalProcessExecutor(workers=2, retries=0), _model(), _candidates(9), KEYS,
              launch=launch)  # fmt: skip
    assert seen[0] == ((), ())
    assert seen[1] == ((), (0,))
    assert all(len(f) + len(i) <= 3 for f, i in seen)


class _Lazy(Sequence[MemberInput]):
    """Candidates built only when taken (a collection's states and folders): records which."""

    def __init__(self, n: int) -> None:
        self.n = n
        self.taken: list[int] = []

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, index: int) -> MemberInput:  # type: ignore[override]
        if not 0 <= index < self.n:
            raise IndexError(index)
        self.taken.append(index)
        return MemberInput(index, {"x": np.array([float(index), 1.0])})


@pytest.mark.parametrize(
    "executor",
    [SerialExecutor(retries=0), LocalProcessExecutor(workers=3, retries=0), _WavesOnly()],
    ids=["serial", "process", "waves"],
)
def test_only_the_candidates_launched_are_taken(executor: object) -> None:
    """Every candidate was once read up front (484 states and work folders on a field case)."""
    candidates = _Lazy(500)
    finished = run_until(executor, _model(), candidates, KEYS, launch=_until(4))  # type: ignore[arg-type]
    assert sorted(set(candidates.taken)) == sorted(finished)
    assert max(candidates.taken) < 10
