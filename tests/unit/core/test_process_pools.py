import os
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import pytest

from apex.core.process_pools import started_pool

_STATE: dict[str, str] = {}


def _set(folder: str, value: str, breaks: int) -> None:
    """Set the worker up; the first ``breaks`` calls end their worker instead."""
    for k in range(breaks):
        try:
            Path(folder, f"broke-{k}").touch(exist_ok=False)  # by one worker only
        except FileExistsError:
            continue
        os._exit(1)
    _STATE["value"] = value


def _get(_: int) -> tuple[int, str]:
    return os.getpid(), _STATE["value"]


@pytest.mark.parametrize("breaks", [0, 1])
def test_every_worker_is_initialized_also_after_a_broken_start(tmp_path: Path, breaks: int) -> None:
    with started_pool(2, initializer=_set, initargs=(str(tmp_path), "ready", breaks)) as pool:
        found = list(pool.map(_get, range(8)))
    assert {value for _, value in found} == {"ready"}
    assert len(list(tmp_path.iterdir())) == breaks


def test_an_initializer_that_always_fails_is_reported(tmp_path: Path) -> None:
    with pytest.raises(BrokenProcessPool):
        started_pool(2, initializer=_set, initargs=(str(tmp_path), "ready", 10**6))
