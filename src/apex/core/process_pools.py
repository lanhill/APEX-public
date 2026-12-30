"""Pools of worker processes that all run before any work is given to them.

APEX's process pools are made here: the process executor's, and those of fits that compute
their members' inputs or runs in parallel. (The agents' isolated tools run in a single
process of their own, :mod:`apex.agents.isolation`, not in a pool.)
"""

import logging
import multiprocessing
import os
import tempfile
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Any

__all__ = ["started_pool"]

logger = logging.getLogger(__name__)

#: How worker processes start. ``forkserver`` forks them from a small server process that
#: imports nothing heavy, so they never inherit threads that a library started in the run's
#: own process (OpenBLAS, pyarrow through pandas, ...): forking a multi-threaded process may
#: deadlock the child. It is Python 3.14's default; results do not depend on it. Workers
#: get the parent's import path, but not its loaded modules: a simulator must be importable
#: by its module name (any installed plugin is; so is a script's module on sys.path).
_START_METHOD = "forkserver" if "forkserver" in multiprocessing.get_all_start_methods() else "spawn"
#: How often a pool whose workers break while they start is made (:func:`started_pool`).
_POOL_STARTS = 3
#: The longest a worker waits for the others to start; the pool then goes on as it is.
_POOL_START_S = 120.0


def _ready(folder: str, workers: int, limit_s: float) -> None:
    """Hold this worker until ``workers`` of them have started (each leaves a file)."""
    Path(folder, str(os.getpid())).touch()
    deadline = time.monotonic() + limit_s
    while len(os.listdir(folder)) < workers and time.monotonic() < deadline:
        time.sleep(0.01)


def started_pool(
    workers: int,
    *,
    initializer: Callable[..., object] | None = None,
    initargs: tuple[Any, ...] = (),
) -> ProcessPoolExecutor:
    """Return a pool whose ``workers`` processes all run, before any work is given to it.

    A worker opens the pool's semaphores by name when it starts, and only then. On Linux
    they are files in ``/dev/shm``, which systemd-logind removes when the user's last login
    session ends (``RemoveIPC``, its default), so in a process outside any session (started
    by cron, a CI runner) a worker starting at that moment dies and breaks the pool. Each
    worker is therefore started here and held until all have; the names are not needed
    after that. A pool that breaks meanwhile has done no work: another is made. One that
    breaks later is not, for a member's simulator may still be running in its folder.

    Parameters
    ----------
    workers
        The number of processes.
    initializer, initargs
        Called in each worker as it starts. It may run again in new workers when a start
        breaks, so it must only set up the worker itself.

    Raises
    ------
    BrokenProcessPool
        If the workers break at each of the :data:`_POOL_STARTS` starts, e.g. because
        ``initializer`` raises: the cause is then in the log, not in this error.
    """
    context = multiprocessing.get_context(_START_METHOD)
    start = 1
    while True:
        pool = ProcessPoolExecutor(
            max_workers=workers, mp_context=context, initializer=initializer, initargs=initargs
        )
        try:
            with tempfile.TemporaryDirectory(
                prefix="apex-pool-", ignore_cleanup_errors=True
            ) as folder:
                held = [pool.submit(_ready, folder, workers, _POOL_START_S) for _ in range(workers)]
                # The pool watches the workers it knew when last given a task: one more, or
                # the death of the last one started would go unseen until the limit.
                held.append(pool.submit(_ready, folder, 0, 0.0))
                for future in held:
                    future.result()
            return pool
        except BrokenProcessPool:
            pool.shutdown()
            if start >= _POOL_STARTS:
                raise
            logger.warning(
                "the worker processes broke while starting (start %d of %d): starting others",
                start,
                _POOL_STARTS,
                extra={"event": "pool_restarted", "start": start, "workers": workers},
            )
            start += 1
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise
