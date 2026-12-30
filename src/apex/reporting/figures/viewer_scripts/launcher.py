"""Run a viewer within limits: ``launcher.py PARENT CORES MEMORY_BYTES PROGRAM [ARGUMENT ...]``.

It is started as the leader of a process group. It sets the limits on itself, so that they
hold for the program and what that starts:

- the CPU affinity, ``CORES`` of the cores this process may use;
- the memory each process may allocate, ``RLIMIT_DATA``.

Then it runs the program and watches its own parent, the process ``PARENT`` that draws. When
the program ends, when that parent ends, however it ends, or on a stop (``SIGTERM``), all the
program started is ended too: no viewer outlives its drawing. A program killed by a signal is
reported as the code 128 + signal.

A process group is not enough for that: a graphical program may start desktop services (a
session bus, portals), which take a session of their own and whose parent ends. On Linux this
process adopts them (it is their "subreaper"), so they stay among its descendants.
"""

import contextlib
import ctypes
import os
import random
import resource
import signal
import subprocess
import sys
import time
from pathlib import Path

#: Seconds between two looks at the parent.
_EVERY = 0.5
#: Seconds the program has to end after a stop, and what it left before it is killed; below
#: the drawing's own grace (``viewers._GRACE_S``), after which this process is killed.
_STOP_S = 1.5
_LEFT_S = 1.0
#: ``prctl``'s option that makes a process adopt its descendants' orphans (Linux 3.4).
_PR_SET_CHILD_SUBREAPER = 36


def _children() -> dict[int, list[int]]:
    """Return every process's children from a look at all of ``/proc``."""
    found: dict[int, list[int]] = {}
    for status in Path("/proc").glob("[0-9]*/stat"):
        with contextlib.suppress(OSError, ValueError, IndexError):
            # The name, in parentheses, may hold spaces: the fields follow the last one.
            parent = status.read_text(errors="replace").rsplit(")", 1)[1].split()[1]
            found.setdefault(int(parent), []).append(int(status.parent.name))
    return found


def descendants() -> list[int]:
    """Return the processes that descend from this one (Linux; elsewhere none).

    From the kernel's list of each process's children: a look at all of ``/proc``, for a
    kernel without that list, takes long enough for a process to fork and end during it.
    """
    listed = Path(f"/proc/{os.getpid()}/task/{os.getpid()}/children").is_file()
    children = {} if listed else _children()
    found: list[int] = []
    left = [os.getpid()]
    while left:
        process = left.pop()
        below = children.get(process, [])
        if listed:
            for tasks in Path(f"/proc/{process}/task").glob("*/children"):
                with contextlib.suppress(OSError):
                    below = [*below, *map(int, tasks.read_text().split())]
        found += below
        left += below
    return found


def end_descendants() -> None:
    """End every descendant: asked first, then killed, until this process has no child left.

    The kernel says when that is (``waitpid``): every orphan becomes this process's child,
    while a look at ``/proc`` can miss a process that forks and ends during it. One that
    cannot be killed (it waits on a disk) is given up after two times ``_LEFT_S``.
    """
    start = time.monotonic()
    asked: set[int] = set()
    while (spent := time.monotonic() - start) < 2 * _LEFT_S:
        for process in descendants():
            if spent > _LEFT_S or process not in asked:
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.kill(process, signal.SIGKILL if spent > _LEFT_S else signal.SIGTERM)
                asked.add(process)
        try:
            while os.waitpid(-1, os.WNOHANG)[0]:
                pass
        except ChildProcessError:
            return
        time.sleep(0.02 if spent < _LEFT_S else 0.0)
    print("a process the viewer started could not be ended", file=sys.stderr)


def main(arguments: list[str]) -> int:
    """Set the limits, run the program and return its code."""
    parent, cores, memory, *command = arguments
    if hasattr(os, "sched_setaffinity"):
        allowed = sorted(os.sched_getaffinity(0))
        if int(cores) < len(allowed):
            # Not always the first ones: two drawings at once would share them.
            os.sched_setaffinity(0, random.sample(allowed, int(cores)))
    with contextlib.suppress(ValueError, OSError):  # a lower hard limit stands
        _, hard = resource.getrlimit(resource.RLIMIT_DATA)
        wanted = int(memory) if hard == resource.RLIM_INFINITY else min(int(memory), hard)
        resource.setrlimit(resource.RLIMIT_DATA, (wanted, hard))
    if sys.platform == "linux":
        try:
            adopts = ctypes.CDLL(None).prctl(_PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) == 0
        except (OSError, AttributeError):
            adopts = False
        if not adopts:  # the end of the group must do
            print("processes that leave the viewer's group may stay behind", file=sys.stderr)
    # A stop is sent to the whole group: this process waits a while for the program's end.
    stopped: list[float] = []
    signal.signal(signal.SIGTERM, lambda *_: stopped.append(time.monotonic()))
    try:
        program = subprocess.Popen(command)
    except OSError as error:
        sys.exit(f"cannot run {os.path.basename(command[0])}: {error.strerror}")
    while True:
        # Compared with the number given, not with the parent at the start: that may have
        # ended before this line.
        if os.getppid() != int(parent):
            end_descendants()
            os.killpg(os.getpgrp(), signal.SIGKILL)
        try:
            code = program.wait(_EVERY)
        except subprocess.TimeoutExpired:
            if not stopped or time.monotonic() < stopped[0] + _STOP_S:
                continue
            code = -signal.SIGKILL
        end_descendants()
        return code if code >= 0 else 128 - code


if __name__ == "__main__":
    if os.getpgrp() != os.getpid():
        sys.exit("the launcher must lead its process group")  # it kills the whole group
    sys.exit(main(sys.argv[1:]))
