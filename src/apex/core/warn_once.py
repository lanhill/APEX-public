"""Warnings said once per operation, however often the code that gives them runs.

A surrogate's build fits the same plugin once per fold and once more, and each fit may read the
runs several times: a warning about the case would come some twenty times. The operation (a
build, a refit) opens a scope, :func:`once_per_operation`; :func:`warn_once` logs each text once
in it. Outside a scope every call logs, and a later operation in the same process says its
warnings again: nothing is kept between them.
"""

import contextlib
import contextvars
import logging
from collections.abc import Iterator

_SAID: contextvars.ContextVar[set[tuple[str, str]] | None] = contextvars.ContextVar(
    "warnings_said", default=None
)


@contextlib.contextmanager
def once_per_operation() -> Iterator[None]:
    """Open the scope of one operation (also a decorator); inside another, join that one."""
    if _SAID.get() is not None:
        yield
        return
    token = _SAID.set(set())
    try:
        yield
    finally:
        _SAID.reset(token)


def warn_once(logger: logging.Logger, message: str) -> None:
    """Log ``message`` as a warning unless the current operation has logged it already.

    A thread or process the operation starts without its context has no scope: it logs.
    """
    said = _SAID.get()
    if said is not None:
        if (logger.name, message) in said:
            return
        said.add((logger.name, message))
    logger.warning("%s", message)
