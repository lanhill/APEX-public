"""The calling thread's floating-point environment, kept from native code that changes it.

A native library may leave the thread's floating-point control state changed when it
returns: Dakota's OPT++ (``ropt-dakota``, ``dakota/optpp_q_newton``) leaves the x87 control
word at 53-bit precision (``0x27f`` where Linux starts at ``0x37f``; measured 2026-12-01).
OpenBLAS's x87 kernels (``dnrm2``, which LAPACK's QR and SVD reach) then round differently,
so every later decomposition in the process differs in its last bits, and a fit's
optimiser amplifies that (a refitted surrogate's Gaussian-process length scales moved by up
to 160 %): results then depend on what ran before in the same process. Code that calls such
a library restores the environment after it (:func:`preserved`), and runs APEX's own
callbacks in the caller's environment while the library runs (:func:`within`).

The environment is the C library's ``fenv_t`` (``fegetenv``/``fesetenv``): the x87 control
word and MXCSR on x86-64 (precision, rounding, exception masks and flags), the FPCR and FPSR
on AArch64. Where the C library offers neither function, the helpers do nothing: on Windows
``ctypes.util.find_library("m")`` finds no maths library, so :func:`environment` returns
``None`` and :func:`set_environment`, :func:`preserved` and :func:`within` leave the
thread's state alone (and :func:`controls` is ``None`` off x86-64 Linux).

The environment is per thread, and a thread created while a library's modes are in force
(by the library, by ropt, or a BLAS pool started lazily then) copies them at creation and
keeps them: :func:`preserved` restores only the calling thread.
"""

import contextlib
import ctypes
import ctypes.util
import platform
import sys
from collections.abc import Iterator
from functools import cache

#: Bytes kept for a ``fenv_t``: more than any platform's (32 on x86-64 glibc).
_SIZE = 256


@cache
def _libm() -> ctypes.CDLL | None:
    """Return the C maths library, or ``None`` where it lacks ``fegetenv``/``fesetenv``."""
    name = ctypes.util.find_library("m")
    if name is None:
        return None
    try:
        library = ctypes.CDLL(name)
        library.fegetenv.argtypes = library.fesetenv.argtypes = [ctypes.c_void_p]
        library.fegetenv.restype = library.fesetenv.restype = ctypes.c_int
    except (OSError, AttributeError):
        return None
    return library


def environment() -> bytes | None:
    """Return the calling thread's floating-point environment (``None`` where unavailable)."""
    library = _libm()
    if library is None:
        return None
    buffer = ctypes.create_string_buffer(_SIZE)
    if library.fegetenv(buffer) != 0:
        return None
    return buffer.raw


def set_environment(env: bytes | None) -> None:
    """Install ``env`` (from :func:`environment`) in the calling thread; ``None`` does nothing.

    Raises
    ------
    RuntimeError
        If the C library refuses the environment.
    """
    library = _libm()
    if env is None or library is None:
        return
    buffer = ctypes.create_string_buffer(env, _SIZE)
    if library.fesetenv(buffer) != 0:
        raise RuntimeError("fesetenv refused the saved floating-point environment")


@contextlib.contextmanager
def preserved() -> Iterator[bytes | None]:
    """Restore the calling thread's floating-point environment on exit, however it ends.

    Yields the environment on entry, for :func:`within`.
    """
    saved = environment()
    try:
        yield saved
    finally:
        set_environment(saved)


@contextlib.contextmanager
def within(env: bytes | None) -> Iterator[None]:
    """Run the block in ``env`` and give the thread its environment back after it.

    For APEX's callbacks while a library runs: they compute in APEX's environment, and the
    library continues in its own.
    """
    saved = environment()
    set_environment(env)
    try:
        yield
    finally:
        set_environment(saved)


def controls() -> tuple[int, int] | None:
    """Return the x87 control word and MXCSR's control bits on x86-64 Linux, else ``None``.

    For checks and diagnostics: the modes (precision, rounding, exception masks), not the
    status flags, which every inexact operation sets. Linux starts at ``(0x37f, 0x1f80)``;
    glibc's ``fenv_t`` holds the control word first and MXCSR at byte 28 on x86-64.
    """
    if sys.platform != "linux" or platform.machine() not in ("x86_64", "AMD64"):
        return None
    env = environment()
    if env is None:
        return None
    mxcsr = int.from_bytes(env[28:32], "little")
    return int.from_bytes(env[:2], "little"), mxcsr & ~0x3F


def with_x87_control(env: bytes | None, word: int) -> bytes | None:
    """Return ``env`` with the x87 control word ``word`` on x86-64 Linux, else ``env`` as is.

    For running a library in the modes it sets itself from its first operation on, so that
    its arithmetic does not depend on whether it ran before in the process.
    """
    if env is None or controls() is None:
        return env
    return word.to_bytes(2, "little") + env[2:]


#: :func:`controls` as a Linux process starts on x86-64.
DEFAULT_X86_64 = (0x37F, 0x1F80)
