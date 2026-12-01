"""The calling thread's floating-point environment, saved and restored (``core.floating_point``).

Checked with the rounding mode, which ``fesetround`` changes in the x87 control word and
MXCSR alike (x86-64 Linux; elsewhere the checks are skipped).
"""

import ctypes
import ctypes.util

import numpy as np
import pytest

from apex.core import floating_point

pytestmark = pytest.mark.skipif(
    floating_point.controls() is None, reason="x86-64 Linux's floating-point environment"
)

#: glibc's FE_TOWARDZERO on x86-64: rounding bits 10-11 of the x87 word, 13-14 of MXCSR.
TOWARD_ZERO = 0xC00


def _round_toward_zero() -> None:
    libm = ctypes.CDLL(ctypes.util.find_library("m"))
    assert libm.fesetround(TOWARD_ZERO) == 0


def _tenth() -> float:
    """1/10, whose round-to-nearest value is above its truncation (0x3fb999999999999a)."""
    return float(np.divide(np.ones(1), np.full(1, 10.0))[0])


def test_default_x86_64_is_the_modes_a_test_starts_in() -> None:
    """``DEFAULT_X86_64`` is what Linux gives a new process, and ``apex.testing`` keeps
    every test in the modes it found. A failure means ``DEFAULT_X86_64`` is wrong for this
    platform, or the session itself started in other modes (a library loaded at import, a
    ``pytest_configure`` hook): the tests comparing bytes then do not run on the
    references' arithmetic."""
    assert floating_point.controls() == floating_point.DEFAULT_X86_64


def test_preserved_restores_what_a_block_changed() -> None:
    before = floating_point.controls()
    nearest = _tenth()
    with floating_point.preserved():
        _round_toward_zero()
        assert floating_point.controls() == (0x37F | TOWARD_ZERO, 0x1F80 | 0x6000)
        assert _tenth() < nearest
    assert floating_point.controls() == before
    assert _tenth() == nearest


def test_within_runs_a_block_in_the_callers_environment() -> None:
    before = floating_point.controls()
    nearest = _tenth()
    with floating_point.preserved() as apex_env:
        _round_toward_zero()
        changed = floating_point.controls()
        with floating_point.within(apex_env):
            assert floating_point.controls() == before
            assert _tenth() == nearest
        assert floating_point.controls() == changed
    assert floating_point.controls() == before


def test_none_does_nothing() -> None:
    before = floating_point.controls()
    floating_point.set_environment(None)
    with floating_point.within(None):
        assert floating_point.controls() == before


def test_with_x87_control_replaces_only_the_control_word() -> None:
    """The control word is the first two bytes of glibc's x86-64 ``fenv_t``; the rest stays,
    and ``None`` (no C maths library) stays ``None``."""
    assert floating_point.with_x87_control(None, 0x27F) is None
    env = floating_point.environment()
    if floating_point.controls() is None or env is None:
        pytest.skip("x86-64 Linux's floating-point environment")
    changed = floating_point.with_x87_control(env, 0x27F)
    assert changed is not None
    assert changed[2:] == env[2:]
    with floating_point.preserved():
        floating_point.set_environment(changed)
        assert floating_point.controls() == (0x27F, floating_point.DEFAULT_X86_64[1])
    assert floating_point.controls() == floating_point.DEFAULT_X86_64
