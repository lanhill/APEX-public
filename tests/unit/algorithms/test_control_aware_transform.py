"""The control-aware transform's inverse and its bounded shift.

Independent references: the forward transforms (``bounded``), whose
inverse must reproduce them exactly wherever a shift acts, and ``tanh``/``artanh``.
"""

import numpy as np
import pytest

from apex.algorithms.model_error.bounded import (
    FLOOR,
    OTHER,
    RATE,
    SHUT,
    injector_bhp,
    injector_shift,
    producer_outputs,
    producer_shifts,
)
from apex.algorithms.model_error.control_aware import bounded_shift, unbounded_value


def _producer(n: int, seed: int) -> tuple:  # type: ignore[type-arg]
    rng = np.random.default_rng(seed)
    state = rng.integers(0, 4, n).astype(np.int8)
    target = rng.uniform(50, 500, n)
    floor = np.full(n, 14.7)
    g_wct = rng.uniform(0.01, 0.99, n)
    liquid = np.where(state == RATE, target, target * rng.uniform(0.05, 0.95, n))
    g_opr = liquid * (1 - g_wct)
    g_bhp = np.where(state == FLOOR, floor, floor + rng.uniform(1, 2000, n))
    return state, g_opr, g_wct, g_bhp, target, floor


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_producer_inverse_reproduces_the_forward_values(seed: int) -> None:
    state, g_opr, g_wct, g_bhp, target, floor = _producer(3000, seed)
    rng = np.random.default_rng(10 + seed)
    shifts = [rng.uniform(-0.7, 0.7, len(state)) for _ in range(3)]
    y = producer_outputs(state, g_opr, g_wct, g_bhp, target, floor, *shifts)
    found = producer_shifts(state, g_opr, g_wct, g_bhp, target, floor, *y)
    for r, given in zip(found, shifts, strict=True):
        acts = np.isfinite(r)
        np.testing.assert_allclose(r[acts], given[acts], atol=1e-12)
    again = producer_outputs(
        state, g_opr, g_wct, g_bhp, target, floor, *(np.nan_to_num(r) for r in found)
    )
    for a, b in zip(y, again, strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-12)
    r_opr, r_wct, r_bhp = found
    # Where no shift acts, none is given: the shut and neither rows' rates, the oil rate
    # on its target, the BHP at the floor.
    assert np.all(np.isnan(r_wct[(state == SHUT) | (state == OTHER)]))
    assert np.all(np.isnan(r_opr[state != FLOOR]))
    assert np.all(np.isnan(r_bhp[state == FLOOR]))
    assert np.all(np.isfinite(r_bhp[state != FLOOR]))


def test_values_no_shift_reaches_have_none() -> None:
    state = np.array([RATE, RATE, FLOOR, RATE], dtype=np.int8)
    g = (np.array([60.0, 60, 10, 60]), np.array([0.4, 0.4, 0.6, 0.4]),
         np.array([2000.0, 2000, 14.7, 2000]))  # fmt: skip
    target, floor = np.full(4, 100.0), np.full(4, 14.7)
    y_opr = np.array([np.nan, np.nan, 50.0, np.nan])  # above T (1 - y_wct) at the floor
    y_wct = np.array([1.0, np.nan, 0.6, 0.0])  # at the bounds: no finite shift
    y_bhp = np.array([10.0, np.nan, np.nan, 3000.0])  # below the floor
    r_opr, r_wct, r_bhp = producer_shifts(state, *g, target, floor, y_opr, y_wct, y_bhp)
    assert np.isnan(r_wct[[0, 1, 3]]).all()
    assert r_wct[2] == pytest.approx(0.0)
    assert np.isnan(r_opr).all()
    assert np.isnan(r_bhp[[0, 1, 2]]).all()
    assert np.isfinite(r_bhp[3])


def test_the_injector_inverse() -> None:
    g = np.array([100.0, 200.0, 0.0, 50.0])
    r = np.array([0.3, -0.2, 0.1, 0.0])
    y = injector_bhp(g, r)
    found = injector_shift(g, y)
    np.testing.assert_allclose(found[[0, 1, 3]], r[[0, 1, 3]], atol=1e-14)
    assert np.isnan(found[2])  # g = 0: no shift acts
    assert np.isnan(injector_shift(np.array([1.0]), np.array([np.nan])))[0]


def test_the_bounded_shift_and_its_clipped_inverse() -> None:
    k = np.array([-3.0, -0.5, 0.0, 0.5, 3.0, np.nan])
    c = 0.05
    r = bounded_shift(k, c)
    assert np.all(np.abs(r[:5]) < c)
    back, clipped = unbounded_value(r, c, 0.99)
    np.testing.assert_allclose(back[1:4], k[1:4], atol=1e-12)
    assert list(clipped) == [True, False, False, False, True, False]
    limit = np.arctanh(0.99)
    np.testing.assert_allclose(back[[0, 4]], [-limit, limit])
    assert np.isnan(back[5])
    # Beyond the bound (an observation no shift of this bound reaches): the clip.
    far, cut = unbounded_value(np.array([5 * c]), c, 0.99)
    assert cut[0]
    assert far[0] == pytest.approx(limit)
