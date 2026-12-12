"""The control-aware bounded corrections.

No published reference: the checks are the design's own properties, exact where they can
be: the bounds hold for any shift, a bound is inert, a zero shift is the identity, the
liquid rate of a rate-controlled row is its target, a floor row's BHP is the simulated one,
and the logit shift's small-shift limit is ``p (1 - p) r`` (its derivative at ``r = 0``).
"""

import numpy as np
import pytest

from apex.algorithms.model_error.bounded import (
    FLOOR,
    OTHER,
    RATE,
    SHUT,
    classify_producer,
    injector_bhp,
    logit_shift,
    producer_outputs,
)


def test_the_logit_shift_is_sigma_of_logit_plus_r_and_exact_at_its_bounds() -> None:
    """Interior: ``1 / (1 + e^-(logit p + r))``; 0 and 1 stay put; r = 0 is the identity."""
    p = np.array([1e-9, 0.1, 0.5, 0.9, 1 - 1e-9])
    r = np.array([-0.7, 0.3, 0.0, -0.2, 0.69])
    expected = 1 / (1 + np.exp(-(np.log(p) - np.log1p(-p) + r)))
    np.testing.assert_allclose(logit_shift(p, r), expected, rtol=1e-12)
    assert logit_shift(np.array([0.0, 1.0]), np.array([5.0, -5.0])).tolist() == [0.0, 1.0]
    np.testing.assert_array_equal(logit_shift(p, np.zeros(5)), p)
    # Rounding outside [0, 1] is clipped to it.
    assert logit_shift(np.array([-1e-12, 1 + 1e-12]), np.array([1.0, 1.0])).tolist() == [0.0, 1.0]


def test_the_logit_shift_stays_in_its_bounds_for_any_shift() -> None:
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 10_000)
    r = rng.uniform(-50, 50, 10_000)
    y = logit_shift(p, r)
    assert np.all((y >= 0) & (y <= 1))
    assert np.all(np.isfinite(y))


def test_a_small_shift_is_the_logit_scales_derivative() -> None:
    """``(sigma(logit p + c z) - p) / c -> p (1 - p) z`` as ``c -> 0``: the additive limit."""
    p, z = np.array([0.05, 0.4, 0.95]), np.array([0.8, -0.3, 0.5])
    c = 1e-7
    np.testing.assert_allclose((logit_shift(p, c * z) - p) / c, p * (1 - p) * z, rtol=1e-5)


def _rows() -> dict[str, np.ndarray]:
    """Five report times: rate, floor, shut (closed), no target (open), off target."""
    return {
        "g_opr": np.array([60.0, 20.0, 0.0, 0.0, 30.0]),
        "g_wct": np.array([0.4, 0.5, 0.0, 0.0, 0.25]),
        "g_bhp": np.array([2000.0, 14.6959, 2200.0, 2100.0, 900.0]),
        "target": np.array([100.0, 100.0, 100.0, 0.0, 100.0]),
        "floor": np.full(5, 14.6959),
        "open_": np.array([True, True, False, True, True]),
    }


def test_rows_are_classified_by_their_bhp_and_liquid_rate() -> None:
    state = classify_producer(**_rows(), floor_tolerance=1e-3, target_tolerance=1e-3)
    assert state.tolist() == [RATE, FLOOR, SHUT, SHUT, OTHER]


def test_the_floor_tolerance_edge() -> None:
    """Just inside the tolerance is the floor; just outside, off the target, neither."""
    rows = _rows()
    floor, tol = 14.6959, 1e-3
    for g_bhp, expected in (
        (floor * (1 + tol * (1 - 1e-6)), FLOOR),
        (floor * (1 + tol * (1 + 1e-6)), OTHER),
    ):
        rows["g_bhp"] = np.array([g_bhp])
        # Off its liquid target (30 of 100): at the floor, or in neither state above it.
        rows["g_opr"], rows["g_wct"] = np.array([30.0]), np.array([0.4])
        rows["target"], rows["floor"], rows["open_"] = (
            np.array([100.0]),
            np.array([floor]),
            np.array([True]),
        )
        assert classify_producer(**rows, floor_tolerance=tol, target_tolerance=1e-3).tolist() == [
            expected
        ]


def test_the_target_tolerance_edge() -> None:
    rows = {"g_wct": np.array([0.0, 0.0]), "g_bhp": np.array([500.0, 500.0]),
            "target": np.array([100.0, 100.0]), "floor": np.full(2, 1.01325),
            "open_": np.array([True, True])}  # fmt: skip
    state = classify_producer(g_opr=np.array([100.0 * (1 + 0.999e-3), 100.0 * (1 + 1.001e-3)]),
                              **rows, floor_tolerance=1e-3, target_tolerance=1e-3)  # fmt: skip
    assert state.tolist() == [RATE, OTHER]


def _corrected(r: float) -> tuple[np.ndarray, ...]:
    rows = _rows()
    state = classify_producer(**rows, floor_tolerance=1e-3, target_tolerance=1e-3)
    shift = np.full(5, r)
    return state, *producer_outputs(state, rows["g_opr"], rows["g_wct"], rows["g_bhp"],
                                    rows["target"], rows["floor"], shift, shift, shift)  # fmt: skip


@pytest.mark.parametrize("r", [-0.69, -0.05, 0.05, 0.69])
def test_the_corrected_outputs_keep_their_bounds_and_the_liquid_target(r: float) -> None:
    rows = _rows()
    state, y_opr, y_wct, y_bhp = _corrected(r)
    rate, floor = state == RATE, state == FLOOR
    # Rate-controlled: the liquid rate is the target (to rounding).
    np.testing.assert_allclose(y_opr[rate] / (1 - y_wct[rate]), rows["target"][rate], rtol=1e-14)
    # Floor: the BHP is the simulated one, the oil rate within [0, T (1 - y_wct)].
    assert np.array_equal(y_bhp[floor], rows["g_bhp"][floor])
    assert np.all(
        (y_opr[floor] >= 0) & (y_opr[floor] <= rows["target"][floor] * (1 - y_wct[floor]))
    )
    # Every water cut in [0, 1], every BHP at or above the floor.
    assert np.all((y_wct >= 0) & (y_wct <= 1))
    assert np.all(y_bhp >= rows["floor"])
    # Shut, no target and off-target rows: the rates as simulated.
    rest = ~(rate | floor)
    assert np.array_equal(y_opr[rest], rows["g_opr"][rest])
    assert np.array_equal(y_wct[rest], rows["g_wct"][rest])


def test_a_zero_shift_gives_the_simulated_outputs() -> None:
    """At the floor exactly; on the target to its tolerance (``T (1 - g_wct)`` for ``g_opr``)."""
    rows = _rows()
    _, y_opr, y_wct, y_bhp = _corrected(0.0)
    np.testing.assert_array_equal(y_wct, rows["g_wct"])
    np.testing.assert_array_equal(y_bhp, rows["g_bhp"])
    np.testing.assert_allclose(y_opr, rows["g_opr"], rtol=1e-12)


def test_bhp_is_multiplicative_above_the_floor_and_inert_at_or_below_it() -> None:
    rows = _rows()
    _, _, _, y_bhp = _corrected(0.05)
    floor = rows["floor"]
    # Rate, shut (measured), no-target and off-target rows: F + (g - F) e^r.
    for t in (0, 2, 3, 4):
        assert y_bhp[t] == pytest.approx(
            floor[t] + (rows["g_bhp"][t] - floor[t]) * np.exp(0.05), rel=1e-15
        )


def test_an_injectors_bhp_is_multiplicative_above_zero() -> None:
    g = np.array([2500.0, 0.0, -1e-9])
    y = injector_bhp(g, np.array([0.05, 1.0, 1.0]))
    assert y[0] == pytest.approx(2500.0 * np.exp(0.05), rel=1e-15)
    assert y[1:].tolist() == [0.0, -1e-9]


def test_the_floor_rows_oil_rate_is_the_corrected_share_of_the_target() -> None:
    """An independent value: ``T (1 - y_wct) expit(logit(q) + r')`` with scipy's functions."""
    from scipy.special import expit, logit

    g_opr, g_wct, target = 20.0, 0.5, 100.0
    r_opr, r_wct = 0.4, -0.3
    state = np.array([FLOOR], dtype=np.int8)
    y_opr, y_wct, _ = producer_outputs(
        state, np.array([g_opr]), np.array([g_wct]), np.array([14.6959]), np.array([target]),
        np.array([14.6959]), np.array([r_opr]), np.array([r_wct]), np.array([0.0]),
    )  # fmt: skip
    expected_wct = expit(logit(g_wct) + r_wct)
    q = g_opr / (target * (1 - g_wct))
    assert y_wct[0] == pytest.approx(expected_wct, rel=1e-14)
    assert y_opr[0] == pytest.approx(
        target * (1 - expected_wct) * expit(logit(q) + r_opr), rel=1e-13
    )


def test_a_row_on_its_target_with_its_bhp_at_the_floor_is_rate_controlled() -> None:
    """It just makes its target: the oil rate follows the water cut, not a dead share of 1."""
    state = classify_producer(
        np.array([60.0]), np.array([0.4]), np.array([14.6959]), np.array([100.0]),
        np.array([14.6959]), np.array([True]), floor_tolerance=1e-3, target_tolerance=1e-3,
    )  # fmt: skip
    assert state.tolist() == [RATE]


def test_a_water_cut_of_one() -> None:
    """At the floor: inert (no oil); above it the liquid rate is unknown: left uncorrected."""
    g = {"g_opr": np.array([0.0, 0.0]), "g_wct": np.array([1.0, 1.0]),
         "g_bhp": np.array([14.6959, 900.0]), "target": np.array([100.0, 100.0]),
         "floor": np.full(2, 14.6959)}  # fmt: skip
    state = classify_producer(**g, open_=np.array([True, True]), floor_tolerance=1e-3,
                              target_tolerance=1e-3)  # fmt: skip
    assert state.tolist() == [FLOOR, OTHER]
    shift = np.full(2, 0.6)
    y_opr, y_wct, y_bhp = producer_outputs(
        state, g["g_opr"], g["g_wct"], g["g_bhp"], g["target"], g["floor"], shift, shift, shift
    )
    assert y_opr.tolist() == [0.0, 0.0]
    assert y_wct.tolist() == [1.0, 1.0]
    assert y_bhp[0] == 14.6959


@pytest.mark.parametrize(("water_cut", "expected"), [(0.999, RATE), (0.99999, OTHER)])
def test_a_high_water_cut_from_float32_summaries(water_cut: float, expected: int) -> None:
    """Oil rate and water cut rounded to float32 independently, as a summary stores them:
    on its target at 0.999; at 0.99999 the liquid rate is lost (the documented limit)."""
    target = 1000.0
    wct = float(np.float32(water_cut))
    g_opr = float(np.float32(target * (1 - water_cut)))
    state = classify_producer(
        np.array([g_opr]), np.array([wct]), np.array([500.0]), np.array([target]),
        np.array([14.6959]), np.array([True]), floor_tolerance=1e-3, target_tolerance=1e-3,
    )  # fmt: skip
    assert state.tolist() == [expected]


def test_a_missing_simulated_value_is_left_uncorrected() -> None:
    state = classify_producer(
        np.array([np.nan]), np.array([0.4]), np.array([900.0]), np.array([100.0]),
        np.array([14.6959]), np.array([True]), floor_tolerance=1e-3, target_tolerance=1e-3,
    )  # fmt: skip
    assert state.tolist() == [OTHER]
