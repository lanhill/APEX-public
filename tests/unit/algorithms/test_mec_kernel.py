"""The Gaussian-RBF kernel residual model's arrays: kernel, layout, initialization.

Every expectation is built from the papers' published definitions (Luo 2019, Eqs 21-24 and
40-47; Luo et al. 2021's b = 0.01 anchor), not from any implementation. The last tests guard
APEX's own rule for inputs that are constant up to rounding.
"""

from dataclasses import replace
from typing import Literal

import numpy as np
import pytest
from scipy import stats

from apex.algorithms.data_assimilation.data_error import DataErrorCovariance
from apex.algorithms.data_assimilation.update_strategies import ApproxUpdate
from apex.algorithms.model_error.kernel import (
    GroupInputs,
    InitOptions,
    ParameterLayout,
    above_and_smallest_coordinates,
    anchor_weights,
    group_residuals,
    initialize_group,
    interleaved,
    kernel_matrix,
    knn_coordinates,
    latin_hypercube,
    locality_ratios,
    widened_range,
)


def _direct(x: np.ndarray, centres: np.ndarray, beta: np.ndarray) -> np.ndarray:
    m = x.shape[1]
    out = np.empty((len(x), len(centres)))
    for d in range(len(x)):
        for i in range(len(centres)):
            b = beta[i] if beta.ndim == 2 else np.full(m, beta[i])
            out[d, i] = np.exp(-np.sum(b**2 * (x[d] - centres[i]) ** 2) / (2 * m))
    return out


def test_the_kernel_is_the_papers_with_its_one_over_2m() -> None:
    rng = np.random.default_rng(0)
    x, centres = rng.standard_normal((7, 3)), rng.standard_normal((5, 3))
    beta = np.exp(rng.standard_normal((5, 3)))
    np.testing.assert_allclose(
        kernel_matrix(x, centres, beta), _direct(x, centres, beta), rtol=1e-14
    )
    one = np.exp(rng.standard_normal(5))
    np.testing.assert_allclose(kernel_matrix(x, centres, one), _direct(x, centres, one), rtol=1e-14)
    # 1-D, beta = 1: exp(-(x - c)^2 / 2), paper 1's Eq 19.
    np.testing.assert_allclose(
        kernel_matrix(np.array([[0.5]]), np.array([[0.0]]), np.array([[1.0]])),
        [[np.exp(-0.125)]],
    )


def test_the_layout_round_trips_and_documents_its_order() -> None:
    layout = ParameterLayout(n_centres=4, n_outputs=2, n_axes=3)
    assert layout.n_params == 4 * (2 + 3)
    eta = np.arange(layout.n_params, dtype=float)
    weights, scales = layout.weights(eta), layout.scale_rows(eta)
    assert weights.shape == (2, 4)
    assert scales.shape == (3, 4)
    np.testing.assert_array_equal(weights[1], [4, 5, 6, 7])  # c of output 1 contiguous
    np.testing.assert_array_equal(scales[0], [8, 9, 10, 11])  # beta of axis 0 contiguous
    np.testing.assert_array_equal(layout.join(weights, scales), eta)
    centre = ParameterLayout(n_centres=4, n_outputs=1, n_axes=3, scales="per_centre")
    assert centre.n_params == 8
    fixed = ParameterLayout(n_centres=4, n_outputs=2, n_axes=3, fix_beta=True)
    assert fixed.n_params == 8
    with pytest.raises(ValueError, match="fix_beta"):
        fixed.scale_rows(np.zeros(8))


def test_the_interleaved_pairing_takes_consecutive_axis_major_scales() -> None:
    beta = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]])  # (Ncp=3, m=2), centre-major
    # Stored axis-major [1 2 3 10 20 30]; reshaped (m, Ncp) column-major: centre i gets
    # entries 2i, 2i+1.
    np.testing.assert_array_equal(interleaved(beta), [[1, 2], [3, 10], [20, 30]])
    np.testing.assert_array_equal(interleaved(beta[:, :1]), beta[:, :1])


def test_latin_hypercube_has_one_point_per_stratum() -> None:
    points = latin_hypercube(
        np.random.default_rng(1), 10, np.array([0.0, -1.0]), np.array([1.0, 1.0])
    )
    assert points.shape == (10, 2)
    np.testing.assert_array_equal(np.sort(np.floor(points[:, 0] * 10)), np.arange(10))
    np.testing.assert_array_equal(np.sort(np.floor((points[:, 1] + 1) * 5)), np.arange(10))
    lo, hi = widened_range(np.array([-2.0, 1.0]), np.array([3.0, 4.0]))
    np.testing.assert_allclose(lo, [-2.2, 0.9])
    np.testing.assert_allclose(hi, [3.3, 4.4])


def test_the_neighbours_rules() -> None:
    points = np.arange(30, dtype=float)[:, None]
    values = 2.0 * points
    near = knn_coordinates(points, values, np.array([[10.2]]), 4)
    np.testing.assert_allclose(near, [[2.0 * np.mean([9, 10, 11, 12])]])
    # above_and_smallest: the 3 nearest above and the 3 smallest overall below.
    quirk = above_and_smallest_coordinates(points, values, np.array([[10.5]]), 3)
    np.testing.assert_allclose(quirk, [[2.0 * np.mean([11, 12, 13, 0, 1, 2])]])


def test_the_anchor_fit_and_locality() -> None:
    kernel = np.array([0.5, 1.0, 0.25])
    np.testing.assert_allclose(anchor_weights(kernel, 2.0, 0.01), 2.0 * kernel / (0.01 + 1.3125))
    ratios = locality_ratios(np.array([[1.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0], [0, 0, 0, 0.0]]))
    np.testing.assert_allclose(ratios[:2], [4.0, 1.0])
    assert np.isnan(ratios[2])


def _group(n_members: int = 200, *, n_outputs: int = 1, q: int = 0) -> GroupInputs:
    rng = np.random.default_rng(3)
    n_d = 40
    x = (
        rng.standard_normal((n_d, 3 + q, n_members))
        * np.array([1.0, 3.0, 0.5, *([2.0] * q)])[None, :, None]
    )
    x[:, 1] += 10.0
    constant = np.full((n_d, 1, n_members), 7.0)  # a constant axis (a uniform DX)
    x = np.concatenate([x[:, :1], constant, x[:, 1:]], axis=1)
    outputs = np.arange(n_d) % n_outputs
    layout = ParameterLayout(n_centres=12, n_outputs=n_outputs, n_axes=x.shape[1] + 1)
    return GroupInputs(
        inputs=x,
        outputs=outputs.astype(np.int64),
        targets=rng.standard_normal((n_d, n_members)),
        eligible=np.arange(n_d) % 5 != 0,
        layout=layout,
        n_data_coordinates=q,
    )


def test_the_initialization_drops_constant_axes_and_draws_lognormal_scales() -> None:
    data = _group()
    init = initialize_group(data, InitOptions(n_centres=12), np.random.default_rng(4))
    np.testing.assert_array_equal(init.axes, [0, 2, 3])  # axis 1 is constant: dropped
    scales = data.layout.scale_rows(init.eta)
    assert np.all(scales[1] == 0)  # dropped
    assert np.all(scales[4] == 0)  # unallocated
    # log(beta * sigma) ~ N(0, 1) (paper 1's Eqs 40-41).
    logs = np.log(scales[init.axes] * init.sigma[:, None, None]).ravel()
    assert stats.kstest(logs, "norm").pvalue > 0.01
    # The standardization: the ensemble-mean inputs have mean 0 and sd 1 on each kept axis.
    z = init.standardized(data.inputs.mean(axis=2))
    np.testing.assert_allclose(z.mean(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(z.std(axis=0), 1, rtol=1e-12)


@pytest.mark.parametrize("layout", ["consistent", "interleaved"])
def test_each_weight_vector_is_its_anchors_kernel_vector(layout: str) -> None:
    """c_j = t_j K_j / (b + K_j^T K_j), member j's own anchor (paper 2's form)."""
    data = _group(30)
    options = InitOptions(n_centres=12, init_layout=layout)  # type: ignore[arg-type]
    init = initialize_group(data, options, np.random.default_rng(5))
    weights, scales = data.layout.weights(init.eta), data.layout.scale_rows(init.eta)
    for j in range(30):
        datum, source = init.anchors[0, j]
        assert source == j
        assert data.eligible[datum]
        beta = np.ascontiguousarray(scales[init.axes, :, j].T)
        if layout == "interleaved":
            beta = interleaved(beta)
        z = init.standardized(data.inputs[datum : datum + 1, :, j])
        kernel = kernel_matrix(z, init.centres[0], beta)[0]
        cosine = (
            weights[0, :, j] @ kernel / np.linalg.norm(weights[0, :, j]) / np.linalg.norm(kernel)
        )
        assert abs(cosine) > 1 - 1e-12
        np.testing.assert_allclose(
            weights[0, :, j], data.targets[datum, j] * kernel / (0.01 + kernel @ kernel), rtol=1e-12
        )


def test_the_random_anchor_takes_any_member_and_a_random_floored_alpha() -> None:
    data = _group(50)
    options = InitOptions(n_centres=12, anchor="random", init_layout="consistent")
    init = initialize_group(data, options, np.random.default_rng(6))
    sources = init.anchors[0, :, 1]
    assert np.any(sources != np.arange(50))
    weights, scales = data.layout.weights(init.eta), data.layout.scale_rows(init.eta)
    alphas = []
    for j in range(50):
        datum, source = init.anchors[0, j]
        beta = np.ascontiguousarray(scales[init.axes, :, j].T)
        z = init.standardized(data.inputs[datum : datum + 1, :, source])
        kernel = kernel_matrix(z, init.centres[0], beta)[0]
        # c = t K / (alpha + K^T K): solve for alpha from one nonzero component.
        i = int(np.argmax(np.abs(kernel)))
        alpha = data.targets[datum, source] * kernel[i] / weights[0, i, j] - kernel @ kernel
        alphas.append(alpha / max(kernel @ kernel, 1e-300))
        assert alpha >= 1e-3 * (1 - 1e-9)
    assert np.median(alphas) == pytest.approx(1.0, rel=0.6)  # e^xi has median 1


def test_data_coordinates_and_per_output_centres() -> None:
    data = _group(20, n_outputs=2, q=1)
    init = initialize_group(data, InitOptions(n_centres=12, neighbours=5), np.random.default_rng(7))
    # The base coordinates are shared, the data coordinate is each output's own kNN mean.
    np.testing.assert_array_equal(init.centres[0, :, :-1], init.centres[1, :, :-1])
    z_mean = init.standardized(data.inputs.mean(axis=2))
    for k in range(2):
        rows = data.outputs == k
        expected = knn_coordinates(z_mean[rows, :-1], z_mean[rows, -1:], init.centres[k, :, :-1], 5)
        np.testing.assert_allclose(init.centres[k, :, -1:], expected)


def test_fix_beta_shares_one_draw_and_residuals_follow_the_layout() -> None:
    data = _group(10)
    layout = ParameterLayout(n_centres=12, n_outputs=1, n_axes=5, fix_beta=True)
    data = GroupInputs(data.inputs, data.outputs, data.targets, data.eligible, layout)
    init = initialize_group(
        data, InitOptions(n_centres=12, fix_beta=True), np.random.default_rng(8)
    )
    assert init.eta.shape == (12, 10)
    assert init.beta is not None
    assert init.beta.shape == (12, 3)
    x = data.inputs[:, :, 2]
    r = group_residuals(init, layout, x, data.outputs, init.eta[:, 2])
    expected = kernel_matrix(init.standardized(x), init.centres[0], init.beta) @ init.eta[:, 2]
    np.testing.assert_allclose(r, expected, rtol=1e-14)


def test_standardization_leaves_the_initial_kernel_unchanged() -> None:
    """beta0 = e^xi / sigma: standardizing the inputs rescales beta by the same factor.

    Under the consistent pairing only: the interleaved pairing applies one axis's
    scale to another axis, which standardization does not leave unchanged.
    """
    data = _group(15)
    given = np.random.default_rng(9).standard_normal((12, 4)) * 2 + np.array([0, 7, 10, 0])
    data = GroupInputs(**{**data.__dict__, "centres": given})
    options = InitOptions(n_centres=12, init_layout="consistent")
    raw = initialize_group(
        data,
        InitOptions(n_centres=12, init_layout="consistent", standardize=False),
        np.random.default_rng(10),
    )
    std = initialize_group(data, options, np.random.default_rng(10))
    for j in (0, 7):
        x = data.inputs[:, :, j]
        np.testing.assert_allclose(
            group_residuals(raw, data.layout, x, data.outputs, raw.eta[:, j]),
            group_residuals(std, data.layout, x, data.outputs, std.eta[:, j]),
            rtol=1e-10,
            atol=1e-14,
        )


def test_analytic_linear_in_c_es_matches_the_gaussian_posterior() -> None:
    """Validation 1 (the update's arithmetic): with beta fixed, g~ = Phi c.

    One ES (approx, no damping, energy = 1, perturbed observations) update of a Gaussian
    ensemble of c (its sample mean and covariance the prior's exactly), N = 2000, Ncp = 20,
    against the closed-form Gaussian posterior: the mean
    within 3 Monte Carlo standard errors (posterior sd / sqrt(N)) in every component, the
    covariance's Frobenius norm within 10 %. The workflow's version is in
    tests/workflows/test_kernel_model_error.py.
    """
    rng = np.random.default_rng(2026)
    n_e, n_cp, n_data = 2000, 20, 40
    x = rng.uniform(-3, 3, (n_data, 1))
    centres = np.linspace(-3.3, 3.3, n_cp)[:, None]
    beta = np.full((n_cp, 1), 2.0)
    phi = kernel_matrix(x, centres, beta)
    prior_mean, prior_sd = np.zeros(n_cp), np.full(n_cp, 1.0)
    noise = 0.05
    truth = prior_mean + prior_sd * rng.standard_normal(n_cp)
    observed = phi @ truth + noise * rng.standard_normal(n_data)
    # A Gaussian ensemble with the prior's exact sample mean and covariance (whitened
    # draws), so that the comparison measures the update, not the prior's sampling error.
    draws = rng.standard_normal((n_cp, n_e))
    draws -= draws.mean(axis=1, keepdims=True)
    draws = np.linalg.solve(np.linalg.cholesky(np.cov(draws)), draws)
    ensemble = prior_mean[:, None] + prior_sd[:, None] * draws
    data_error = DataErrorCovariance.diagonal(np.full(n_data, noise**2))
    perturbed = observed[:, None] + data_error.perturbations(rng, n_e)
    step = ApproxUpdate(energy=1.0).step(ensemble, phi @ ensemble, perturbed, data_error)
    posterior = ensemble + step
    precision = np.diag(1 / prior_sd**2) + phi.T @ phi / noise**2
    covariance = np.linalg.inv(precision)
    mean = covariance @ (prior_mean / prior_sd**2 + phi.T @ observed / noise**2)
    standard_error = np.sqrt(np.diag(covariance) / n_e)
    assert np.all(np.abs(posterior.mean(axis=1) - mean) < 3 * standard_error)
    found = np.linalg.norm(np.cov(posterior))
    assert found == pytest.approx(np.linalg.norm(covariance), rel=0.10)


def test_an_axis_constant_up_to_rounding_is_dropped() -> None:
    """A regression: a weighted mean of a constant saturation varied by 4e-16 between members,
    was kept, and got initial scales near 1e17."""
    data = _group()
    inputs = np.array(data.inputs)
    inputs[:, 1] = 0.25 + np.spacing(0.25) * (np.arange(inputs.shape[2]) % 2)
    assert np.ptp(inputs[:, 1]) > 0
    init = initialize_group(
        replace(data, inputs=inputs), InitOptions(n_centres=12), np.random.default_rng(4)
    )
    np.testing.assert_array_equal(init.axes, [0, 2, 3])
    assert np.abs(init.eta).max() < 1e6


def _with_static_axis(unit: float, mean: float = 0.2) -> GroupInputs:
    """Return the data with an axis that differs between members only, in units of 1 / unit."""
    data = _group()
    inputs = np.array(data.inputs)
    inputs[:, 1] = mean + 0.03 * np.random.default_rng(0).standard_normal(inputs.shape[2])
    # Each datum's mean rounded differently, as a mean of other terms would be.
    inputs[:, 1] += np.spacing(0.2) * (np.arange(inputs.shape[0]) % 3)[:, None]
    inputs[:, 1] *= unit
    assert inputs.mean(axis=2)[:, 1].std() > 0
    return replace(data, inputs=inputs)


@pytest.mark.parametrize("centred", [False, True])
def test_an_axis_that_varies_between_members_only_is_scaled_by_them(centred: bool) -> None:
    """A regression: a static property's ensemble mean is constant over the data up to rounding,
    and the axis was divided by that rounding. ``centred``: around zero, where the mean is
    small beside the values and no measure of the rounding."""
    data = _with_static_axis(1.0)
    if centred:
        inputs = np.array(data.inputs)
        inputs[:, 1] -= inputs[:, 1].mean()
        data = replace(data, inputs=inputs)
    init = initialize_group(data, InitOptions(n_centres=12), np.random.default_rng(4))
    assert init.axes[1] == 1
    np.testing.assert_allclose(init.scale[1], data.inputs[:, 1].std(ddof=1), rtol=1e-12)
    np.testing.assert_allclose(init.sigma[1], 1.0, rtol=1e-12)


@pytest.mark.parametrize("scales", ["per_axis", "per_centre"])
@pytest.mark.parametrize("init_layout", ["consistent", "interleaved"])
@pytest.mark.parametrize("unit", [1e-13, 1e6])
def test_the_units_of_a_static_axis_do_not_change_the_start(
    scales: Literal["per_axis", "per_centre"],
    init_layout: Literal["consistent", "interleaved"],
    unit: float,
) -> None:
    options = InitOptions(n_centres=12, scales=scales, init_layout=init_layout)
    made = []
    for factor in (1.0, unit):
        data = _with_static_axis(factor)
        data = replace(data, layout=replace(data.layout, scales=scales))
        made.append(initialize_group(data, options, np.random.default_rng(4)))
    first, other = made
    np.testing.assert_allclose(other.eta, first.eta, rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(other.centres, first.centres, rtol=1e-6, atol=1e-9)


@pytest.mark.parametrize("anchor", ["member", "random"])
def test_per_member_eligibility_anchors_each_member_on_its_own_eligible_data(anchor: str) -> None:
    """Eligibility per (datum, member). Member j anchors on a datum
    eligible for it (``"member"``: its own; ``"random"``: any eligible pair); a member with
    none keeps c0 = 0 and the anchor (-1, -1); an output with no eligible pair at all is
    unanchored, every member's anchor (-1, -1)."""
    data = _group(10, n_outputs=2)
    eligible = np.zeros((40, 10), dtype=bool)
    rows = np.flatnonzero(data.outputs == 0)
    eligible[rows[::3], :8] = True  # output 0: members 8 and 9 have no eligible datum
    data = GroupInputs(**{**data.__dict__, "eligible": eligible})  # output 1: none at all
    options = InitOptions(n_centres=12, anchor=anchor)  # type: ignore[arg-type]
    init = initialize_group(data, options, np.random.default_rng(6))
    weights = data.layout.weights(init.eta)
    assert init.unanchored == (1,)
    np.testing.assert_array_equal(init.anchors[1], -1)
    assert np.all(weights[1] == 0)
    for j in range(10):
        datum, source = init.anchors[0, j]
        if anchor == "member" and j >= 8:
            assert datum == -1
            assert np.all(weights[0, :, j] == 0)
            continue
        assert eligible[datum, source]
        assert anchor == "random" or source == j
