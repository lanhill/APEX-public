"""Pre-training of ``pg_lstm``'s networks.

The torch module is checked against the NumPy kernel (:mod:`apex.algorithms.model_error.lstm`,
itself checked against PET-fork's torch model and torch's ``nn.GRU``) on random
parameters and inputs, to float32 rounding relative to the scale ``u``. The training is
checked on a toy: the loss falls, two runs with one seed are bit-identical, and data of
weight 0 (shut, held out) leave ``theta*`` unchanged whatever their values.
"""

import numpy as np
import pytest

from apex.algorithms.model_error.lstm import WellNetwork, well_residuals

torch = pytest.importorskip("torch")

from apex.algorithms.model_error.pretraining import (  # noqa: E402
    PretrainingWell,
    load_theta,
    module_theta,
    pretrain,
    well_module,
)

STEPS, N_IN, HIDDEN, N_OUT, MEMBERS = 5, 4, 3, 2, 6


@pytest.mark.parametrize("cell", ["lstm", "gru"])
def test_the_torch_module_is_the_numpy_kernel(cell: str) -> None:
    rng = np.random.default_rng(11)
    network = WellNetwork(N_IN, HIDDEN, N_OUT, STEPS, cell)  # type: ignore[arg-type]
    theta = 0.5 * rng.standard_normal(network.n_params)
    features = rng.standard_normal((STEPS, N_IN, MEMBERS))
    scale = np.array([300.0, 1.0])
    open_mask = np.ones((STEPS, N_OUT), dtype=bool)
    open_mask[1:3, 0] = False
    module = well_module(network, scale, open_mask)
    load_theta(module, theta)
    # The layout round trip is exact (float32 values).
    np.testing.assert_array_equal(module_theta(module), theta.astype(np.float32))
    names = [name for name, _ in module.named_parameters()]
    assert names[:4] == [
        f"recurrent.{p}_l0" for p in ("weight_ih", "weight_hh", "bias_ih", "bias_hh")
    ]
    assert names[4:6] == ["heads.0.weight", "heads.0.bias"]

    with torch.no_grad():
        x = torch.from_numpy(np.moveaxis(features, -1, 0).astype(np.float32))
        got = np.moveaxis(module(x).numpy().astype(np.float64), 0, -1)  # (L, O, N)
    expected = well_residuals(
        network, features, np.repeat(theta[:, None], MEMBERS, axis=1), scale, open_mask
    )
    np.testing.assert_allclose(got / scale[None, :, None], expected / scale[None, :, None],
                               rtol=0, atol=2e-6)  # fmt: skip
    assert np.all(got[1:3, 0] == 0)


def _toy(seed: int = 3, cell: str = "lstm") -> PretrainingWell:
    """A well whose misses are a known network's residuals plus noise."""
    rng = np.random.default_rng(seed)
    network = WellNetwork(N_IN, HIDDEN, N_OUT, STEPS, cell)  # type: ignore[arg-type]
    features = rng.standard_normal((STEPS, N_IN, 20))
    scale = np.array([5.0, 2.0])
    open_mask = np.ones((STEPS, N_OUT), dtype=bool)
    open_mask[3:, 0] = False  # shut: r = 0 there
    truth = rng.standard_normal(network.n_params)
    target = well_residuals(network, features, np.repeat(truth[:, None], 20, axis=1), scale,
                            open_mask) + 0.05 * rng.standard_normal((STEPS, N_OUT, 20))  # fmt: skip
    weights = np.where(open_mask, 1 / 0.05**2, 0.0)
    return PretrainingWell(network, features, target, weights, scale, open_mask)


@pytest.mark.parametrize("cell", ["lstm", "gru"])
def test_the_loss_falls_and_one_seed_gives_identical_bits(cell: str) -> None:
    well = _toy(cell=cell)
    first = pretrain([well], epochs=60, seed=5, learning_rate=1e-2)
    second = pretrain([well], epochs=60, seed=5, learning_rate=1e-2)

    assert first.final_loss < 0.5 * first.loss_history[0]
    assert first.loss_history[-1] < first.loss_history[0]
    np.testing.assert_array_equal(first.theta, second.theta)
    np.testing.assert_array_equal(first.loss_history, second.loss_history)
    assert first.final_loss == second.final_loss
    other = pretrain([well], epochs=60, seed=6, learning_rate=1e-2)
    assert not np.array_equal(first.initial_theta, other.initial_theta)


def test_the_initializations() -> None:
    well = _toy()
    bound = 1 / np.sqrt(HIDDEN)  # torch's default: U(-1/sqrt(H), 1/sqrt(H)) everywhere
    torch_init = pretrain([well], epochs=1, seed=1).initial_theta
    assert np.all(np.abs(torch_init) <= bound)
    assert np.std(torch_init) > 0.2 * bound
    prior = pretrain([well], epochs=1, seed=1, initialization="prior", prior_std=1e-3)
    expected = 1e-3 * np.random.default_rng(1).standard_normal(well.network.n_params)
    np.testing.assert_array_equal(prior.initial_theta, expected.astype(np.float32))


def test_data_of_weight_zero_do_not_move_theta() -> None:
    well = _toy()
    changed = well.target.copy()
    changed[3:, 0] = 1e6  # a shut output's data
    changed[0, 1] = -1e6  # a held-out datum
    weights = well.weights.copy()
    weights[0, 1] = 0.0
    a = pretrain([PretrainingWell(well.network, well.features, well.target, weights,
                                  well.scale, well.open_mask)], epochs=10, seed=2)  # fmt: skip
    b = pretrain([PretrainingWell(well.network, well.features, changed, weights,
                                  well.scale, well.open_mask)], epochs=10, seed=2)  # fmt: skip
    np.testing.assert_array_equal(a.theta, b.theta)
    np.testing.assert_array_equal(a.loss_history, b.loss_history)


def test_wells_train_as_if_alone_and_concatenate_in_order() -> None:
    one, two = _toy(3), _toy(4, cell="gru")
    joint = pretrain([one, two], epochs=5, seed=9, initialization="prior")
    alone = pretrain([one], epochs=5, seed=9, initialization="prior")
    assert joint.theta.shape == (one.network.n_params + two.network.n_params,)
    # The first well draws the same initial values and takes the same Adam steps.
    np.testing.assert_allclose(joint.theta[: one.network.n_params], alone.theta, rtol=0, atol=1e-6)


def test_invalid_inputs_are_refused() -> None:
    well = _toy()
    with pytest.raises(ValueError, match="epochs"):
        pretrain([well], epochs=0, seed=0)
    with pytest.raises(ValueError, match="initialization"):
        pretrain([well], epochs=1, seed=0, initialization="zeros")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="weight"):
        pretrain([PretrainingWell(well.network, well.features, well.target,
                                  0 * well.weights, well.scale, well.open_mask)],
                 epochs=1, seed=0)  # fmt: skip
    with pytest.raises(ValueError, match="target"):
        PretrainingWell(well.network, well.features, well.target[:, :, :3], well.weights,
                        well.scale, well.open_mask)  # fmt: skip


@pytest.mark.parametrize("cell", ["lstm", "gru"])
def test_the_recorded_loss_is_the_weighted_misfit(cell: str) -> None:
    """J = (1/N) sum_j sum_{t,k} w_tk (target_tkj - r_tkj)^2, by the NumPy kernel."""
    well = _toy(cell=cell)
    weights = well.weights.copy()
    weights[0, 1] = 0.0  # a held-out datum
    weights[1, 0] = 7.0  # a datum of its own weight
    well = PretrainingWell(well.network, well.features, well.target, weights, well.scale,
                           well.open_mask)  # fmt: skip
    result = pretrain([well], epochs=3, seed=4)

    def misfit(theta: np.ndarray) -> float:
        n = well.n_members
        r = well_residuals(well.network, well.features, np.repeat(theta[:, None], n, axis=1),
                           well.scale, well.open_mask)  # fmt: skip
        return float(np.sum(weights[:, :, None] * (well.target - r) ** 2) / n)

    assert result.loss_history[0] == pytest.approx(misfit(result.initial_theta), rel=1e-5)
    assert result.final_loss == pytest.approx(misfit(result.theta), rel=1e-5)


def test_a_weight_on_shut_data_is_ignored() -> None:
    well = _toy()
    weighted = np.ones_like(well.weights)  # also on the shut entries
    a = pretrain([PretrainingWell(well.network, well.features, well.target, weighted,
                                  well.scale, well.open_mask)], epochs=4, seed=2)  # fmt: skip
    b = pretrain([PretrainingWell(well.network, well.features, well.target,
                                  np.where(well.open_mask, 1.0, 0.0), well.scale,
                                  well.open_mask)], epochs=4, seed=2)  # fmt: skip
    np.testing.assert_array_equal(a.theta, b.theta)
    assert a.final_loss == b.final_loss


def test_the_callers_torch_settings_are_restored() -> None:
    torch.manual_seed(123)
    state = torch.get_rng_state().clone()
    threads = torch.get_num_threads()
    flag = torch.are_deterministic_algorithms_enabled()
    dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)  # a caller's float64 default: modules stay float32
    try:
        result = pretrain([_toy()], epochs=2, seed=7, threads=1)
        assert np.all(np.isfinite(result.theta))
        assert torch.get_default_dtype() == torch.float64
    finally:
        torch.set_default_dtype(dtype)
    assert torch.equal(torch.get_rng_state(), state)
    assert torch.get_num_threads() == threads
    assert torch.are_deterministic_algorithms_enabled() == flag


def test_the_prior_initialization_draws_from_the_given_generator() -> None:
    well = _toy()
    given = pretrain([well], epochs=1, seed=0, initialization="prior",
                     rng=np.random.default_rng(42))  # fmt: skip
    by_seed = pretrain([well], epochs=1, seed=42, initialization="prior")
    np.testing.assert_array_equal(given.initial_theta, by_seed.initial_theta)
