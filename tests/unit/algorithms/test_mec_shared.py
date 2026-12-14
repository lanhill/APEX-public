"""``pg_lstm``'s shared networks and aggregate inputs: the kernels.

The shared forward pass against torch (``tests/data/reference/mec_shared_forward.npz``,
``tools/model_error_reference/generate_shared.py``, torch 2.14.1+cpu, seed 2026: ``nn.LSTM``
or ``nn.GRU`` with one ``nn.Linear`` shared by three wells and every report time, an
independent implementation), the latents' "Scale" function, and the aggregates against a
hand-computed example.
"""

import math
from pathlib import Path

import numpy as np
import pytest

from apex.algorithms.model_error.aggregate import aggregate_features, time_features
from apex.algorithms.model_error.lstm import WellNetwork, latent_residuals, well_residuals
from apex.domain.wells import feature_names

REFERENCE = Path(__file__).resolve().parents[2] / "data" / "reference" / "mec_shared_forward.npz"
NAMES = feature_names(("oil", "water"))


@pytest.mark.parametrize("cell", ["lstm", "gru"])
@pytest.mark.parametrize("n_out", [3, 1])
def test_a_shared_network_matches_torch_on_every_well(cell: str, n_out: int) -> None:
    ref = np.load(REFERENCE)
    n_in, hidden, steps, wells, _ = (int(v) for v in ref["in_sizes"])
    prefix = f"{cell}_{n_out}_"
    network = WellNetwork(n_in, hidden, n_out, steps, cell, shared_head=True)  # type: ignore[arg-type]
    theta = ref[prefix + "in_theta"]
    assert network.n_params == theta.shape[0]
    scale = ref[prefix + "in_scale"]
    for w in range(wells):
        got = well_residuals(
            network, ref[prefix + "in_features"][w], theta, scale, ref[prefix + "in_open_mask"][w]
        )
        # float32 on both sides, the same operations in another order: a few ulp of u.
        np.testing.assert_allclose(
            got, ref[prefix + "out_residuals"][w], rtol=0, atol=1e-6 * float(scale.max())
        )
    masked = well_residuals(
        network, ref[prefix + "in_features"][1], theta, scale, ref[prefix + "in_open_mask"][1]
    )
    assert np.all(masked[2:4, 0] == 0.0)


def test_the_shared_head_is_one_layer_for_every_time() -> None:
    """``G H (I + H) + 2 G H + O H + O`` whatever ``L``; the per-time layout unchanged."""
    for steps in (1, 20, 40):
        assert WellNetwork(10, 6, 3, steps, shared_head=True).n_params == 432 + 21
        assert WellNetwork(10, 6, 1, steps, shared_head=True).n_params == 432 + 7
    assert WellNetwork(10, 6, 3, 20, "gru", shared_head=True).n_params == 3 * 6 * 16 + 36 + 21
    per_time = WellNetwork(10, 6, 3, 20)
    assert per_time.n_params == 432 + 20 * 21
    names = list(per_time.unpack(np.zeros(per_time.n_params)))
    assert names[4:6] == ["fc_0.weight", "fc_0.bias"]
    assert names[-1] == "fc_19.bias"
    shared = WellNetwork(10, 6, 3, 20, shared_head=True)
    assert list(shared.unpack(np.arange(shared.n_params, dtype=float))) == [
        "weight_ih", "weight_hh", "bias_ih", "bias_hh", "fc.weight", "fc.bias"]  # fmt: skip
    arrays = shared.unpack(np.arange(shared.n_params, dtype=float))
    assert arrays["fc.bias"].tolist() == [450.0, 451.0, 452.0]  # last, C order


def test_latents_go_through_the_scale_function() -> None:
    latents = np.array([[[0.0], [50.0]], [[-50.0], [math.log(3.0)]]])  # (L=2, O=2, n=1)
    scale = np.array([10.0, 2.0])
    open_mask = np.array([[True, True], [False, True]])
    r = latent_residuals(latents, scale, open_mask)
    assert r.shape == (2, 2, 1)
    assert r[0, 0, 0] == 0.0
    assert r[0, 1, 0] == pytest.approx(2.0)  # saturated: u
    assert r[1, 0, 0] == 0.0  # masked
    assert r[1, 1, 0] == pytest.approx(2.0 * 0.5, rel=1e-6)  # 2 sigma(ln 3) - 1 = 1/2
    with pytest.raises(ValueError, match="scale"):
        latent_residuals(latents, np.ones(3), open_mask)


def _block(t_values: dict[str, float]) -> list[float]:
    return [t_values.get(n, 0.0) for n in NAMES]


def test_the_aggregates_against_a_hand_computed_example() -> None:
    """Three blocks: block 2 inactive (all 0, padding), block 1 unperforated at t = 1, no
    block perforated at t = 2 (B empty)."""
    a = {"DX": 1.0, "DZ": 2.0, "PERMX": 100.0, "PORO": 0.2, "SWAT": 0.3, "OIL_DEN": 800.0,
         "WAT_DEN": 1000.0, "PRESS_DIFF": -5.0}  # fmt: skip
    b = {"DX": 1.0, "DZ": 4.0, "PERMX": 25.0, "PORO": 0.1, "SWAT": 0.7, "OIL_DEN": 790.0,
         "WAT_DEN": 1010.0, "PRESS_DIFF": -9.0}  # fmt: skip
    blocks = [_block(a), _block(b), _block({})]
    # Slot j is feature j // 3 at block j % 3.
    step = np.array(blocks).T.reshape(-1)
    physics = np.stack([step, step, step])  # (L = 3, 12 x 3)
    perforated = np.array([[True, True, True], [True, False, True], [False, False, False]])
    raw, live = aggregate_features(physics, perforated, NAMES)
    assert live.tolist() == [True, True, False]
    kh_a, kh_b = 200.0, 100.0
    np.testing.assert_allclose(
        raw[0],
        [0.5, (kh_a * 0.3 + kh_b * 0.7) / 300.0, -7.0, 795.0, 1005.0, math.log(300.0), 0.15],
        rtol=1e-15,
    )
    np.testing.assert_allclose(
        raw[1], [0.3, 0.3, -5.0, 800.0, 1000.0, math.log(200.0), 0.2], rtol=1e-15
    )
    assert np.all(raw[2] == 0.0)
    # Members on the last axis give the same per member.
    both, live2 = aggregate_features(np.stack([physics, 2 * physics], -1), perforated, NAMES)
    np.testing.assert_allclose(both[..., 0], raw, rtol=1e-15)
    assert live2.shape == (3, 2)


def test_open_blocks_without_kh_are_refused() -> None:
    zero_perm = np.array(_block({"DX": 1.0, "DZ": 1.0, "SWAT": 0.5}))[:, None].T.reshape(-1)
    with pytest.raises(ValueError, match="no positive PERMX"):
        aggregate_features(zero_perm[None], np.array([[True]]), NAMES)


def test_the_time_features_are_standardized_over_every_report_date() -> None:
    dates = ["2008-12-31", "2009-12-31", "2011-12-31"]
    x = time_features(dates, "2008-01-01")
    years = np.array([365, 730, 1460]) / 365.25
    for column, values in zip(x.T, (years, np.log(years)), strict=True):
        np.testing.assert_allclose(column, (values - values.mean()) / values.std(), rtol=1e-14)
    assert time_features(["2009-01-01"], "2008-01-01").tolist() == [[0.0, 0.0]]
    with pytest.raises(ValueError, match="after time_origin"):
        time_features(dates, "2009-01-01")
