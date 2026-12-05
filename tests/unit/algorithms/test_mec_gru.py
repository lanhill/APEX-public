"""``pg_lstm``'s ``cell = "gru"`` against torch's ``nn.GRU`` (the MEC revision's baseline).

The reference ``tests/data/reference/mec_gru_forward.npz`` is torch's own forward of one
well's network (``tools/model_error_reference/generate_gru.py``, torch 2.14.1+cpu, seed
2026): ``nn.GRU`` then one ``nn.Linear`` per report time, a sigmoid and the scale, with a
masked output. An independent implementation, so agreement checks the gate order (r, z, n),
the reset gate applied to the hidden part of ``n`` (``b_hn`` inside) and the layout.
"""

from pathlib import Path

import numpy as np
import pytest

from apex.algorithms.model_error.lstm import WellNetwork, well_residuals

REFERENCE = Path(__file__).resolve().parents[2] / "data" / "reference" / "mec_gru_forward.npz"


def test_the_gru_matches_torch() -> None:
    ref = np.load(REFERENCE)
    i, h, o, steps = (int(v) for v in ref["in_sizes"])
    network = WellNetwork(i, h, o, steps, "gru")
    assert network.n_params == ref["in_theta"].shape[0]
    got = well_residuals(
        network, ref["in_features"], ref["in_theta"], ref["in_scale"], ref["in_open_mask"]
    )
    # float32 arithmetic on both sides, the same operations in another order: a few ulp of
    # each output's scale u (the residual lies in (-u, u)).
    np.testing.assert_allclose(
        got, ref["out_residuals"], rtol=0, atol=1e-6 * float(ref["in_scale"].max())
    )
    for k, u in enumerate(ref["in_scale"]):
        np.testing.assert_allclose(got[:, k], ref["out_residuals"][:, k], rtol=0, atol=1e-6 * u)
    assert np.all(got[2:4, 0] == 0.0)


def test_a_gru_has_three_gates() -> None:
    lstm, gru = WellNetwork(10, 20, 3, 20), WellNetwork(10, 20, 3, 20, "gru")
    assert lstm.recurrent_params == 4 * 20 * 30 + 8 * 20
    assert gru.recurrent_params == 3 * 20 * 30 + 6 * 20
    assert lstm.n_params - gru.n_params == 20 * 30 + 2 * 20


def test_an_unknown_cell_is_refused() -> None:
    with pytest.raises(ValueError, match="cell"):
        WellNetwork(2, 2, 1, 2, "rnn")  # type: ignore[arg-type]
