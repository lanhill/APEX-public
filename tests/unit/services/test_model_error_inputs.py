"""``write_input_statistics``: the scaled controls' statistics file.

The physics slots come from the run's saved inputs; each well's own outputs from the run's
forecasts of its data less the stored residuals (g), over the times and members.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from apex.core.errors import ConfigError
from apex.domain.observations import DataKey
from apex.services import composition, model_error_inputs


def test_own_statistics_are_the_forecasts_less_the_residuals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    keys = [DataKey(t, d) for t in ("2000-01-02", "2000-02-01") for d in ("WOPR:P1", "WBHP:P1")]
    predicted = np.array([[10.0, 14.0], [100.0, 110.0], [20.0, 24.0], [120.0, 130.0]])
    residual_keys = (
        str(DataKey("2000-01-02", "MEC:WOPR:P1")),
        str(DataKey("2000-02-01", "MEC:WOPR:P1")),
    )
    residuals = np.array([[1.0, 1.0], [2.0, 2.0]])
    options = {"producers": ["P1"], "producer_data": ["WOPR", "WBHP"]}
    config = SimpleNamespace(model_error=SimpleNamespace(name="pg_lstm", options=options))
    workflow = SimpleNamespace(
        analysis_observations=SimpleNamespace(keys=keys, n_data=4), role_rows=lambda: {}
    )
    iterate = SimpleNamespace(auxiliary_keys=residual_keys, auxiliary_predicted=residuals)
    monkeypatch.setattr(composition, "snapshot_config", lambda _: config)
    monkeypatch.setattr(composition, "build_run",
                        lambda *_, **__: SimpleNamespace(workflow=workflow))  # fmt: skip
    monkeypatch.setattr(composition, "load_results",
                        lambda _: SimpleNamespace(iterate=lambda _: iterate))  # fmt: skip
    monkeypatch.setattr(composition, "all_roles", lambda *_: predicted)
    monkeypatch.setattr(model_error_inputs, "physics_input_statistics",
                        lambda *_: {"P1:mean": np.zeros(2), "P1:std": np.ones(2)})  # fmt: skip
    out = tmp_path / "stats.npz"

    assert model_error_inputs.write_input_statistics(tmp_path, out) == ["P1"]

    stored = np.load(out)
    g_wopr = np.array([9.0, 13.0, 18.0, 22.0])  # the forecasts less r
    np.testing.assert_allclose(stored["P1:own_mean"], [g_wopr.mean(), 115.0])
    np.testing.assert_allclose(stored["P1:own_std"], [g_wopr.std(), np.std([100, 110, 120, 130])])
    np.testing.assert_array_equal(stored["P1:std"], np.ones(2))


def test_a_run_without_pg_lstm_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(composition, "snapshot_config",
                        lambda _: SimpleNamespace(model_error=None))  # fmt: skip
    with pytest.raises(ConfigError, match="pg_lstm"):
        model_error_inputs.write_input_statistics(tmp_path, tmp_path / "s.npz")


@pytest.mark.parametrize("inputs", ["standardized", "noise", "time", "own"])
def test_a_run_whose_inputs_are_not_raw_physics_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, inputs: str
) -> None:
    options = {"producers": ["P1"], "inputs": inputs, "inputs_statistics_file": "s.npz"}
    config = SimpleNamespace(model_error=SimpleNamespace(name="pg_lstm", options=options))
    monkeypatch.setattr(composition, "snapshot_config", lambda _: config)
    with pytest.raises(ConfigError, match="inputs = 'physics'"):
        model_error_inputs.write_input_statistics(tmp_path, tmp_path / "s.npz")


def test_non_finite_forecasts_are_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    keys = [DataKey("t0", "WBHP:I1")]
    options = {"injectors": ["I1"]}  # injector_data by default: WBHP
    config = SimpleNamespace(model_error=SimpleNamespace(name="pg_lstm", options=options))
    workflow = SimpleNamespace(
        analysis_observations=SimpleNamespace(keys=keys, n_data=1), role_rows=lambda: {}
    )
    iterate = SimpleNamespace(auxiliary_keys=(), auxiliary_predicted=None)
    monkeypatch.setattr(composition, "snapshot_config", lambda _: config)
    monkeypatch.setattr(
        composition, "build_run", lambda *_, **__: SimpleNamespace(workflow=workflow)
    )
    monkeypatch.setattr(
        composition, "load_results", lambda _: SimpleNamespace(iterate=lambda _: iterate)
    )
    monkeypatch.setattr(composition, "all_roles", lambda *_: np.array([[1.0, np.nan]]))
    monkeypatch.setattr(model_error_inputs, "physics_input_statistics", lambda *_: {})
    with pytest.raises(ConfigError, match="not all finite"):
        model_error_inputs.write_input_statistics(tmp_path, tmp_path / "s.npz")
