"""Pre-training ``pg_lstm`` from a run of the prior.

A tiny run with ``pg_lstm`` and ``save_inputs`` on a stub deck simulator (files in the
member's folder, nothing simulated) and planted block states: the reader recovers each
member's inputs, ``d_o - g`` and the weights, leaving out the held-out and shut data; the
service writes ``theta*`` and its record; the CLI refuses without torch.
"""

import json
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray
from typer.testing import CliRunner

from apex.algorithms.model_error.lstm import well_residuals
from apex.core.plugins import simulators
from apex.core.simulation import MemberInput
from apex.domain.observations import DataKey
from apex.services import composition
from apex.services.model_error_pretraining import read_pretraining_data
from apex.storage.inputs import read_observation_section
from apex.storage.run_directory import RunDirectory
from apex.workflows.model_error import PGLSTMModel

# Report steps 1..4; P1 shut at step 2 (its WOPR and WWCT residuals are zeroed there).
SCHEDULE = """\
COMPDAT
'P1' 1 1 1 1 OPEN /
'P1' 2 1 1 1 OPEN /
'I1' 3 1 1 1 OPEN /
/
WCONHIST
'P1' 'OPEN' 'LRAT' 100 /
/
WCONINJH
'I1' 'WATER' 'OPEN' 100 /
/
TSTEP
1 /
WCONHIST
'P1' 'SHUT' 'LRAT' 0 /
/
TSTEP
10 /
WCONHIST
'P1' 'OPEN' 'LRAT' 100 /
/
DATES
1 'FEB' 2000 /
/
DATES
1 'MAR' 2000 /
/
"""
DATES = ("2000-01-02", "2000-01-12", "2000-02-01", "2000-03-01")
OUTPUTS = {"P1": ("WOPR", "WBHP", "WWCT"), "I1": ("WBHP",)}
DATATYPES = [f"{o}:{w}" for w, outs in OUTPUTS.items() for o in outs]
N_X = 3


def _simulated(x: NDArray[np.float64]) -> dict[str, float]:
    """The stub's ``g``: positive values that depend on the member's ``x``."""
    values = {}
    for t, date in enumerate(DATES):
        for d, datatype in enumerate(DATATYPES):
            values[f"{datatype}@{date}"] = 10.0 + d + t + float(x[(t + d) % N_X])
    return values


class StubDeck:
    """Writes ``x`` to the member's folder; reads ``g`` back (a deck's simulate/read/clean)."""

    needs_work_dir = True

    def simulate(self, member: MemberInput) -> Path:
        assert member.work_dir is not None
        np.save(member.work_dir / "CASE.npy", np.asarray(member.state["x"]))
        return member.work_dir / "CASE"

    def read(self, case: Path, keys: Sequence[DataKey]) -> NDArray[np.float64]:
        values = _simulated(np.load(case.with_suffix(".npy")))
        return np.array([values[f"{k.datatype}@{k.time}"] for k in keys])

    def clean(self, case: Path) -> None:
        case.with_suffix(".npy").unlink()

    def run(self, member: MemberInput, keys: Sequence[DataKey]) -> NDArray[np.float64]:
        case = self.simulate(member)
        try:
            return self.read(case, keys)
        finally:
            self.clean(case)


class _States:
    """Block states at three cells (i = 1, 2, 3) drawn from the member's ``x``."""

    label = "planted case"

    def __init__(self, x: NDArray[np.float64]) -> None:
        rng = np.random.default_rng(np.abs(x * 1e6).astype(np.int64).tolist())
        self.statics = {n: rng.uniform(1, 2, 3) for n in
                        ("DX", "DY", "DZ", "PERMX", "PERMY", "PERMZ", "PORO")}  # fmt: skip
        self.dynamics = [{n: rng.uniform(0.1, 1, 3) for n in
                          ("PRESSURE", "SOIL", "SWAT", "OIL_DEN", "WAT_DEN")}
                         for _ in DATES]  # fmt: skip
        self.bhp = rng.uniform(0.5, 1.5, len(DATES))

    def active(self, block: tuple[int, int, int]) -> int:
        return block[0] - 1

    def static(self, name: str) -> NDArray[np.float64]:
        return self.statics[name]

    def restart(self, step: int) -> dict[str, NDArray[np.float64]]:
        return self.dynamics[step - 1]

    def wbhp(self, well: str, step: int) -> float:
        return float(self.bhp[step - 1])

    def report_dates(self, steps: Sequence[int]) -> list[str]:
        return [DATES[s - 1] for s in steps]


@pytest.fixture(autouse=True)
def stub(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    simulators.register("test_stub_deck")(StubDeck)
    monkeypatch.setattr(PGLSTMModel, "case_states",
                        lambda self, case: _States(np.load(case.with_suffix(".npy"))))  # fmt: skip
    try:
        yield
    finally:
        simulators._factories.pop("test_stub_deck")


OPTIONS = (
    'schedule_file = "Hist", report_steps = [1, 2, 3, 4], producers = ["P1"], '
    'injectors = ["I1"], hidden_size = 2, report_dates = '
    '["2000-01-02", "2000-01-12", "2000-02-01", "2000-03-01"], save_inputs = true'
)


def _run(directory: Path) -> Path:
    directory.mkdir(parents=True)
    (directory / "Hist").write_text(SCHEDULE)
    n_params = PGLSTMModel(schedule_file=directory / "Hist", report_steps=[1, 2, 3, 4],
                           producers=["P1"], injectors=["I1"], hidden_size=2).n_params  # fmt: skip
    observed = _simulated(np.full(N_X, 0.3))
    rows = ["time,datatype,value,variance"]
    for key, value in observed.items():
        datatype, _, time = key.partition("@")
        rows.append(f"{time},{datatype},{value + 0.5},0.25")
    (directory / "observations.csv").write_text("\n".join(rows) + "\n")
    config = directory / "config.toml"
    config.write_text(
        f"""
[run]
name = "prior"
seed = 4

[[state.variables]]
name = "x"
size = {N_X}

[[state.variables]]
name = "nn_params"
size = {n_params}

[prior]
ensemble_size = 6
generator = {{ name = "gaussian", options = {{ mean = 0.0, std = 1.0 }} }}

[prior.variables.nn_params]
name = "gaussian"
options = {{ mean = 0.0, std = 0.001 }}

[observations]
file = "observations.csv"

[case]
kind = "real"

[simulator]
name = "test_stub_deck"

[model_error]
name = "pg_lstm"
options = {{ {OPTIONS} }}

[validation]
cv = {{ datatypes = ["WWCT:P1"], times = ["2000-03-01"] }}

[method]
name = "gies"
strategy = {{ name = "rlmmac" }}
max_iterations = 2
"""
    )
    composition.start(config, max_steps=0)
    return config


def _run_dir(tmp_path: Path) -> Path:
    _run(tmp_path / "case")
    found = [p.parent.parent for p in (tmp_path / "case").rglob("checkpoints/iter_0.npz")]
    assert len(found) == 1
    return found[0]


def test_the_reader_gives_inputs_targets_and_weights(tmp_path: Path) -> None:
    run_dir = _run_dir(tmp_path)
    data = read_pretraining_data(run_dir)

    assert data.well_names == ("P1", "I1")
    assert data.state_variable == "nn_params"
    p1, i1 = data.wells
    n = data.member_ids.size
    assert p1.features.shape[1:] == (p1.network.input_size, n)
    iterate = composition.load_results(run_dir).iterate(0)
    state = iterate.state["x"]
    # The target is d_o - g, g the stub's own values for each member's x.
    observed = {k: v + 0.5 for k, v in _simulated(np.full(N_X, 0.3)).items()}
    for j in range(n):
        g = _simulated(state[:, j])
        for t, date in enumerate(DATES):
            for k, output in enumerate(OUTPUTS["P1"]):
                key = f"{output}:P1@{date}"
                if p1.weights[t, k] > 0:
                    assert p1.target[t, k, j] == pytest.approx(observed[key] - g[key])
            key = f"WBHP:I1@{date}"
            assert i1.target[t, 0, j] == pytest.approx(observed[key] - g[key])
    # The inputs are the network's own, from each member's planted states.
    config = composition.snapshot_config(RunDirectory(run_dir))
    model = composition.build_model_error(
        config, composition.build_layout(config), read_observation_section(config.observations)
    )
    assert isinstance(model, PGLSTMModel)
    for j in range(n):
        expected = model.features(_States(state[:, j]))
        np.testing.assert_allclose(p1.features[:, :, j], expected[0])
        np.testing.assert_allclose(i1.features[:, :, j], expected[1])
    # Weights: 1/variance, but 0 where P1 is shut (WOPR, WWCT at step 2) and where held out.
    expected_p1 = np.full((4, 3), 4.0)
    expected_p1[1, [0, 2]] = 0.0  # shut
    expected_p1[3, 2] = 0.0  # WWCT:P1 at 2000-03-01 is cv data
    np.testing.assert_array_equal(p1.weights, expected_p1)
    np.testing.assert_array_equal(i1.weights, np.full((4, 1), 4.0))
    assert data.used_data == (9, 4)
    unit = read_pretraining_data(run_dir, weighting="unit")
    np.testing.assert_array_equal(unit.wells[0].weights, expected_p1 / 4.0)
    assert not p1.open_mask[1, 0]
    assert p1.open_mask[1, 1]


def test_the_readers_inputs_give_back_the_residuals_the_run_stored(tmp_path: Path) -> None:
    """The kernel on the reader's inputs and each member's stored theta is the run's r.

    Ties the reader to what the run computed: a drift in the scale u, the open mask, the
    wells' order or theta's slicing would change these residuals. Needs no torch.
    """
    run_dir = _run_dir(tmp_path)
    data = read_pretraining_data(run_dir)
    iterate = composition.load_results(run_dir).iterate(0)
    theta = iterate.state["nn_params"]
    rows = {key: row for row, key in enumerate(iterate.auxiliary_keys)}
    assert iterate.auxiliary_predicted is not None
    start = 0
    checked = 0
    for name, well in zip(data.well_names, data.wells, strict=True):
        part = slice(start, start + well.network.n_params)
        start = part.stop
        for j in range(data.member_ids.size):
            r = well_residuals(well.network, well.features[..., j : j + 1],
                               theta[part, j : j + 1], well.scale, well.open_mask)  # fmt: skip
            for t, date in enumerate(DATES):
                for k, output in enumerate(OUTPUTS[name]):
                    stored = iterate.auxiliary_predicted[rows[f"MEC:{output}:{name}@{date}"], j]
                    assert r[t, k, 0] == stored
                    checked += 1
    assert start == theta.shape[0]
    assert checked == data.member_ids.size * len(DATES) * 4


def test_the_service_writes_theta_and_its_record(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from apex.services.model_error_pretraining import pretrain_run

    run_dir = _run_dir(tmp_path)
    out = tmp_path / "pretrained" / "theta.npz"
    record = pretrain_run(run_dir, out, epochs=5, seed=3)
    again = pretrain_run(run_dir, tmp_path / "again.npz", epochs=5, seed=3)

    with np.load(out) as stored:
        assert stored.files == ["nn_params"]
        theta = stored["nn_params"]
    assert theta.shape == (read_pretraining_data(run_dir).n_params,)
    written = json.loads(out.with_suffix(".json").read_text())
    assert written == json.loads(json.dumps(record))
    import hashlib

    assert written["theta_sha256"] == hashlib.sha256(theta.tobytes()).hexdigest()
    assert written["theta_sha256"] == again["theta_sha256"]
    assert written["weighting"] == "inverse_variance"
    assert written["inputs"] == "physics"  # what theta* was fitted to
    assert written["inputs_statistics_sha256"] is None
    assert len(written["iterate_sha256"]) == len(written["config_sha256"]) == 64
    for field in ("seed", "epochs", "final_loss", "loss_history", "wall_clock_s", "host",
                  "cpu_model", "threads", "torch", "numpy"):  # fmt: skip
        assert field in written
    assert len(written["loss_history"]) == 5
    assert written["data_in_loss"] == {"P1": 9, "I1": 4}


def test_a_gaussian_prior_around_theta_star_reads_it_as_its_mean(tmp_path: Path) -> None:
    """The HM's initial theta: ``gaussian`` with ``mean_file`` = theta*, std 1e-3 (TOML)."""
    theta = np.linspace(-1, 1, 7)
    folder = tmp_path / "hm"
    (folder / "pretrained").mkdir(parents=True)
    np.savez(folder / "pretrained" / "theta.npz", nn_params=theta)
    (folder / "observations.csv").write_text("time,datatype,value,variance\nt0,y,1.0,1.0\n")
    (folder / "config.toml").write_text(
        """
[run]
name = "hm"
seed = 1

[[state.variables]]
name = "x"
size = 2

[[state.variables]]
name = "nn_params"
size = 7

[prior]
ensemble_size = 4000
generator = { name = "gaussian", options = { mean = 0.0, std = 1.0 } }

[prior.variables.nn_params]
name = "gaussian"
options = { mean_file = "pretrained/theta.npz", std = 0.001 }

[observations]
file = "observations.csv"

[case]
kind = "real"

[simulator]
name = "test_stub_deck"

[method]
name = "es"
"""
    )
    config = composition.load_config(folder / "config.toml")
    layout = composition.build_layout(config)
    ensemble = composition.draw_prior_ensemble(config, layout, 4000, np.random.default_rng(1))
    draws = layout.split(ensemble)["nn_params"]
    np.testing.assert_allclose(draws.mean(axis=-1), theta, atol=1e-4)
    np.testing.assert_allclose(draws.std(axis=-1), 1e-3, rtol=0.05)


def test_the_cli_refuses_without_torch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib

    from apex.cli.main import app

    real = importlib.import_module

    def no_torch(name: str, *args: object, **kwargs: object) -> object:
        if name == "torch" or name.startswith("torch."):
            raise ImportError("No module named 'torch'")
        return real(name, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(importlib, "import_module", no_torch)
    result = CliRunner().invoke(
        app,
        [
            "model-error",
            "pretrain",
            str(tmp_path),
            "--epochs",
            "3",
            "--seed",
            "1",
            "--out",
            str(tmp_path / "t.npz"),
        ],
    )
    assert result.exit_code == 1
    assert "'torch' extra" in result.output
    assert not (tmp_path / "t.npz").exists()
