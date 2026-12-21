"""Whole runs with ``pg_lstm``'s shared networks and latents.

Short GIES histories through the composition on a planted deck: each member's summary and
block states are functions of its geology ``x`` (no simulator), and ``pg_lstm`` reads them
through its own code (only ``case_states`` and the deck's controls are planted). Checked:

- ``"shared"`` with ``"control_aware"``, the causal mask and ``unlocalized``: theta moves,
  every corrected forecast keeps its bounds (C7), nothing is NaN;
- ``"independent"`` with ``frozen``: theta unchanged at every iterate;
- ``"shared"`` with ``frozen`` (r3's gSp-frozen arm): theta unchanged, its prior forecast
  that of the unfrozen run, its first analysis's geology rows the unfrozen run's;
- ``[validation] test`` rows (R5a): forecast as ``g + r`` by the same theta, ``r`` saved
  at their keys too, scored per type, and out of the update: moving a test observation
  changes no iterate.
"""

import math
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from apex.core.plugins import simulators
from apex.core.simulation import INITIALIZATION_FILE, MemberInput
from apex.domain.observations import DataKey
from apex.services import composition
from apex.simulation.model_error import ONE_ATMOSPHERE
from apex.testing import full_iterates
from apex.workflows.kernel_model_error import KernelRBFModel
from apex.workflows.model_error import PGLSTMModel

SCHEDULE = """\
COMPDAT
'P1' 1 1 1 1 OPEN /
'P1' 2 1 1 1 OPEN /
'P2' 4 1 1 1 OPEN /
'I1' 3 1 1 1 OPEN /
/
WCONHIST
'P1' 'OPEN' 'ORAT' 60 40 0 3* 2000 /
'P2' 'OPEN' 'ORAT' 50 50 0 3* 2000 /
/
WCONINJH
'I1' 'WATER' 'OPEN' 100 /
/
TSTEP
1 /
WCONHIST
'P1' 'STOP' 'ORAT' 0 0 /
'P2' 'OPEN' 'ORAT' 50 50 0 3* 2000 /
/
TSTEP
10 /
WCONHIST
'P1' 'OPEN' 'ORAT' 50 30 /
'P2' 'OPEN' 'ORAT' 50 50 0 3* 2000 /
/
DATES
1 'FEB' 2000 /
/
DATES
1 'MAR' 2000 /
/
"""
DATES = ("2000-01-02", "2000-01-12", "2000-02-01", "2000-03-01")
OUTPUTS = {"P1": ("WOPR", "WBHP", "WWCT"), "P2": ("WOPR", "WBHP", "WWCT"), "I1": ("WBHP",)}
FLOOR = ONE_ATMOSPHERE["field"]
TRUTH = np.array([0.4, -0.3])
VARIANCES = {"WOPR": 4.0, "WWCT": 1e-4, "WBHP": 25.0}
TARGETS = {"P1": [100.0, 0.0, 80.0, 80.0], "P2": [100.0] * 4}


def _vectors(x: NDArray[np.float64]) -> dict[tuple[str, str], list[float]]:
    """The planted summary of geology ``x``: P1 on target, shut, at the floor, on target."""
    wct = {
        "P1": [min(max(0.3 + 0.1 * x[0] + 0.05 * t, 0.05), 0.9) for t in range(4)],
        "P2": [min(max(0.5 + 0.05 * t + 0.1 * x[1], 0.05), 0.9) for t in range(4)],
    }
    wct["P1"][1] = 0.0
    p1 = [100.0 * (1 - wct["P1"][0]), 0.0, 40.0 * (1 - wct["P1"][2]) * (1 + 0.1 * math.tanh(x[1])),
          80.0 * (1 - wct["P1"][3])]  # fmt: skip
    return {
        ("WOPR", "P1"): p1,
        ("WWCT", "P1"): wct["P1"],
        ("WBHP", "P1"): [2000.0 + 30 * x[0], 2300.0 + 10 * x[1], FLOOR, 1800.0 + 50 * x[0]],
        ("WOPR", "P2"): [100.0 * (1 - w) for w in wct["P2"]],
        ("WWCT", "P2"): wct["P2"],
        ("WBHP", "P2"): [1900.0 - 20 * t + 30 * x[1] for t in range(4)],
        ("WBHP", "I1"): [2600.0 + 50 * t + 40 * x[0] for t in range(4)],
    }


class _Planted:
    """A member's block states and summary, from its geology."""

    label = "planted"

    def __init__(self, x: NDArray[np.float64]) -> None:
        rng = np.random.default_rng(0)
        self.statics = {n: rng.uniform(1, 2, 4) for n in
                        ("DX", "DY", "DZ", "PERMX", "PERMY", "PERMZ", "PORO")}  # fmt: skip
        self.statics["PERMX"] = self.statics["PERMX"] * math.exp(0.3 * x[0])
        self.dynamics = [
            {n: rng.uniform(0.1, 1, 4) * (1 + 0.1 * x[1]) for n in
             ("PRESSURE", "SOIL", "SWAT", "OIL_DEN", "WAT_DEN")}
            for _ in DATES
        ]  # fmt: skip
        self.vectors = _vectors(x)

    def active(self, block: tuple[int, int, int]) -> int:
        return block[0] - 1

    def static(self, name: str) -> NDArray[np.float64]:
        return self.statics[name]

    def restart(self, step: int) -> dict[str, NDArray[np.float64]]:
        return self.dynamics[step - 1]

    def wbhp(self, well: str, step: int) -> float:
        return self.well_vector("WBHP", well, step) / 2000.0

    def well_vector(self, keyword: str, well: str, step: int) -> float:
        return float(self.vectors[(keyword, well)][step - 1])

    def report_dates(self, steps: Sequence[int]) -> list[str]:
        return [DATES[s - 1] for s in steps]


class PlantedDeck:
    """A deck simulator whose case is the member's geology, its summary :func:`_vectors`."""

    needs_work_dir = True

    def simulate(self, member: MemberInput) -> Path:
        assert member.work_dir is not None
        assert set(member.state) == {"x"}  # theta stays out of the deck
        np.save(member.work_dir / "CASE.npy", np.asarray(member.state["x"]))
        return member.work_dir / "CASE"

    def read(self, case: Path, keys: Sequence[DataKey]) -> NDArray[np.float64]:
        vectors = _vectors(np.load(case.with_suffix(".npy")))
        found = []
        for key in keys:
            output, _, well = key.datatype.partition(":")
            found.append(vectors[(output, well)][DATES.index(key.time)])
        return np.array(found)

    def clean(self, case: Path) -> None:
        case.with_suffix(".npy").unlink()

    def run(self, member: MemberInput, keys: Sequence[DataKey]) -> NDArray[np.float64]:
        case = self.simulate(member)
        values = self.read(case, keys)
        self.clean(case)
        return values


@pytest.fixture(autouse=True)
def _planted(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    simulators.register("test_planted_deck")(PlantedDeck)

    def case_states(self: PGLSTMModel, case: Path) -> _Planted:
        return _Planted(np.load(case.with_suffix(".npy")))

    def check_simulator(self: PGLSTMModel, name: str, options: dict[str, object]) -> None:
        if self.control_aware:  # the planted deck's controls: field units, WHISTCTL LRAT
            self.use_history_settings("field", ["LRAT"])

    for model in (PGLSTMModel, KernelRBFModel):  # kernel_rbf's control_aware too (0081 rev. 3)
        monkeypatch.setattr(model, "case_states", case_states)
        monkeypatch.setattr(model, "check_simulator", check_simulator)
    try:
        yield
    finally:
        simulators._factories.pop("test_planted_deck")


def _case(folder: Path, model: str, size: int, localization: str, **observed: float) -> Path:
    """A synthetic case: the truth's summary with a bias the deck lacks, noisy."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "Hist").write_text(SCHEDULE)
    arrays = {f"aggregate:{k}:{p}": np.full(7, 0.0 if p == "mean" else 1.0)
              for k in ("producer", "injector") for p in ("mean", "std")}  # fmt: skip
    np.savez(folder / "statistics.npz", **arrays)  # type: ignore[arg-type]
    np.savez(folder / "truth.npz", x=TRUTH)
    truth = _vectors(TRUTH)
    rng = np.random.default_rng(5)
    rows = ["time,datatype,value,variance"]
    for t, date in enumerate(DATES):
        for well, outputs in OUTPUTS.items():
            for output in outputs:
                value = truth[(output, well)][t]
                if output == "WBHP" and value > FLOOR:
                    value += 20.0 + rng.normal(0, 5.0)  # model error, and noise
                elif output == "WWCT" and value > 0:
                    value = min(value + rng.normal(0, 0.01), 1.0)
                value = observed.get(f"{output}:{well}@{date}", value)
                rows.append(f"{date},{output}:{well},{float(value)!r},{VARIANCES[output]}")
    (folder / "observations.csv").write_text("\n".join(rows) + "\n")
    config = folder / "config.toml"
    config.write_text(
        f"""
[run]
name = "run"
seed = 11

[[state.variables]]
name = "x"
size = 2

[[state.variables]]
name = "nn_params"
size = {size}

[prior]
ensemble_size = 16
generator = {{ name = "gaussian", options = {{ mean = 0.0, std = 1.0 }} }}

[prior.variables.nn_params]
name = "gaussian"
options = {{ mean = 0.0, std = 0.5 }}

[observations]
file = "observations.csv"

[case]
truth_file = "truth.npz"

[simulator]
name = "test_planted_deck"

[model_error]
name = "pg_lstm"

[model_error.options]
schedule_file = "Hist"
report_steps = [1, 2, 3, 4]
report_dates = {list(DATES)}
producers = ["P1", "P2"]
injectors = ["I1"]
correction = "control_aware"
{model}

[validation]
test = {{ keywords = ["WOPR", "WWCT", "WBHP"], times = ["{DATES[-1]}"] }}

[method]
name = "gies"
strategy = {{ name = "rlmmac", options = {{ energy = 1.0 }} }}
localization = {{ name = "adaptive_prior", options = {localization} }}
max_iterations = 3
"""
    )
    return config


SHARED = """architecture = "shared"
inputs = "aggregate"
time_origin = "2000-01-01"
inputs_statistics_file = "statistics.npz"
hidden_size = 3"""
SHARED_SIZE = 2 * (4 * 3 * (10 + 3) + 24) + 3 * 3 + 3 + 3 + 1
UNLOCALIZED = '{ unlocalized = ["nn_params"] }'
FROZEN = '{ frozen = ["nn_params"] }'


def _iterates(folder: Path) -> list[np.lib.npyio.NpzFile]:
    checkpoints = folder / "runs" / "run" / "checkpoints"
    return [np.load(p) for p in sorted(checkpoints.glob("iter_*.npz"),
                                       key=lambda p: int(p.stem.split("_")[1]))]  # fmt: skip


def _check_bounds(iterate: np.lib.npyio.NpzFile, keys: Sequence[DataKey]) -> None:
    """C7: every member's corrected forecast keeps its control-aware bounds."""
    predicted = iterate["predicted"]
    assert np.all(np.isfinite(predicted))
    for i, key in enumerate(keys):
        output, _, well = key.datatype.partition(":")
        y = predicted[i]
        if output == "WWCT":
            assert np.all((y >= 0) & (y <= 1))
        elif output == "WOPR":
            target = TARGETS[well][DATES.index(key.time)]
            assert np.all((y >= 0) & (y <= target + 1e-9))
        elif well.startswith("P"):
            assert np.all(y >= FLOOR - 1e-9)
        else:
            assert np.all(y >= 0)


def _history_keys(folder: Path) -> list[DataKey]:
    config = composition.load_config(folder / "config.toml")
    workflow = composition.build_run(config, surrogate=False).workflow
    return list(workflow.observations.keys)


def test_a_shared_run_moves_theta_and_keeps_the_bounds(tmp_path: Path) -> None:
    folder = tmp_path / "shared"
    composition.start(_case(folder, SHARED + "\ncausal_mask = true", SHARED_SIZE, UNLOCALIZED))
    iterates = _iterates(folder)
    assert len(iterates) >= 2
    theta = [it["state"][2:] for it in iterates]
    assert not np.array_equal(theta[-1], theta[0])
    keys = _history_keys(folder)
    for iterate in iterates:
        assert np.all(np.isfinite(iterate["state"]))
        _check_bounds(iterate, keys)


def test_an_independent_run_keeps_theta(tmp_path: Path) -> None:
    folder = tmp_path / "independent"
    size = 4 * (3 + 3 + 1)
    composition.start(full_iterates(_case(folder, 'architecture = "independent"', size, FROZEN)))
    iterates = _iterates(folder)
    assert len(iterates) >= 2
    for iterate in iterates[1:]:
        assert iterate["state"][2:].tobytes() == iterates[0]["state"][2:].tobytes()
    assert not np.array_equal(iterates[-1]["state"][:2], iterates[0]["state"][:2])


def test_an_independent_run_without_frozen_is_refused(tmp_path: Path) -> None:
    from apex.core.errors import ConfigError

    config = _case(tmp_path, 'architecture = "independent"', 28, UNLOCALIZED)
    with pytest.raises(ConfigError, match="must stay fixed"):
        composition.build_run(composition.load_config(config))


def test_a_frozen_shared_run_is_the_unfrozen_one_without_the_theta_update(
    tmp_path: Path,
) -> None:
    """r3's gSp-frozen arm: theta unchanged; the prior forecast, and the first analysis's
    geology rows, those of the run that updates theta (under unlocalized and the mask)."""
    moving = tmp_path / "moving"
    frozen = tmp_path / "frozen"
    composition.start(_case(moving, SHARED + "\ncausal_mask = true", SHARED_SIZE, UNLOCALIZED),
                      max_steps=1)  # fmt: skip
    composition.start(_case(frozen, SHARED, SHARED_SIZE, FROZEN), max_steps=1)
    a, b = _iterates(moving), _iterates(frozen)
    assert a[0]["predicted"].tobytes() == b[0]["predicted"].tobytes()
    assert a[0]["state"].tobytes() == b[0]["state"].tobytes()
    for iterate in b[1:]:
        assert iterate["state"][2:].tobytes() == b[0]["state"][2:].tobytes()
    assert len(a) == len(b) == 2  # one accepted analysis in each
    np.testing.assert_array_equal(a[1]["state"][:2], b[1]["state"][:2])


def test_test_rows_are_forecast_with_the_correction_and_left_out_of_the_update(
    tmp_path: Path,
) -> None:
    folder = tmp_path / "base"
    case = _case(folder, SHARED + "\ncausal_mask = true", SHARED_SIZE, UNLOCALIZED)
    composition.start(full_iterates(case), max_steps=2)
    config = composition.load_config(folder / "config.toml")
    workflow = composition.build_run(config, surrogate=False).workflow
    all_keys = list(workflow.analysis_observations.keys)
    rows = workflow.role_rows()
    test_keys = [all_keys[i] for i in rows["test"]]
    assert test_keys
    assert all(k.time == DATES[-1] for k in test_keys)
    for iterate in _iterates(folder):
        test = iterate["test_predicted"]
        auxiliary = [str(k) for k in iterate["auxiliary_keys"]]
        for i, key in enumerate(test_keys):
            residual = iterate["auxiliary_predicted"][auxiliary.index(f"MEC:{key}")]
            # Each member's corrected forecast is g + r at the test keys, r as saved.
            for j in range(test.shape[1]):
                x = iterate["state"][:2, j]
                g = PlantedDeck().read(_saved_case(tmp_path, x), [key])[0]
                assert test[i, j] == pytest.approx(g + residual[j], rel=1e-12, abs=1e-9)
            assert np.any(residual != 0.0)
    # The per-type mean-square mismatch of the test role is written (_mean_square_by_type).
    scored = np.load(folder / "runs" / "run" / "checkpoints" / "data_mismatch_0.npz").files
    assert "metric:test_normalized_data_mismatch:WBHP:I1" in scored
    assert "metric:test_normalized_data_mismatch:WWCT:P2" in scored
    # Moving a test observation changes no iterate (within its bounds: fit() sees it).
    moved = tmp_path / "moved"
    changed = {f"WBHP:P2@{DATES[-1]}": 1700.0, f"WWCT:P2@{DATES[-1]}": 0.2}
    composition.start(
        full_iterates(
            _case(moved, SHARED + "\ncausal_mask = true", SHARED_SIZE, UNLOCALIZED, **changed)
        ),
        max_steps=2,
    )
    for a, b in zip(_iterates(folder), _iterates(moved), strict=True):
        assert a["state"].tobytes() == b["state"].tobytes()
        assert a["predicted"].tobytes() == b["predicted"].tobytes()


def _saved_case(tmp_path: Path, x: NDArray[np.float64]) -> Path:
    path = tmp_path / "probe" / "CASE"
    path.parent.mkdir(exist_ok=True)
    np.save(path.with_suffix(".npy"), x)
    return path


def test_a_configuration_without_the_new_options_keeps_its_dump(tmp_path: Path) -> None:
    """The identity of a run is its configuration's dump: options it does not set are not
    in it, so r1d's and r2d's configurations keep their fingerprints (R6)."""
    config = composition.load_config(_case(tmp_path, "hidden_size = 3", 1, UNLOCALIZED))
    assert config.model_error is not None
    dumped = config.model_dump()["model_error"]["options"]
    for name in ("architecture", "time_origin", "aggregate_donors", "bound_scale_wbhp_injector"):
        assert name not in dumped


def test_the_statistics_writer_reads_a_run_of_the_prior(tmp_path: Path) -> None:
    """``write_aggregate_input_statistics`` on a run of the prior with saved physics inputs:
    its file builds a shared model; a shared run is refused by pre-training."""
    from apex.core.errors import ConfigError
    from apex.services.model_error_inputs import write_aggregate_input_statistics
    from apex.services.model_error_pretraining import read_pretraining_data

    folder = tmp_path / "prior"
    options = 'inputs = "physics"\nsave_inputs = true\nhidden_size = 3'
    per_well = PGLSTMModel(
        schedule_file=_case(folder, options, 1, UNLOCALIZED).parent / "Hist",
        report_steps=[1, 2, 3, 4], producers=["P1", "P2"], injectors=["I1"],
        hidden_size=3, report_dates=list(DATES),
    )  # fmt: skip
    composition.start(_case(folder, options, per_well.n_params, UNLOCALIZED), max_steps=0)
    output = tmp_path / "aggregate.npz"
    written = write_aggregate_input_statistics(folder / "runs" / "run", output, until=DATES[2])
    assert sorted(written) == [f"aggregate:{k}:{p}" for k in ("injector", "producer")
                               for p in ("mean", "std")]  # fmt: skip
    with np.load(output) as stored:
        for name, values in written.items():
            np.testing.assert_array_equal(stored[name], values)
            assert stored[name].shape == (7,)
    shared = PGLSTMModel(
        schedule_file=folder / "Hist", report_steps=[1, 2, 3, 4], producers=["P1", "P2"],
        injectors=["I1"], hidden_size=3, report_dates=list(DATES), architecture="shared",
        inputs="aggregate", time_origin="2000-01-01", inputs_statistics_file=output,
    )  # fmt: skip
    assert shared.n_params == SHARED_SIZE
    run = tmp_path / "shared"
    composition.start(_case(run, SHARED, SHARED_SIZE, UNLOCALIZED), max_steps=0)
    with pytest.raises(ConfigError, match="per-well networks"):
        read_pretraining_data(run / "runs" / "run")


KERNEL = """state_variable = "nn_params"
output_scale = "none"
inputs = "well_block_means"
block_weights = "equal"
init_layout = "consistent"
n_centres = 6
locality_threshold = 0.0"""


def test_a_kernel_run_keeps_the_bounds_and_moves_its_parameters(tmp_path: Path) -> None:
    """kernel_rbf's control-aware correction through the workflow:
    initialized from iteration 0 in the transformed space, every iterate's corrected
    forecast within the bounds, and the update moves its parameters."""
    folder = tmp_path / "kernel"
    schedule = folder / "Hist"
    folder.mkdir()
    schedule.write_text(SCHEDULE)
    size = KernelRBFModel(
        schedule_file=schedule, report_steps=[1, 2, 3, 4], producers=["P1", "P2"],
        injectors=["I1"], report_dates=DATES, n_centres=6, inputs="well_block_means",
        correction="control_aware", output_scale="none",
    ).n_params  # fmt: skip
    config = _case(folder, KERNEL, size, "{}")
    config.write_text(config.read_text().replace('name = "pg_lstm"', 'name = "kernel_rbf"'))
    composition.start(config)
    iterates = _iterates(folder)
    keys = _history_keys(folder)
    assert len(iterates) >= 2
    for iterate in iterates:
        _check_bounds(iterate, keys)
    theta = [it["state"][2:] for it in iterates]
    assert np.any(theta[0] != 0)
    assert not np.array_equal(theta[-1], theta[0])
    assert (folder / "runs" / "run" / INITIALIZATION_FILE).is_file()
