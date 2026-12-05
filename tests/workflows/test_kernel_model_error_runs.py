"""``kernel_rbf`` with well inputs through the workflow, and its refusals.

A stub deck simulator (files in the member's folder, nothing simulated) and planted block
states drawn from the member's ``x``: the effective simulator answers the model's inputs
``MEC:X<j>:<well>`` at iteration 0, the model is initialized and every later forecast is
``g + r`` from the states. With ``[validation]`` a held-out well's model, or a held-out
output, has no residual; ``observed = true`` with held-out data is refused, as are the
other combinations the initialization cannot run with, before any run.
"""

from collections.abc import Iterator, Sequence
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.typing import NDArray

from apex.algorithms.data_assimilation.algorithm import ForecastRequest, Step
from apex.core.errors import ConfigError
from apex.core.plugins import simulators
from apex.core.simulation import INITIALIZATION_FILE, MemberInput
from apex.domain.observations import DataKey
from apex.services import composition
from apex.services.validation import validate_history_match
from apex.storage.inputs import read_observation_section
from apex.workflows.kernel_model_error import KernelRBFModel

# Report steps 1..4; P1 shut at step 2.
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
N_CP = 10


def _simulated(x: NDArray[np.float64]) -> dict[str, float]:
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
        assert "kernel_params" not in member.state  # the deck never sees eta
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
    """Block states at three cells drawn from the member's ``x`` (smoothly, so x matters)."""

    label = "planted case"

    def __init__(self, x: NDArray[np.float64]) -> None:
        base = np.random.default_rng(0)
        self.statics = {n: base.uniform(1, 2, 3) for n in
                        ("DX", "DY", "DZ", "PERMX", "PERMY", "PERMZ", "PORO")}  # fmt: skip
        self.dynamics = [
            {n: base.uniform(0.1, 1, 3) + 0.1 * np.tanh(x) for n in
             ("PRESSURE", "SOIL", "SWAT", "OIL_DEN", "WAT_DEN")}
            for _ in DATES
        ]  # fmt: skip
        self.bhp = base.uniform(0.5, 1.5, len(DATES)) + 0.1 * float(x[0])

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
    simulators.register("test_kernel_stub_deck")(StubDeck)
    monkeypatch.setattr(KernelRBFModel, "case_states",
                        lambda self, case: _States(np.load(case.with_suffix(".npy"))))  # fmt: skip
    try:
        yield
    finally:
        simulators._factories.pop("test_kernel_stub_deck")


OPTIONS = (
    'schedule_file = "Hist", report_steps = [1, 2, 3, 4], producers = ["P1"], '
    f'injectors = ["I1"], n_centres = {N_CP}, report_dates = '
    '["2000-01-02", "2000-01-12", "2000-02-01", "2000-03-01"], locality_threshold = 0.0'
)


LOCALIZED = (
    'name = "gies"\nstrategy = { name = "rlmmac" }\nmax_iterations = 2\n'
    'localization = { name = "adaptive_prior" }'
)


def _case(
    directory: Path,
    *,
    validation: str = "",
    options: str = "",
    method: str = "",
    extra: str = "",
    observed: bool = False,
) -> Path:
    method = method or LOCALIZED
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "Hist").write_text(SCHEDULE)
    n_params = KernelRBFModel(schedule_file=directory / "Hist", report_steps=[1, 2, 3, 4],
                              producers=["P1"], injectors=["I1"], n_centres=N_CP,
                              report_dates=DATES, observed=observed).n_params  # fmt: skip
    values = _simulated(np.full(N_X, 0.3))
    rows = ["time,datatype,value,variance"]
    for key, value in values.items():
        datatype, _, time = key.partition("@")
        rows.append(f"{time},{datatype},{value + 0.5},0.25")
    (directory / "observations.csv").write_text("\n".join(rows) + "\n")
    config = directory / "config.toml"
    config.write_text(
        f"""
[run]
name = "run"
seed = 4

[[state.variables]]
name = "x"
size = {N_X}

[[state.variables]]
name = "kernel_params"
size = {n_params}

[prior]
ensemble_size = 12
generator = {{ name = "gaussian", options = {{ mean = 0.0, std = 1.0 }} }}

[observations]
file = "observations.csv"

[case]
kind = "real"

[simulator]
name = "test_kernel_stub_deck"

[model_error]
name = "kernel_rbf"
options = {{ {OPTIONS}{options} }}
{validation}
[method]
{method}
{extra}
"""
    )
    return config


def test_a_well_model_runs_through_the_workflow(tmp_path: Path) -> None:
    """The deck path: the inputs come back as MEC:X keys, iteration 0 is g + r(eta0)."""
    result = composition.start(_case(tmp_path))
    assert [r.iteration for r in result.history if r.accepted][-1] >= 1
    run = tmp_path / "runs" / "run"
    saved = np.load(run / "checkpoints" / "iter_0.npz")
    with np.load(run / INITIALIZATION_FILE) as stored:
        np.testing.assert_array_equal(saved["state"][N_X:], stored["_parameters"])
    model = composition.forecast_stack(composition.load_config(tmp_path / "config.toml"),
                                       checks=False).model_error  # fmt: skip
    assert isinstance(model, KernelRBFModel)
    keys = list(read_observation_section(composition.load_config(tmp_path / "config.toml")
                                         .observations).keys)  # fmt: skip
    # A worker's reading of member 3's states gives the saved residuals.
    member = 3
    x, theta = saved["state"][:N_X, member], saved["state"][N_X:, member]
    case = tmp_path / "case"
    np.save(case.with_suffix(".npy"), x)
    r = model.residuals(case, theta, model.residual_keys(keys))
    np.testing.assert_allclose(saved["auxiliary_predicted"][:, member], r, rtol=1e-12, atol=1e-12)
    g = np.array([_simulated(x)[f"{k.datatype}@{k.time}"] for k in keys])
    np.testing.assert_allclose(saved["predicted"][:, member], g + r, rtol=1e-12)


def test_a_held_out_well_has_no_residual_and_validate_says_so(tmp_path: Path) -> None:
    config = _case(tmp_path, validation='[validation]\ncv = { wells = ["I1"] }\n')
    validation = validate_history_match(config)
    assert validation.valid, validation.errors
    assert validation.plan is not None
    assert any("I1 has no datum the run assimilates" in w for w in validation.plan.warnings)
    result = composition.start(config)
    run = tmp_path / "runs" / "run"
    with np.load(run / INITIALIZATION_FILE) as stored:
        assert '"inactive": ["I1"]' in str(stored["_record"])
    model = KernelRBFModel(schedule_file=tmp_path / "Hist", report_steps=[1, 2, 3, 4],
                           producers=["P1"], injectors=["I1"], n_centres=N_CP,
                           report_dates=DATES)  # fmt: skip
    i1 = model.groups[1].rows
    assert np.all(result.posterior[N_X:][i1] == 0)  # stays 0 through every update
    saved = np.load(run / "checkpoints" / "iter_0.npz")
    names = [str(k) for k in saved["auxiliary_keys"]]
    rows = [i for i, n in enumerate(names) if "WBHP:I1" in n]
    assert np.all(saved["auxiliary_predicted"][rows] == 0)


def test_a_held_out_output_keeps_zero_weights(tmp_path: Path) -> None:
    config = _case(tmp_path, validation='[validation]\ncv = { datatypes = ["WWCT:P1"] }\n')
    validation = validate_history_match(config)
    assert validation.plan is not None, validation.errors
    assert any("WWCT have no assimilated datum" in w for w in validation.plan.warnings)
    result = composition.start(config)
    model = KernelRBFModel(schedule_file=tmp_path / "Hist", report_steps=[1, 2, 3, 4],
                           producers=["P1"], injectors=["I1"], n_centres=N_CP,
                           report_dates=DATES)  # fmt: skip
    p1 = result.posterior[N_X:][model.groups[0].rows]
    weights = model.groups[0].layout.weights(p1)
    assert np.all(weights[2] == 0)  # WWCT
    assert np.any(weights[0] != 0)  # WOPR


def test_observed_inputs_with_held_out_data_are_refused(tmp_path: Path) -> None:
    config = _case(tmp_path, validation='[validation]\ncv = { wells = ["I1"] }\n',
                   options=", observed = true", observed=True)  # fmt: skip
    with pytest.raises(ConfigError, match="observed = true"):
        composition.build_run(composition.load_config(config))


def test_a_resume_right_after_the_first_checkpoint_equals_an_uninterrupted_run(
    tmp_path: Path,
) -> None:
    """GIES's mean model runs at the initialized mean; a resume from iteration 0 continues."""
    whole = composition.start(_case(tmp_path / "whole"))
    composition.start(_case(tmp_path / "parts"), max_steps=0)
    resumed = composition.resume(tmp_path / "parts" / "runs" / "run")
    np.testing.assert_array_equal(resumed.posterior, whole.posterior)


def test_a_fresh_start_removes_a_stale_initialization(tmp_path: Path) -> None:
    clean = composition.start(_case(tmp_path / "clean"), max_steps=1)
    config = _case(tmp_path / "stale")
    run = tmp_path / "stale" / "runs" / "run"
    run.mkdir(parents=True)
    # Another model's arrays (wrong sizes): read by a model during iteration 0, it would fail.
    stale = {"mode": np.array(0), "0:axes": np.array([0, 1, 2])}
    np.savez(run / INITIALIZATION_FILE, **stale)  # type: ignore[arg-type]
    again = composition.start(config, max_steps=1)
    np.testing.assert_array_equal(again.posterior, clean.posterior)


def test_the_composition_refuses_what_the_initialization_cannot_run_with(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = composition.load_config(_case(tmp_path))
    layout = composition.build_layout(config)
    observations = read_observation_section(config.observations)
    model = composition.forecast_stack(config, layout, observations, checks=False).model_error
    with pytest.raises(ConfigError, match="data_transforms"):
        composition.check_initialized_model(config, model, layout, observations, None,
                                            transformed=True)  # fmt: skip
    surrogate = config.model_copy(update={"surrogate": SimpleNamespace(model_file="m.json")})
    with pytest.raises(ConfigError, match=r"\[surrogate\]"):
        composition.check_initialized_model(surrogate, model, layout, observations, None)

    class TwoRequests:
        def start(self, setup: object) -> Step:
            state = np.zeros((layout.n_state, 4))
            ids = np.arange(4)
            return Step(
                requests=[ForecastRequest("a", 0, state, ids), ForecastRequest("b", 0, state, ids)],
                iteration=0,
            )

    monkeypatch.setattr(composition, "_build_method", lambda *a, **k: TwoRequests())
    with pytest.raises(ConfigError, match="first step forecasts the prior alone"):
        composition.check_initialized_model(config, model, layout, observations, None)

    class Remote:
        remote = True

    with pytest.raises(ConfigError, match="remote members"):
        composition.refuse_remote_state_inputs(Remote(), model)


def test_physics_only_predictions_strip_the_models_own_variable() -> None:
    section = SimpleNamespace(name="kernel_rbf", options={})
    assert composition.model_error_state_variable(section) == "kernel_params"  # type: ignore[arg-type]
    section = SimpleNamespace(name="pg_lstm", options={})
    assert composition.model_error_state_variable(section) == "nn_params"  # type: ignore[arg-type]
    section = SimpleNamespace(name="kernel_rbf", options={"state_variable": "eta"})
    assert composition.model_error_state_variable(section) == "eta"  # type: ignore[arg-type]


def test_a_request_without_covered_keys_reads_no_input_rows() -> None:
    model = KernelRBFModel(inputs="state", datatypes=["y"], input_size=1, n_centres=4, mask=False)
    keys = [DataKey("c0", "other")]
    assert model.datum_input_keys(keys) == []
    values = model.datum_residuals(keys, [], np.zeros((0, 0)), {}, np.zeros(model.n_params))
    np.testing.assert_array_equal(values, [0.0])
