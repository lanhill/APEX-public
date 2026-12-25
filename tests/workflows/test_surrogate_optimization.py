"""Optimization with a surrogate (validation 4).

The simulator is a toy reservoir in this process (each injector produces ``20 perm sqrt(x)``
of oil a year and injects ``x`` of water), and the surrogate a test-only least-squares map
on the features ``sqrt(x)``, ``x`` (and ``perm sqrt(x)``, ``perm``), which reproduces it
exactly: the surrogate's objective equals the simulator's to round-off, an independent
reference for the whole path (build over the controls, the journal's two contexts, checks,
the simulator's optimum, resume). A ``bias`` makes a deliberately wrong surrogate for the
checks' failure policies.
"""

import datetime as dt
import json
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar, Self, cast

import numpy as np
import pytest
from numpy.typing import NDArray
from typer.testing import CliRunner

from apex.cli.main import app
from apex.core.errors import ConfigError, SurrogateDomainError, WorkflowError
from apex.core.plugins import simulators, surrogate_models
from apex.core.simulation import MemberInput
from apex.core.surrogates import SurrogateCapabilities, SurrogateInputs, SurrogateParts
from apex.domain.observations import DataKey
from apex.domain.optimization import OptimizationConfig
from apex.domain.surrogate import GateResult, SnapshotSet
from apex.services import optimization, surrogates
from apex.storage import optimization_directory as layout
from apex.workflows.simulated_objective import evaluation_key
from apex.workflows.surrogate_optimization import STATE_FILE, SurrogateCheckFailed

TIMES = [f"{2001 + k}-01-01" for k in range(4)]


class ToyReservoir:
    """Field totals of the toy reservoir; counts its runs."""

    runs = 0

    def run(self, member: MemberInput, keys: Sequence[DataKey]) -> NDArray[np.float64]:
        type(self).runs += 1
        inj = np.asarray(member.state["inj"], dtype=float)
        perm = float(np.asarray(member.state.get("perm", [1.0]))[0])
        totals = {
            "FOPT": 20.0 * perm * float(np.sum(np.sqrt(inj))),
            "FWIT": float(np.sum(inj)),
            # A vector no objective reads: a build's fit-only response.
            "FPR": 200.0 - 0.1 * float(np.sum(inj)),
        }
        start = dt.date(2000, 1, 1)
        return np.array([
            (dt.date.fromisoformat(k.time) - start).days if k.datatype == "TIME"
            else totals[k.datatype] * (TIMES.index(k.time) + 1)
            for k in keys
        ], dtype=float)  # fmt: skip


class _Features:
    """Least squares on ``sqrt(x)``, ``x`` (and ``perm sqrt(x)``, ``perm``), plus ``bias``."""

    version = "1"

    def __init__(self, bias: float = 0.0) -> None:
        self.bias = bias
        self.keys: tuple[DataKey, ...] = ()
        self.weights = np.zeros((0, 0))

    @staticmethod
    def _features(inputs: SurrogateInputs) -> NDArray[np.float64]:
        x = np.asarray(inputs["inj"], dtype=np.float64)
        rows = [np.sqrt(x), x]
        if "perm" in inputs:
            perm = np.asarray(inputs["perm"], dtype=np.float64)[:1]
            rows += [perm * np.sqrt(x), perm]
        return np.vstack([*rows, np.ones((1, x.shape[1]))])

    def fit(self, snapshots: SnapshotSet, rng: np.random.Generator) -> None:
        self.keys = snapshots.keys
        features = self._features(snapshots.inputs)
        solution, *_ = np.linalg.lstsq(features.T, snapshots.outputs.T, rcond=None)
        self.weights = np.ascontiguousarray(solution.T)

    def coordinates(
        self, inputs: SurrogateInputs
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        x = np.asarray(inputs["inj"], dtype=np.float64)
        return np.ascontiguousarray(x), np.zeros(x.shape[1])

    def predict(self, inputs: SurrogateInputs, keys: Sequence[DataKey]) -> NDArray[np.float64]:
        rows = [self.keys.index(k) for k in keys]
        values = self.weights @ self._features(inputs)
        biased = [
            r for r in rows if self.keys[r].datatype == "FOPT"
        ]  # a wrong oil, never a wrong TIME
        values[biased] *= 1.0 + self.bias
        return np.ascontiguousarray(values[rows])

    def to_arrays(self) -> SurrogateParts:
        own = {"bias": self.bias, "keys": [[k.time, k.datatype, k.index] for k in self.keys]}
        return own, {"weights": self.weights}

    @classmethod
    def from_arrays(
        cls, manifest: Mapping[str, object], arrays: Mapping[str, NDArray[np.generic]]
    ) -> Self:
        model = cls(bias=float(manifest["bias"]))  # type: ignore[arg-type]
        model.keys = tuple(DataKey(t, d, i) for t, d, i in manifest["keys"])  # type: ignore[attr-defined]
        model.weights = np.asarray(arrays["weights"], dtype=np.float64)
        return model


@pytest.fixture(autouse=True)
def _registered() -> Iterator[type[ToyReservoir]]:
    simulators.register("test_toy_surrogate_reservoir")(ToyReservoir)
    surrogate_models.register("test_toy_features")(_Features)
    ToyReservoir.runs = 0
    try:
        yield ToyReservoir
    finally:
        simulators._factories.pop("test_toy_surrogate_reservoir")
        surrogate_models.remove("test_toy_features")


CASE = """
[optimization]
name = "{name}"
seed = 5

[[controls.variables]]
name = "inj"
initial = [300.0, 250.0]
lower = 10.0
upper = 400.0
variance = 100.0

[objective]
name = "npv"
options = {{ start = "2000-01-01", times = {times}, wop = 1.0, wwi = 1.0, disc = 0.08, \
obj_scaling = -1.0 }}

[optimizer]
name = "enopt"
options = {{ ne = 6, maxiter = {maxiter}, alpha = 0.1, resample = 1 }}

[simulator]
name = "test_toy_surrogate_reservoir"

[execution]
name = "serial"
options = {{ retries = 0 }}
{extra}
"""

BUILD = """
[surrogate]
name = "{name}"
model = "test_toy_features"
options = {{ bias = {bias} }}
seed = 3

[case]
config_file = "{case}"
outputs = "responses"

[design]
plan = "lhs"
training = 10
held_out = 5
{box}
"""


def _case(folder: Path, name: str, *, maxiter: int = 6, extra: str = "") -> Path:
    path = folder / f"{name}.toml"
    path.write_text(
        CASE.format(name=name, times=json.dumps(TIMES), maxiter=maxiter, extra=extra),
        encoding="utf-8",
    )
    return path


def _build(folder: Path, *, bias: float = 0.0, box: str = "", case: str = "case.toml") -> Path:
    """Build the surrogate of ``case`` (written by the caller); return its manifest."""
    path = folder / "build.toml"
    path.write_text(BUILD.format(name="toy_build", bias=bias, case=case, box=box), "utf-8")
    result = surrogates.build(path)
    assert result.summary.status == "complete"
    return result.path / "model" / "surrogate.json"


def _with_surrogate(model: Path, **options: object) -> str:
    lines = [f'model_file = "{model}"']
    lines += [f"{k} = {json.dumps(v)}" for k, v in options.items()]
    return "[surrogate]\n" + "\n".join(lines)


def test_a_build_over_an_optimizations_controls_ranks_its_objective(tmp_path: Path) -> None:
    _case(tmp_path, "case")
    model = _build(tmp_path)
    gate = json.loads((model.parent.parent / "gate.json").read_text())
    assert gate["passed"]
    # The objective's ranking of the held-out runs is gated too.
    assert gate["rank"]["correlation"] == pytest.approx(1.0)
    assert {d["datatype"] for d in gate["datatypes"]} == {"FOPT", "FWIT", "TIME"}
    assert all(d["error"] < 1e-10 for d in gate["datatypes"])
    design = np.load(model.parent.parent / "design.npz")
    held = design["held_out_0"]
    assert held.shape == (2, 5)
    assert np.all((held >= 10.0) & (held <= 400.0))


def test_an_optimization_with_an_exact_surrogate_reports_the_simulators_optimum(
    tmp_path: Path,
) -> None:
    _case(tmp_path, "case")
    model = _build(tmp_path)
    plain = optimization.optimize(_case(tmp_path, "plain"))
    built_runs = ToyReservoir.runs = 0
    run = optimization.optimize(
        _case(tmp_path, "fast", extra=_with_surrogate(model, check_every=2))
    )
    rows = layout.read_evaluations(run.run_dir)
    by_source = {s: [r for r in rows if r.get("source") == s] for s in ("surrogate", "simulator")}
    assert by_source["surrogate"]
    assert by_source["simulator"]
    assert len(by_source["surrogate"]) + len(by_source["simulator"]) == len(rows)
    # Only the checks and the optimum ran the simulator.
    assert ToyReservoir.runs - built_runs == len(by_source["simulator"])
    history = layout.read_history(run.run_dir)
    checks = [r["surrogate_check"] for r in history if "surrogate_check" in r]
    assert checks
    assert all(c["passed"] for c in checks)
    assert [c["iteration"] for c in checks] == [r["iteration"] for r in history
                                                if r["iteration"] % 2 == 0
                                                and r["kind"] == "step"]  # fmt: skip
    result = layout.read_result(run.run_dir)
    assert result["surrogate"]["objective_source"] == "simulator"
    assert result["objective"] == pytest.approx(result["surrogate_objective"], rel=1e-10)
    # An exact surrogate takes the plain run's path (to round-off in the objective).
    np.testing.assert_allclose(run.result.x, plain.result.x, rtol=1e-8)


def test_the_journal_keeps_the_two_sources_apart(tmp_path: Path) -> None:
    """The surrogate's rows are never a plain run's; the simulator's are."""
    _case(tmp_path, "case")
    model = _build(tmp_path)
    config_path = _case(tmp_path, "fast", extra=_with_surrogate(model, check_every=1))
    run = optimization.optimize(config_path)
    plain_context = optimization.evaluation_context(
        optimization.load_optimization_config(_case(tmp_path, "case"))
    )
    rows = layout.read_evaluations(run.run_dir)
    x = np.asarray(layout.read_result(run.run_dir)["x"])
    assert evaluation_key(x, 0, plain_context) in {
        r["key"] for r in rows if r["source"] == "simulator"
    }
    surrogate_keys = {r["key"] for r in rows if r["source"] == "surrogate"}
    assert evaluation_key(x, 0, plain_context) not in surrogate_keys
    # A plain objective on this journal reuses the simulator's rows and none of the
    # surrogate's: it simulates exactly the controls the simulator never evaluated.
    config = optimization.load_optimization_config(config_path).model_copy(
        update={"surrogate": None}
    )
    _, problem, _ = optimization.build(config)
    simulated = {r["key"] for r in rows if r["source"] == "simulator"}
    surrogate_only = [r for r in rows if r["source"] == "surrogate"]
    ToyReservoir.runs = 0
    problem.objective(x.reshape(-1, 1), np.zeros(1, dtype=np.int64))
    assert ToyReservoir.runs == 0
    assert evaluation_key(x, 0, plain_context) in simulated
    assert surrogate_only  # evaluated by the surrogate only: not reusable without it


def test_a_resume_after_a_check_step_is_bit_identical(tmp_path: Path) -> None:
    _case(tmp_path, "case")
    model = _build(tmp_path)
    extra = _with_surrogate(model, check_every=2)
    whole = optimization.optimize(_case(tmp_path, "whole", extra=extra))
    part = optimization.optimize(_case(tmp_path, "part", extra=extra), max_iterations=2)
    assert any("surrogate_check" in r for r in layout.read_history(part.run_dir))
    resumed = optimization.resume(part.run_dir)
    assert [r["x"] for r in layout.read_history(resumed.run_dir)] == [
        r["x"] for r in layout.read_history(whole.run_dir)
    ]
    np.testing.assert_array_equal(resumed.result.x, whole.result.x)
    assert (
        layout.read_result(resumed.run_dir)["objective"]
        == (layout.read_result(whole.run_dir)["objective"])
    )


def test_a_biased_surrogate_stops_or_switches_to_the_simulator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _case(tmp_path, "case")
    model = _build(tmp_path)
    # The model passed its gate; it goes wrong afterwards (a stand-in for a model that is
    # wrong where the optimizer goes): its bias is changed in memory, not in its files.
    original = _Features.predict

    def biased(self: _Features, inputs: SurrogateInputs, keys: Sequence[DataKey]) -> np.ndarray:
        self.bias = 0.2
        return original(self, inputs, keys)

    monkeypatch.setattr(_Features, "predict", biased)
    surrogates.fitted_model.cache_clear()
    stop = _case(tmp_path, "stop", extra=_with_surrogate(model, check_every=1))
    with pytest.raises(SurrogateCheckFailed, match="check at step 1 failed"):
        optimization.optimize(stop)
    history = layout.read_history(tmp_path / "runs" / "stop")
    assert [r["kind"] for r in history] == ["start"]  # the last checkpoint: the start

    switch = _case(
        tmp_path, "switch",
        extra=_with_surrogate(model, check_every=1, on_check_failure="simulator"),
    )  # fmt: skip
    run = optimization.optimize(switch)
    state = json.loads((run.run_dir / STATE_FILE).read_text())
    assert state["switched"]
    assert state["switched_at"] == 1
    assert [c["passed"] for c in state["checks"]] == [False]
    # From the switch on, every evaluation is the simulator's: the run is the plain one's.
    plain = optimization.optimize(_case(tmp_path, "plain"))
    np.testing.assert_array_equal(run.result.x, plain.result.x)
    assert layout.read_result(run.run_dir)["surrogate"]["switched_to_simulator"]
    # A resume of the switched run keeps the switch.
    assert optimization.resume(run.run_dir).finished


def test_controls_outside_the_domain_stop_or_go_to_the_simulator(tmp_path: Path) -> None:
    _case(tmp_path, "case")
    model = _build(tmp_path, box="[design.box]\ninj = [295.0, 305.0]")
    with pytest.raises(SurrogateDomainError, match="outside the surrogate's validated domain"):
        optimization.optimize(_case(tmp_path, "stop", extra=_with_surrogate(model)))
    run = optimization.optimize(
        _case(tmp_path, "sim", extra=_with_surrogate(model, outside="simulator"))
    )
    rows = layout.read_evaluations(run.run_dir)
    assert any(r["source"] == "simulator" for r in rows)
    assert "extrapolated_evaluations" not in layout.read_result(run.run_dir)["surrogate"]


def test_controls_outside_the_domain_extrapolated_by_the_surrogate(tmp_path: Path) -> None:
    """outside = "surrogate" (the user's explicit choice, 2026-11-27): the surrogate answers the
    columns outside its domain too; their rows are marked and counted, the simulator makes only
    the optimum's run."""
    _case(tmp_path, "case")
    model = _build(tmp_path, box="[design.box]\ninj = [295.0, 305.0]")
    run = optimization.optimize(
        _case(
            tmp_path,
            "extra",
            extra=_with_surrogate(
                model, outside="surrogate", check_every=0, final_ensemble_check=False
            ),
        )
    )
    rows = layout.read_evaluations(run.run_dir)
    marked = [r for r in rows if r.get("extrapolated")]
    assert marked
    assert all(r["source"] == "surrogate" for r in marked)
    simulated = [r for r in rows if r["source"] == "simulator"]
    result = layout.read_result(run.run_dir)
    assert len(simulated) == len(result["objective_per_realization"])  # the optimum only
    assert result["surrogate"]["extrapolated_evaluations"] == len(marked)
    assert result["surrogate"]["simulator_evaluations"] == len(simulated)
    # With checks: an accepted step outside the domain is checked, the check marked.
    checked = optimization.optimize(
        _case(
            tmp_path,
            "checked",
            extra=_with_surrogate(
                model, outside="surrogate", check_every=1, final_ensemble_check=False
            ),
        )
    )
    checks = json.loads((checked.run_dir / STATE_FILE).read_text())["checks"]
    assert checks
    assert all(c.get("skipped") is None for c in checks)
    assert any(c.get("extrapolated") for c in checks)


def test_a_robust_optimization_gives_each_design_member_a_realization(tmp_path: Path) -> None:
    np.savez(tmp_path / "perm.npz", perm=np.array([[1.0, 0.5, 1.5]]))
    extra = '[model]\nrealizations_file = "perm.npz"'
    _case(tmp_path, "case", extra=extra)
    model = _build(tmp_path)
    design = np.load(model.parent.parent / "design.npz")
    names = [str(n) for n in design["variables"]]
    perm = design[f"held_out_{names.index('perm')}"]
    np.testing.assert_array_equal(perm[0], [1.0, 0.5, 1.5, 1.0, 0.5])  # ids 0..4 mod 3
    run = optimization.optimize(
        _case(tmp_path, "robust", extra=extra + "\n" + _with_surrogate(model, check_every=2))
    )
    result = layout.read_result(run.run_dir)
    assert len(result["objective_per_realization"]) == 3
    assert result["objective"] == pytest.approx(result["surrogate_objective"], rel=1e-10)


def test_an_optimizations_model_never_records_a_constant_input(tmp_path: Path) -> None:
    """One realization is one value in every run; earlier code must still read the model.
    A history match finds it in the build's snapshots."""
    np.savez(tmp_path / "perm.npz", perm=np.array([[1.0]]))
    _case(tmp_path, "case", extra='[model]\nrealizations_file = "perm.npz"')
    model = _build(tmp_path)
    manifest = surrogates.load_surrogate(model).manifest
    assert "constant_inputs" not in model.read_text()
    assert manifest.input_sizes is not None
    assert "perm" in manifest.input_sizes
    assert not manifest.records_constants()
    found = surrogates._recorded_inputs(model, manifest)
    assert found is not None
    assert found.constant is not None
    np.testing.assert_array_equal(found.constant["perm"], [1.0])


class _StateOnlyFeatures(_Features):
    """The same map, declared a model of the state alone."""

    capabilities = SurrogateCapabilities(inputs=frozenset({"state"}))


def test_a_build_for_an_optimization_refuses_a_plugin_without_controls(tmp_path: Path) -> None:
    """An optimization needs a model of the
    controls, so a build of its responses refuses one of the state alone before any run."""
    _case(tmp_path, "case")
    text = BUILD.format(name="state_only", bias=0.0, case="case.toml", box="")
    (tmp_path / "state.toml").write_text(text.replace('"test_toy_features"', '"test_state_only"'))
    surrogate_models.register("test_state_only")(_StateOnlyFeatures)
    try:
        with pytest.raises(ConfigError) as planned:
            surrogates.plan_build(surrogates.load_surrogate_config(tmp_path / "state.toml"))
        with pytest.raises(ConfigError) as built:
            surrogates.build(tmp_path / "state.toml")
    finally:
        surrogate_models.remove("test_state_only")
    for error in (planned, built):
        message = str(error.value)
        assert "plugin 'test_state_only' cannot serve optimization: inputs: controls" in message
        assert "use a surrogate that takes controls" in message
    assert ToyReservoir.runs == 0


def test_validate_reports_an_unknown_plugin_and_a_bad_objective_option(tmp_path: Path) -> None:
    # The objective's options are given to its plugin while the keys are read: a refusal
    # there is said as text beside the unknown surrogate plugin, not as a traceback.
    case = _case(tmp_path, "case")
    case.write_text(case.read_text().replace("wop = 1.0", "no_such_option = 1.0"))
    text = BUILD.format(name="bad", bias=0.0, case="case.toml", box="")
    (tmp_path / "bad.toml").write_text(text.replace('"test_toy_features"', '"no_such_model"'))

    with pytest.raises(ConfigError) as error:
        surrogates.plan_build(surrogates.load_surrogate_config(tmp_path / "bad.toml"))
    assert "unknown surrogate_models plugin 'no_such_model'" in str(error.value)
    assert "no_such_option" in str(error.value)
    planned = CliRunner().invoke(app, ["validate", str(tmp_path / "bad.toml")])
    assert planned.exit_code == 1
    assert "no_such_model" in planned.output
    assert "no_such_option" in planned.output
    assert "Traceback" not in planned.output
    assert not isinstance(planned.exception, (TypeError, ValueError))


def test_what_an_optimization_with_a_surrogate_refuses(tmp_path: Path) -> None:
    _case(tmp_path, "case")
    model = _build(tmp_path)
    # Other inputs: the model arrays of a robust optimization the model never saw.
    np.savez(tmp_path / "perm.npz", perm=np.array([[1.0, 2.0]]))
    robust = '[model]\nrealizations_file = "perm.npz"\n'
    other = _case(tmp_path, "other", extra=robust + _with_surrogate(model))
    with pytest.raises(ConfigError, match="fitted on inputs"):
        optimization.optimize(other)
    text = BUILD.format(name="prior", bias=0.0, case="case.toml", box="")
    (tmp_path / "prior.toml").write_text(text.replace('"lhs"', '"prior"'))
    with pytest.raises(ConfigError, match="does not suit an optimization"):
        surrogates.build(tmp_path / "prior.toml")
    text = BUILD.format(name="obs", bias=0.0, case="case.toml", box="")
    (tmp_path / "obs.toml").write_text(text.replace('"responses"', '"observations"'))
    with pytest.raises(ConfigError, match="no observations"):
        surrogates.build(tmp_path / "obs.toml")


def test_a_ropt_run_with_a_surrogate_resumes_bit_identically(tmp_path: Path) -> None:
    pytest.importorskip("ropt")
    options = (
        '{ method = "scipy/slsqp", maxiter = 30, number_of_perturbations = 4, '
        "perturbation_magnitude = 0.5, max_batches = 200 }"
    )
    _case(tmp_path, "case")
    model = _build(tmp_path)
    extra = _with_surrogate(model, check_every=2)

    def ropt_case(name: str) -> Path:
        path = _case(tmp_path, name, extra=extra)
        text = path.read_text().replace(
            'name = "enopt"\noptions = { ne = 6, maxiter = 6, alpha = 0.1, resample = 1 }',
            f'name = "ropt"\noptions = {options}',
        )
        path.write_text(text)
        return path

    whole = optimization.optimize(ropt_case("rwhole"))
    part = optimization.optimize(ropt_case("rpart"), max_iterations=2)
    resumed = optimization.resume(part.run_dir)
    assert layout.read_history(resumed.run_dir) == layout.read_history(whole.run_dir)


def test_the_plan_counts_the_surrogates_evaluations_apart(tmp_path: Path) -> None:
    _case(tmp_path, "case")
    model = _build(tmp_path)
    plain = optimization.plan_optimization(
        optimization.load_optimization_config(_case(tmp_path, "plain"))
    )
    fast = optimization.plan_optimization(
        optimization.load_optimization_config(
            _case(tmp_path, "fast", extra=_with_surrogate(model, check_every=2))
        )
    )
    assert fast.surrogate_evaluations == plain.max_evaluations
    # Three checks, the optimum and the last step's ensemble (ne = 6 members), one model.
    assert fast.max_simulator_runs == 6 // 2 + 1 + 6
    either = optimization.plan_optimization(
        optimization.load_optimization_config(
            _case(
                tmp_path,
                "either",
                extra=_with_surrogate(model, outside="simulator", check_every=3),
            )
        )
    )
    assert plain.max_evaluations is not None
    # A plain run: its evaluations only ([optimization] final_ensemble is off by default).
    assert plain.max_simulator_runs == plain.max_evaluations
    on = optimization.plan_optimization(
        optimization.load_optimization_config(_with_final_ensemble(_case(tmp_path, "on")))
    )
    assert on.max_simulator_runs == plain.max_evaluations + 6  # and its final ensemble
    assert either.max_simulator_runs == plain.max_evaluations + 6 // 3 + 1 + 6
    without = optimization.plan_optimization(
        optimization.load_optimization_config(
            _case(tmp_path, "without", extra=_with_surrogate(model, final_ensemble_check=False))
        )
    )
    assert without.max_simulator_runs == 1  # no step checks by default: the optimum alone


MULTI = """
[[objectives]]
name = "npv"
options = {{ start = "2000-01-01", times = {times}, wop = 1.0, wwi = 0.02, disc = 0.08, \
obj_scaling = -1000.0 }}

[[objectives]]
name = "field_total"
label = "water_injected"
options = {{ vector = "FWIT", time = "{last}", scale = 0.001 }}

[optimizer]
name = "nsga2"
options = {{ pop_size = 8, maxiter = 4, transform = true }}
"""


def _multi(folder: Path, name: str, extra: str = "") -> Path:
    path = _case(folder, name, extra=extra)
    text = path.read_text()
    start = text.index("[objective]")
    end = text.index("[simulator]")
    path.write_text(
        text[:start] + MULTI.format(times=json.dumps(TIMES), last=TIMES[-1]) + "\n" + text[end:]
    )
    return path


def test_a_multi_objective_front_is_the_simulators(tmp_path: Path) -> None:
    """A front found with the surrogate is evaluated again by the simulator,
    member by member; with an exact surrogate its objectives, hypervolume and representative
    are the surrogate's to round-off, and the build ranks both objectives."""
    _multi(tmp_path, "case")
    model = _build(tmp_path)
    gate = json.loads((model.parent.parent / "gate.json").read_text())
    assert gate["rank"]["correlation"] == pytest.approx(1.0)
    # A population reaches past the design's box (its domain): those go to the simulator.
    extra = _with_surrogate(model, outside="simulator")
    run = optimization.optimize(_multi(tmp_path, "front", extra=extra))
    front = layout.read_pareto(run.run_dir)
    assert front is not None
    assert front["objective_source"] == "simulator"
    np.testing.assert_allclose(front["objectives"], front["surrogate_objectives"], rtol=1e-9)
    assert front["hypervolume"] == pytest.approx(front["surrogate_hypervolume"], rel=1e-9)
    assert front["dominated_by_simulator"] == []
    assert front["representative"] == front["surrogate_representative"]
    # By hand: the simulator's front points against the same reference point.
    from apex.algorithms.optimization.multiobjective import hypervolume

    points = np.asarray(front["objectives"]).T
    assert front["hypervolume"] == pytest.approx(
        hypervolume(points, front["reference_point"]), rel=1e-12
    )
    result = layout.read_result(run.run_dir)
    assert result["x"] == front["x"][front["representative"]]
    np.testing.assert_allclose(result["objectives"], result["surrogate_objectives"], rtol=1e-9)
    # Every front member, at every realization, was evaluated by the simulator.
    rows = layout.read_evaluations(run.run_dir)
    assert sum(r["source"] == "simulator" for r in rows) >= len(front["x"])


def test_a_crash_inside_the_switch_restarts_on_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The switch is recorded before the old checkpoint is removed: a process ending in
    between must not resume that checkpoint with the simulator (the review of 2026-11-03)."""
    _case(tmp_path, "case")
    model = _build(tmp_path)
    original = _Features.predict

    def biased(self: _Features, inputs: SurrogateInputs, keys: Sequence[DataKey]) -> np.ndarray:
        self.bias = 0.2
        return original(self, inputs, keys)

    monkeypatch.setattr(_Features, "predict", biased)
    surrogates.fitted_model.cache_clear()
    extra = _with_surrogate(model, check_every=1, on_check_failure="simulator")
    whole = optimization.optimize(_case(tmp_path, "whole", extra=extra))

    from apex.workflows import optimization as workflow

    def crash(run_dir: Path) -> None:
        raise RuntimeError("the process ended here")

    monkeypatch.setattr(workflow, "_reset", crash)
    with pytest.raises(RuntimeError, match="ended here"):
        optimization.optimize(_case(tmp_path, "crashed", extra=extra))
    state = json.loads((tmp_path / "runs" / "crashed" / STATE_FILE).read_text())
    assert state["restart_pending"]
    monkeypatch.undo()
    monkeypatch.setattr(_Features, "predict", biased)
    resumed = optimization.resume(tmp_path / "runs" / "crashed")
    np.testing.assert_array_equal(resumed.result.x, whole.result.x)
    assert [r["x"] for r in layout.read_history(resumed.run_dir)] == [
        r["x"] for r in layout.read_history(whole.run_dir)
    ]
    assert not json.loads((resumed.run_dir / STATE_FILE).read_text())["restart_pending"]


def test_the_returned_result_is_the_simulators_and_plain_configs_are_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _case(tmp_path, "case")
    model = _build(tmp_path)
    original = _Features.predict

    def slightly(self: _Features, inputs: SurrogateInputs, keys: Sequence[DataKey]) -> np.ndarray:
        self.bias = 0.001  # within the checks (1 % for totals), not the simulator's value
        return original(self, inputs, keys)

    monkeypatch.setattr(_Features, "predict", slightly)
    surrogates.fitted_model.cache_clear()
    run = optimization.optimize(_case(tmp_path, "fast", extra=_with_surrogate(model)))
    report = layout.read_result(run.run_dir)
    assert report["objective"] != report["surrogate_objective"]
    # What apex optimize prints (the run's result) is result.json's: the simulator's.
    assert float(np.mean(run.result.fun)) == pytest.approx(report["objective"], rel=1e-12)
    plain = optimization.optimize(_case(tmp_path, "plain"))
    assert "surrogate" not in layout.read_config(plain.run_dir)


def test_a_check_of_the_model_draws_within_its_design_box(tmp_path: Path) -> None:
    """A check draws the controls within the box the build spanned, not the controls' wider
    bounds (whose runs would lie outside the domain and fail the check: the review of
    2026-11-03)."""
    _case(tmp_path, "case")
    model = _build(tmp_path, box="[design.box]\ninj = [295.0, 305.0]")
    checked = surrogates.check_surrogate(model, tmp_path / "case.toml", runs=4, seed=3)
    summary = checked.summary
    assert summary.passed, summary.notes
    assert summary.outside == []
    design = np.load(checked.path / "design.npz")
    drawn = design["held_out_0"]
    assert np.all((drawn >= 295.0) & (drawn <= 305.0))


def test_a_stopped_run_goes_on_with_the_simulator_after_its_section_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The way SurrogateCheckFailed's message gives: on_check_failure = "simulator" in the
    run's config.json, then resume. The run starts again with the simulator (its stream at
    the start, not a checkpoint's), and ends as the plain run does."""
    _case(tmp_path, "case")
    model = _build(tmp_path)
    original = _Features.predict

    def biased(self: _Features, inputs: SurrogateInputs, keys: Sequence[DataKey]) -> np.ndarray:
        self.bias = 0.2
        return original(self, inputs, keys)

    monkeypatch.setattr(_Features, "predict", biased)
    surrogates.fitted_model.cache_clear()
    stopped = tmp_path / "runs" / "stopped"
    with pytest.raises(SurrogateCheckFailed):
        optimization.optimize(
            _case(tmp_path, "stopped", extra=_with_surrogate(model, check_every=3))
        )
    config = layout.read_config(stopped)
    config["surrogate"]["on_check_failure"] = "simulator"
    layout.write_config(stopped, config)
    resumed = optimization.resume(stopped)
    plain = optimization.optimize(_case(tmp_path, "plain"))
    np.testing.assert_array_equal(resumed.result.x, plain.result.x)
    assert [r["x"] for r in layout.read_history(stopped)] == [
        r["x"] for r in layout.read_history(plain.run_dir)
    ]
    result = layout.read_result(stopped)
    assert result["surrogate"]["switched_to_simulator"]
    assert "surrogate_objective" not in result  # every value was the simulator's


def test_an_interruption_between_a_checks_runs_and_its_checkpoint_resumes_identically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _case(tmp_path, "case")
    model = _build(tmp_path)
    extra = _with_surrogate(model, check_every=2)
    whole = optimization.optimize(_case(tmp_path, "whole", extra=extra))

    saved = layout.save_checkpoint
    calls = {"n": 0}

    def ends_at_the_second_step(run_dir: Path, state: Mapping[str, object]) -> None:
        calls["n"] += 1
        if calls["n"] == 3:  # the start, step 1, then step 2: after its check's runs
            raise RuntimeError("the process ended here")
        saved(run_dir, state)

    monkeypatch.setattr(layout, "save_checkpoint", ends_at_the_second_step)
    with pytest.raises(RuntimeError, match="ended here"):
        optimization.optimize(_case(tmp_path, "cut", extra=extra))
    monkeypatch.undo()
    cut = tmp_path / "runs" / "cut"
    simulated_before = sum(r["source"] == "simulator" for r in layout.read_evaluations(cut))
    assert simulated_before >= 1  # the check's runs were made and journalled
    resumed = optimization.resume(cut)
    assert [r["x"] for r in layout.read_history(cut)] == [
        r["x"] for r in layout.read_history(whole.run_dir)
    ]
    np.testing.assert_array_equal(resumed.result.x, whole.result.x)
    # The check's simulations were reused, not run again.
    rows = layout.read_evaluations(cut)
    assert len({r["key"] for r in rows}) == len(rows)


def test_a_surrogate_run_without_its_section_and_a_rank_tolerance_without_responses_are_refused(
    tmp_path: Path,
) -> None:
    _case(tmp_path, "case")
    model = _build(tmp_path)
    run = optimization.optimize(
        _case(tmp_path, "fast", extra=_with_surrogate(model)), max_iterations=1
    )
    config = layout.read_config(run.run_dir)
    del config["surrogate"]
    layout.write_config(run.run_dir, config)
    with pytest.raises(ConfigError, match="no longer has \\[surrogate\\]"):
        optimization.resume(run.run_dir)
    text = BUILD.format(name="rank", bias=0.0, case="case.toml", box="")
    text = text.replace(
        'outputs = "responses"', 'outputs = { vectors = ["FOPT"], times = ["2001-01-01"] }'
    )
    (tmp_path / "rank.toml").write_text(text + "\n[gate]\nmin_rank_correlation = 0.9\n")
    with pytest.raises(ConfigError, match="min_rank_correlation"):
        surrogates.load_surrogate_config(tmp_path / "rank.toml")


def test_validating_an_optimization_with_a_surrogate_writes_nothing(tmp_path: Path) -> None:
    _case(tmp_path, "case")
    model = _build(tmp_path)
    config = optimization.load_optimization_config(
        _case(tmp_path, "planned", extra=_with_surrogate(model))
    )
    optimization.plan_optimization(config)
    assert not (tmp_path / "runs" / "planned").exists()


def test_a_copied_model_is_checked_within_the_box_its_manifest_records(tmp_path: Path) -> None:
    """The box travels with the model (its manifest's control_box), so a model copied away
    from its build's design.npz can still be checked (the re-review of 2026-11-03)."""
    import shutil

    _case(tmp_path, "case")
    model = _build(tmp_path, box="[design.box]\ninj = [295.0, 305.0]")
    manifest = json.loads(model.read_text())
    low, high = manifest["control_box"]["inj"]
    assert np.all(np.asarray(low) >= 295.0)
    assert np.all(np.asarray(high) <= 305.0)
    copy = tmp_path / "copy"
    shutil.copytree(model.parent, copy / "model")
    shutil.copy(model.parent.parent / "snapshots.npz", copy / "snapshots.npz")
    assert not (copy / "design.npz").exists()
    checked = surrogates.check_surrogate(
        copy / "model" / "surrogate.json", tmp_path / "case.toml", runs=4, seed=5
    )
    assert checked.summary.passed, checked.summary.notes
    drawn = np.load(checked.path / "design.npz")["held_out_0"]
    assert drawn.shape[0] == len(low) == len(high) == 2
    for entry in range(drawn.shape[0]):
        assert np.all((drawn[entry] >= low[entry]) & (drawn[entry] <= high[entry]))


def test_a_box_of_other_controls_is_refused(tmp_path: Path) -> None:
    """A model built on other controls (another size) or a damaged box is refused with the
    control's name, never drawn misaligned (the review of 2026-11-03)."""
    _case(tmp_path, "case")
    model = _build(tmp_path)
    manifest = json.loads(model.read_text())
    low, high = manifest["control_box"]["inj"]
    for box, message in (
        ([[*low, 10.0], [*high, 20.0]], "3 lower and 3 upper bounds"),
        ([high, low], "finite and ordered"),
    ):
        manifest["control_box"]["inj"] = box
        model.write_text(json.dumps(manifest))
        with pytest.raises(ConfigError, match=message):
            surrogates.check_surrogate(model, tmp_path / "case.toml", runs=2, seed=1)


@pytest.mark.parametrize("extent", ["hull", "mahalanobis"])
def test_a_check_says_when_the_domain_is_narrower_than_its_box(
    tmp_path: Path, extent: str, caplog: pytest.LogCaptureFixture
) -> None:
    _case(tmp_path, "case")
    path = tmp_path / "build.toml"
    text = BUILD.format(name=extent, bias=0.0, case="case.toml", box="")
    path.write_text(text.replace("seed = 3", f'seed = 3\nextent = "{extent}"'), encoding="utf-8")
    built = surrogates.build(path)
    model = built.path / "model" / "surrogate.json"
    with caplog.at_level("WARNING"):
        checked = surrogates.check_surrogate(
            model, tmp_path / "case.toml", runs=6, seed=1, min_inside=0.0
        )
    assert any("narrower" in note for note in checked.summary.notes)
    warned = [
        r for r in caplog.records if r.getMessage() == "surrogate_check_box_wider_than_domain"
    ]
    assert warned
    assert warned[0].__dict__["extent"] == extent
    assert warned[0].__dict__["controls"] == 2


def test_a_manifest_without_a_control_box_keeps_its_bytes(tmp_path: Path) -> None:
    """Models built before control boxes existed, and every history-matching one, keep
    their manifests' bytes and so their identities: the key is written only when given."""
    from apex.storage.surrogate_files import write_surrogate

    _case(tmp_path, "case")
    model = _build(tmp_path)
    loaded = surrogates.load_surrogate(model)
    kwargs = {
        "plugin": loaded.manifest.plugin,
        "model": loaded.model,
        "domain": loaded.domain,
        "provenance": loaded.manifest.provenance,
        "options": loaded.manifest.options,
        "gate": loaded.manifest.gate,
        "snapshots": loaded.manifest.snapshots,
        "fit": loaded.manifest.fit,
        "apex_commit": loaded.manifest.apex_commit,
    }
    without = write_surrogate(tmp_path / "a" / "surrogate.json", **kwargs)  # type: ignore[arg-type]
    explicit = write_surrogate(
        tmp_path / "b" / "surrogate.json",
        control_box=None,
        input_sizes=None,
        control_inputs=None,
        **kwargs,  # type: ignore[arg-type]
    )
    text = without.path.read_text()
    assert "control_box" not in text
    assert "input_sizes" not in text
    assert "control_inputs" not in text
    assert text == explicit.path.read_text()
    assert without.identity == explicit.identity
    # The same model with its box recorded is another file, so another identity.
    assert "control_box" in model.read_text()
    assert loaded.identity != without.identity


# ------------------------------------------------ schedule and refits


def _strip_controls(run_dir: Path) -> None:
    """Rewrite a run's journal as written before controls were journaled."""
    path = run_dir / layout.EVALUATIONS
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    for row in rows:
        row.pop("controls", None)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_the_journal_records_each_evaluations_controls(tmp_path: Path) -> None:
    """Each row's controls give its key again."""
    config_path = _case(tmp_path, "plain", maxiter=3)
    run = optimization.optimize(config_path)
    context = optimization.evaluation_context(optimization.load_optimization_config(config_path))
    rows = layout.read_evaluations(run.run_dir)
    assert rows
    for row in rows:
        controls = np.asarray(row["controls"], dtype=np.float64)
        assert evaluation_key(controls, row["realization"], context) == row["key"]


def test_a_journal_without_controls_replays_and_resumes_bit_identically(tmp_path: Path) -> None:
    whole = optimization.optimize(_case(tmp_path, "whole"))
    part = optimization.optimize(_case(tmp_path, "part"), max_iterations=3)
    _strip_controls(part.run_dir)
    before = len(layout.read_evaluations(part.run_dir))
    runs = ToyReservoir.runs
    resumed = optimization.resume(part.run_dir)
    assert layout.read_history(resumed.run_dir) == layout.read_history(whole.run_dir)
    np.testing.assert_array_equal(resumed.result.x, whole.result.x)
    rows = layout.read_evaluations(resumed.run_dir)
    # The stripped rows were replayed by their keys: only the new ones were simulated.
    assert ToyReservoir.runs - runs == len(rows) - before
    assert [r["key"] for r in rows] == [r["key"] for r in layout.read_evaluations(whole.run_dir)]


def test_default_options_keep_a_surrogate_runs_files(tmp_path: Path) -> None:
    """Without simulate_every and refit nothing of revision 4 is written (today's files)."""
    _case(tmp_path, "case")
    model = _build(tmp_path)
    run = optimization.optimize(_case(tmp_path, "fast", extra=_with_surrogate(model)))
    config = layout.read_config(run.run_dir)
    assert not {"simulate_every", "refit", "refit_rows"} & set(config["surrogate"])
    checkpoint = json.loads((run.run_dir / layout.CHECKPOINT_VALUES).read_text())
    assert "hooks" not in checkpoint["values"]
    history = layout.read_history(run.run_dir)
    new_columns = {"iteration_source", "surrogate_refit", "iterate_reevaluated"}
    assert not any(new_columns & set(r) for r in history)
    assert not any(r.get("scheduled") for r in layout.read_evaluations(run.run_dir))
    result = layout.read_result(run.run_dir)
    assert "refits" not in result["surrogate"]
    assert not (run.run_dir / "surrogates").exists()
    # The same run as one stating the defaults.
    stated = optimization.optimize(
        _case(tmp_path, "stated", extra=_with_surrogate(model, simulate_every=0, refit=False))
    )
    assert layout.read_history(stated.run_dir) == history


def _scheduled_count(history: Sequence[Mapping[str, Any]], every: int, n_r: int = 1) -> int:
    """Return the evaluations the schedule gives the simulator, from the history's counters.

    The start's evaluation serves iteration 1; in step ``i`` the members and the trial
    points serve ``i``, and an iterate evaluated again serves ``i + 1``.
    """

    def scheduled(i: int) -> bool:
        return (i - 1) % every == 0

    previous = history[0]
    count = n_r * int(previous["nfev"])
    for row in history[1:]:
        i = int(row["iteration"])
        members = int(row["member_evaluations"]) - int(previous["member_evaluations"])
        points = int(row["nfev"]) - int(previous["nfev"])
        again = 1 if "iterate_reevaluated" in row else 0
        if scheduled(i):
            count += members + n_r * (points - again)
        if again and scheduled(i + 1):
            count += n_r
        previous = row
    return count


def test_a_schedule_gives_the_simulator_its_iterations(tmp_path: Path) -> None:
    _case(tmp_path, "case")
    model = _build(tmp_path)
    config_path = _case(
        tmp_path,
        "scheduled",
        extra=_with_surrogate(
            model,
            check_every=0,
            simulate_every=2,
            outside="simulator",
            final_ensemble_check=False,
        ),
    )
    built = ToyReservoir.runs
    run = optimization.optimize(config_path)
    history = layout.read_history(run.run_dir)
    steps = [r for r in history if r["kind"] == "step"]
    assert len(steps) >= 3
    assert [r["iteration_source"] for r in steps] == [
        "simulator" if (r["iteration"] - 1) % 2 == 0 else "surrogate" for r in steps
    ]
    rows = layout.read_evaluations(run.run_dir)
    scheduled = [r for r in rows if r.get("scheduled")]
    simulator = [r for r in rows if r["source"] == "simulator"]
    # Every simulator run is the schedule's, or the optimum's (if not in the journal yet).
    assert ToyReservoir.runs - built == len(simulator)
    assert len(simulator) - len(scheduled) <= 1
    assert len(scheduled) == _scheduled_count(history, 2)
    # Each change of source evaluated the iterate again, by the next iteration's source.
    for row in steps[:-1]:
        here = (row["iteration"] - 1) % 2 == 0
        following = row["iteration"] % 2 == 0
        assert ("iterate_reevaluated" in row) == (following != here)
        if "iterate_reevaluated" in row:
            source = "simulator" if following else "surrogate"
            assert row["iterate_reevaluated"]["source"] == source
    result = layout.read_result(run.run_dir)
    assert result["surrogate"]["scheduled_simulator_evaluations"] == len(scheduled)
    assert result["surrogate"]["refits"] == 0
    plan = optimization.plan_optimization(optimization.load_optimization_config(config_path))
    assert plan.max_simulator_runs is not None
    assert len(simulator) <= plan.max_simulator_runs


def test_refits_resume_bit_identically_after_an_interruption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _case(tmp_path, "case")
    model = _build(tmp_path)
    extra = _with_surrogate(model, check_every=1, simulate_every=2, refit=True, outside="simulator")
    whole = optimization.optimize(_case(tmp_path, "whole", extra=extra))
    history = layout.read_history(whole.run_dir)
    refits = [r["surrogate_refit"] for r in history if "surrogate_refit" in r]
    assert [r["iteration"] for r in refits] == [
        r["iteration"] for r in history if r["kind"] == "step" and (r["iteration"] - 1) % 2 == 0
    ]
    assert len(refits) >= 2
    # "all": each refit has the build's 15 runs and every simulator row so far.
    assert all(r["runs"] == 15 + r["rows"] for r in refits)
    assert [r["rows"] for r in refits] == sorted(r["rows"] for r in refits)
    for n, record in enumerate(refits, start=1):
        manifest = whole.run_dir / record["path"]
        assert record["path"] == f"surrogates/refit_{n}/model/surrogate.json"
        assert json.loads(manifest.read_text())["provenance"]["plan"] == "refit"
        # A refit is a model of its own: loaded, and its snapshot set found, from its files.
        loaded = surrogates.load_surrogate(manifest, identity=record["identity"])
        snapshots = surrogates._model_snapshots(manifest, loaded.manifest)
        assert snapshots.n_runs == record["runs"]
    rows = layout.read_evaluations(whole.run_dir)
    assert {r["source"] for r in rows} == {"surrogate", "simulator"}
    result = layout.read_result(whole.run_dir)
    assert result["surrogate"]["refits"] == len(refits)
    assert result["surrogate"]["active_identity"] == refits[-1]["identity"]
    checks = [r["surrogate_check"] for r in history if "surrogate_check" in r]
    assert checks
    assert all(c["passed"] for c in checks)

    # Killed after the second refit, before its step's checkpoint.
    saved = layout.save_checkpoint
    calls = {"n": 0}

    def ends_at_the_third_step(run_dir: Path, state: Mapping[str, object]) -> None:
        calls["n"] += 1
        if calls["n"] == 4:  # the start, steps 1 and 2, then step 3 after its refit
            raise RuntimeError("the process ended here")
        saved(run_dir, state)

    monkeypatch.setattr(layout, "save_checkpoint", ends_at_the_third_step)
    with pytest.raises(RuntimeError, match="ended here"):
        optimization.optimize(_case(tmp_path, "cut", extra=extra))
    monkeypatch.undo()
    cut = tmp_path / "runs" / "cut"
    assert (cut / "surrogates" / "refit_2").is_dir()
    resumed = optimization.resume(cut)
    assert layout.read_history(cut) == history
    np.testing.assert_array_equal(resumed.result.x, whole.result.x)
    assert layout.read_result(cut)["objective"] == result["objective"]
    # The same evaluations, from the same sources, with the same ids.
    assert [(r["key"], r["member_id"], r["source"]) for r in layout.read_evaluations(cut)] == [
        (r["key"], r["member_id"], r["source"]) for r in rows
    ]

    # Stopped at a step boundary and resumed with the models loaded afresh: the same run.
    part = optimization.optimize(_case(tmp_path, "part", extra=extra), max_iterations=2)
    surrogates.fitted_model.cache_clear()
    optimization.resume(part.run_dir)
    assert layout.read_history(part.run_dir) == history


def test_an_optimizations_refit_records_the_commit_of_the_code_that_fitted_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A refit's manifest names the commit of the code running the optimization."""
    _case(tmp_path, "case")
    model = _build(tmp_path)
    original = surrogates.load_surrogate(model).manifest.apex_commit
    monkeypatch.setattr(
        surrogates, "code_version",
        lambda: {"apex": "0", "commit": "the refit's commit", "uncommitted": None},
    )  # fmt: skip
    extra = _with_surrogate(model, check_every=1, simulate_every=2, refit=True, outside="simulator")
    run = optimization.optimize(_case(tmp_path, "run", extra=extra))
    refits = [
        r["surrogate_refit"] for r in layout.read_history(run.run_dir) if "surrogate_refit" in r
    ]
    assert refits
    for record in refits:
        manifest = surrogates.load_surrogate(run.run_dir / record["path"]).manifest
        assert manifest.apex_commit == "the refit's commit"
    assert surrogates.load_surrogate(model).manifest.apex_commit == original != "the refit's commit"


def test_latest_refits_on_the_rows_since_the_last(tmp_path: Path) -> None:
    _case(tmp_path, "case")
    model = _build(tmp_path)
    extra = _with_surrogate(
        model, check_every=1, simulate_every=2, refit=True, refit_rows="latest",
        outside="simulator",
    )  # fmt: skip
    run = optimization.optimize(_case(tmp_path, "latest", extra=extra))
    history = layout.read_history(run.run_dir)
    refits = [r["surrogate_refit"] for r in history if "surrogate_refit" in r]
    assert refits
    assert all(r["runs"] == r["rows"] for r in refits)


def test_a_refit_refuses_rows_without_controls(tmp_path: Path) -> None:
    _case(tmp_path, "case")
    model = _build(tmp_path)
    extra = _with_surrogate(model, check_every=1, simulate_every=2, refit=True, outside="simulator")
    part = optimization.optimize(_case(tmp_path, "old", extra=extra), max_iterations=1)
    _strip_controls(part.run_dir)
    with pytest.raises(WorkflowError, match="record no controls"):
        optimization.resume(part.run_dir)


def test_what_a_schedule_refuses(tmp_path: Path) -> None:
    _case(tmp_path, "case")
    model = _build(tmp_path)
    with pytest.raises(ConfigError, match="simulate_every >= 1"):
        optimization.load_optimization_config(
            _case(tmp_path, "a", extra=_with_surrogate(model, refit=True))
        )
    with pytest.raises(ConfigError, match="1 <= check_every"):
        optimization.load_optimization_config(
            _case(
                tmp_path,
                "b",
                extra=_with_surrogate(model, refit=True, simulate_every=2, check_every=0),
            )
        )
    path = _case(tmp_path, "c", extra=_with_surrogate(model, simulate_every=2, outside="simulator"))
    text = path.read_text()
    enopt = 'name = "enopt"\noptions = { ne = 6, maxiter = 6, alpha = 0.1, resample = 1 }'
    assert enopt in text
    path.write_text(text.replace(enopt, 'name = "smcopt"\noptions = { ne = 6, maxiter = 6 }'))
    with pytest.raises(ConfigError, match="carries objective values"):
        optimization.build(optimization.load_optimization_config(path))
    # A refit must be checked on a step it took: a check among iterations s + 1 ... s + j - 1.
    for every, check in ((2, 2), (1, 1), (3, 3)):
        with pytest.raises(ConfigError, match="1 <= check_every"):
            optimization.load_optimization_config(
                _case(tmp_path, f"d{every}{check}", extra=_with_surrogate(
                    model, refit=True, simulate_every=every, check_every=check,
                    outside="simulator",
                ))
            )  # fmt: skip
    # A simulated step may leave the domain: "stop" would stop there on every resume.
    with pytest.raises(ConfigError, match='outside = "simulator"'):
        optimization.load_optimization_config(
            _case(tmp_path, "e", extra=_with_surrogate(model, simulate_every=2))
        )


def test_a_failed_check_of_a_refit_restarts_with_the_configured_models_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A refit that fails its check switches to the simulator; the restart is the plain run."""
    _case(tmp_path, "case")
    model = _build(tmp_path)
    run_dir = tmp_path / "runs" / "switch"
    original = _Features.predict

    def wrong_after_two_refits(
        self: _Features, inputs: SurrogateInputs, keys: Sequence[DataKey]
    ) -> np.ndarray:
        # A stand-in for a refit that is wrong where the optimizer goes (in memory only).
        self.bias = 0.2 if (run_dir / "surrogates" / "refit_2").exists() else 0.0
        return original(self, inputs, keys)

    monkeypatch.setattr(_Features, "predict", wrong_after_two_refits)
    surrogates.fitted_model.cache_clear()
    extra = _with_surrogate(
        model, check_every=1, simulate_every=2, refit=True, outside="simulator",
        on_check_failure="simulator",
    )  # fmt: skip
    run = optimization.optimize(_case(tmp_path, "switch", extra=extra))
    state = json.loads((run_dir / STATE_FILE).read_text())
    assert state["switched"]
    assert [c["passed"] for c in state["checks"]][-1] is False
    plain = optimization.optimize(_case(tmp_path, "plain"))
    np.testing.assert_array_equal(run.result.x, plain.result.x)
    history = layout.read_history(run_dir)
    assert not any("surrogate_refit" in r for r in history)  # the restarted run's rows
    assert optimization.resume(run_dir).finished


# ------------------------------------------- fit-only vectors in the journal (revision 9)


class _FitOnlySeen(_Features):
    """``_Features`` that records the fit-only values each fit is given (test only)."""

    seen: ClassVar[list[NDArray[np.float64] | None]] = []

    def fit(self, snapshots: SnapshotSet, rng: np.random.Generator) -> None:
        type(self).seen.append(
            None if snapshots.fit_only_outputs is None else snapshots.fit_only_outputs.copy()
        )
        super().fit(snapshots, rng)


FIT_ONLY_BUILD = """
[surrogate]
name = "toy_fit_only"
model = "test_toy_fit_only"
options = {{ bias = 0.0 }}
seed = 3

[case]
config_file = "case.toml"
outputs = "responses"
fit_only = {{ vectors = ["FPR"], times = {times} }}

[design]
plan = "lhs"
training = 10
held_out = 5
"""


@pytest.fixture
def fit_only_model(tmp_path: Path) -> Iterator[Path]:
    """Build the toy case's surrogate with ``FPR`` for the fit only; return its manifest."""
    surrogate_models.register("test_toy_fit_only")(_FitOnlySeen)
    _FitOnlySeen.seen = []
    try:
        _case(tmp_path, "case")
        path = tmp_path / "build_fit_only.toml"
        path.write_text(FIT_ONLY_BUILD.format(times=json.dumps(TIMES)), encoding="utf-8")
        result = surrogates.build(path)
        assert result.summary.status == "complete"
        yield result.path / "model" / "surrogate.json"
    finally:
        surrogate_models.remove("test_toy_fit_only")


def _fpr(row: Mapping[str, Any]) -> list[float]:
    """The toy reservoir's FPR at the four times for a journal row's controls (times k)."""
    value = 200.0 - 0.1 * float(np.sum(row["controls"]))
    return [value * (k + 1) for k in range(len(TIMES))]


def test_simulator_rows_carry_the_builds_fit_only_vectors_into_every_refit(
    tmp_path: Path, fit_only_model: Path
) -> None:
    extra = _with_surrogate(
        fit_only_model, check_every=1, simulate_every=2, refit=True, outside="simulator"
    )
    _FitOnlySeen.seen = []
    whole = optimization.optimize(_case(tmp_path, "whole", extra=extra))
    rows = layout.read_evaluations(whole.run_dir)
    simulator = [r for r in rows if r["source"] == "simulator" and r.get("value") is not None]
    assert simulator
    surrogate_rows = [r for r in rows if r["source"] == "surrogate"]
    assert surrogate_rows
    for row in simulator:
        # Journaled apart from the responses, which stay the objective's (as the surrogate's).
        assert row["fit_only"]["values"] == pytest.approx(_fpr(row), rel=1e-12)
        assert len(row["responses"]) == len(surrogate_rows[0]["responses"])
    for row in surrogate_rows:
        assert "fit_only" not in row
    history = layout.read_history(whole.run_dir)
    refits = [r["surrogate_refit"] for r in history if "surrogate_refit" in r]
    assert len(refits) >= 2
    # Every refit's fit had fit-only values for every run: the build's, then the journal's.
    assert len(_FitOnlySeen.seen) == len(refits)
    for seen, record in zip(_FitOnlySeen.seen, refits, strict=True):
        assert seen is not None
        assert seen.shape == (len(TIMES), record["runs"])
        loaded = surrogates.load_surrogate(whole.run_dir / record["path"])
        snapshots = surrogates._model_snapshots(whole.run_dir / record["path"], loaded.manifest)
        assert snapshots.fit_only_keys == tuple(DataKey(t, "FPR") for t in TIMES)
        np.testing.assert_array_equal(snapshots.fit_only_outputs, seen)
    # Resumed at a step boundary: the same run, rows and fit-only values included.
    part = optimization.optimize(_case(tmp_path, "part", extra=extra), max_iterations=2)
    surrogates.fitted_model.cache_clear()
    optimization.resume(part.run_dir)
    assert layout.read_history(part.run_dir) == history
    assert [(r["key"], r.get("fit_only")) for r in layout.read_evaluations(part.run_dir)] == [
        (r["key"], r.get("fit_only")) for r in rows
    ]


@pytest.mark.parametrize("damage", ["absent", "other_keys", "other_count"])
def test_journal_rows_without_fit_only_values_leave_them_out_of_the_refit(
    tmp_path: Path, fit_only_model: Path, damage: str
) -> None:
    """Rows journaled before revision 9 (``absent``), under other fit-only keys (another
    digest) or with another number of values: the refit fits without them, recorded."""
    extra = _with_surrogate(
        fit_only_model, check_every=1, simulate_every=2, refit=True, outside="simulator"
    )
    part = optimization.optimize(_case(tmp_path, "old", extra=extra), max_iterations=2)
    path = part.run_dir / "evaluations.jsonl"
    lines = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    for row in lines:
        if "fit_only" not in row:
            continue
        if damage == "absent":
            row.pop("fit_only")
        elif damage == "other_keys":
            row["fit_only"]["keys"] = "0" * 16
        else:
            row["fit_only"]["values"] = row["fit_only"]["values"][:-1]
    path.write_text("".join(json.dumps(r) + "\n" for r in lines), encoding="utf-8")
    _FitOnlySeen.seen = []
    surrogates.fitted_model.cache_clear()
    optimization.resume(part.run_dir)
    history = layout.read_history(part.run_dir)
    later = [r["surrogate_refit"] for r in history if "surrogate_refit" in r][1:]
    assert later
    # The resumed run's refits include old rows: all or none, so none, and recorded.
    assert _FitOnlySeen.seen
    assert all(seen is None for seen in _FitOnlySeen.seen)
    assert all(not r["fit_only"] and r["lacking"] > 0 for r in later)


def test_a_standalone_check_floors_a_zero_vector_by_the_models_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``apex surrogate check`` passes the model's own runs' scales to the gate (rev. 9)."""
    _case(tmp_path, "case")
    model = _build(tmp_path, box="[design.box]\ninj = [295.0, 305.0]")
    given: list[Mapping[str, float] | None] = []
    from apex.algorithms.surrogates.gate import gate as real

    def spy(*args: object, **kwargs: object) -> GateResult:
        scales = kwargs.get("reference_scales")
        given.append(cast("Mapping[str, float] | None", scales))
        return real(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(surrogates, "gate", spy)
    checked = surrogates.check_surrogate(model, tmp_path / "case.toml", runs=4, seed=3)
    assert checked.summary.passed
    [scales] = given
    assert scales is not None
    trained = surrogates._model_snapshots(model, surrogates.load_surrogate(model).manifest)
    fwit = [r for r, k in enumerate(trained.keys) if k.datatype == "FWIT"]
    assert scales["FWIT"] == float(np.max(np.abs(trained.outputs[fwit])))


# No step checks by default with a surrogate;
# the run is validated at its end, on the optimum and on the ensemble around it.


def _with_final_ensemble(path: Path) -> Path:
    """Return ``path`` with ``[optimization] final_ensemble = true`` (off by default)."""
    text = path.read_text(encoding="utf-8")
    assert text.count("seed = 5\n") == 1
    path.write_text(text.replace("seed = 5\n", "seed = 5\nfinal_ensemble = true\n"), "utf-8")
    return path


def _steps(run_dir: Path) -> list[Mapping[str, Any]]:
    return [r for r in layout.read_history(run_dir) if r["kind"] == "step"]


def _biased(monkeypatch: pytest.MonkeyPatch, bias: float) -> None:
    original = _Features.predict

    def biased(self: _Features, inputs: SurrogateInputs, keys: Sequence[DataKey]) -> np.ndarray:
        self.bias = bias
        return original(self, inputs, keys)

    monkeypatch.setattr(_Features, "predict", biased)
    surrogates.fitted_model.cache_clear()


def test_a_surrogate_run_checks_no_steps_by_default_and_records_it(tmp_path: Path) -> None:
    """The default checks no accepted step; config.json records the resolved values, so a
    run started under the old default (3) resumes with its own 3."""
    _case(tmp_path, "case")
    model = _build(tmp_path)
    run = optimization.optimize(_case(tmp_path, "fast", extra=_with_surrogate(model)))
    assert not [r for r in layout.read_history(run.run_dir) if "surrogate_check" in r]
    saved = layout.read_config(run.run_dir)
    assert saved["surrogate"]["check_every"] == 0
    assert saved["surrogate"]["final_ensemble_check"] is True
    old = layout.read_config(run.run_dir)
    old["surrogate"]["check_every"] = 3
    config = OptimizationConfig.model_validate(old)
    assert config.surrogate is not None
    assert config.surrogate.check_every == 3
    with pytest.raises(ConfigError, match="defaults to 0"):
        optimization.load_optimization_config(
            _case(tmp_path, "refit", extra=_with_surrogate(
                model, refit=True, simulate_every=2, outside="simulator"))
        )  # fmt: skip


def test_the_final_check_compares_the_optimum_and_the_final_ensemble(tmp_path: Path) -> None:
    """An exact surrogate on an analytic simulator (the check runs on whatever the
    configuration names): the optimum's and every member's values agree; the ensemble is
    drawn around the final optimum (ne = 6), its runs counted; values are reported in the
    objective's own units (objective * obj_scaling) and as minimised."""
    _case(tmp_path, "case")
    model = _build(tmp_path)
    run = optimization.optimize(_case(tmp_path, "fast", extra=_with_surrogate(model)))
    result = layout.read_result(run.run_dir)
    check = result["surrogate"]["optimum_check"]
    assert check["simulator_name"] == "test_toy_surrogate_reservoir"
    (optimum,) = check["objectives"]
    assert optimum["simulator"] == result["objective"]
    assert optimum["surrogate"] == result["surrogate_objective"]
    assert optimum["relative"] == pytest.approx(0.0, abs=1e-10)
    assert optimum["value"]["simulator"] == -result["objective"]  # obj_scaling = -1
    ensemble = check["ensemble"]
    assert ensemble["members"] == ensemble["members_compared"] == 6
    assert ensemble["member_realizations"] == [0] * 6
    assert ensemble["new_simulator_runs"] == 6  # drawn around the final optimum
    sur, sim = ensemble["surrogate"], ensemble["simulator_compared"]
    assert sur["value"]["mean"] == pytest.approx(sim["value"]["mean"], rel=1e-10)
    assert sim["value"]["mean"] == pytest.approx(-sim["minimised"]["mean"], rel=1e-12)
    assert sim["value"]["std"] > 0
    assert abs(ensemble["difference"]["worst"]) < 1e-8
    assert result["final_ensemble"]["source"] == "simulator"
    assert result["final_ensemble"]["value"] == ensemble["simulator"]["value"]
    assert result["final_ensemble"]["penalty"] == "excluded"
    assert "passed" not in check  # no tolerance: reported, not judged
    # The final check's runs count as the run's simulator evaluations.
    rows = layout.read_evaluations(run.run_dir)
    assert result["surrogate"]["simulator_evaluations"] == sum(
        1 for r in rows if r.get("source") == "simulator"
    )


def test_a_biased_surrogates_final_check_fails_its_tolerance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A biased surrogate: the paired differences show the bias, and optimum_tolerance
    judges the optimum and the ensemble mean (passed false), the reported optimum staying
    the simulator's; a loose tolerance passes."""
    _case(tmp_path, "case")
    model = _build(tmp_path)
    _biased(monkeypatch, 0.05)
    tight = optimization.optimize(_case(tmp_path, "tight", extra=_with_surrogate(
        model, optimum_tolerance=1e-6)))  # fmt: skip
    result = layout.read_result(tight.run_dir)
    check = result["surrogate"]["optimum_check"]
    assert check["passed"] is False
    assert check["tolerance"] == 1e-6
    assert abs(check["ensemble"]["difference"]["mean"]) > 0
    assert result["objective"] == check["objectives"][0]["simulator"]
    loose = optimization.optimize(_case(tmp_path, "loose", extra=_with_surrogate(
        model, optimum_tolerance=10.0)))  # fmt: skip
    assert layout.read_result(loose.run_dir)["surrogate"]["optimum_check"]["passed"] is True


def test_the_final_ensemble_pairs_members_with_models_in_blocks(tmp_path: Path) -> None:
    """Three models, ne = 6 = 2 x 3: member i on model i // 2, as EnOpt pairs them."""
    np.savez(tmp_path / "perm.npz", perm=np.array([[1.0, 0.5, 1.5]]))
    extra = '[model]\nrealizations_file = "perm.npz"'
    _case(tmp_path, "case", extra=extra)
    model = _build(tmp_path)
    run = optimization.optimize(_case(tmp_path, "robust", extra=extra + "\n" + _with_surrogate(
        model)))  # fmt: skip
    ensemble = layout.read_result(run.run_dir)["surrogate"]["optimum_check"]["ensemble"]
    assert ensemble["members"] == 6
    assert ensemble["member_realizations"] == [0, 0, 1, 1, 2, 2]
    assert ensemble["realizations"] == [0, 1, 2]


def test_a_scheduled_last_iteration_still_compares_the_surrogate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """simulate_every = 5: iterations 1 and 6 are the simulator's, the last one included.
    The final check evaluates the surrogate's side with the active model itself, so a
    biased model shows non-zero differences (not the simulator against itself)."""
    _case(tmp_path, "case")
    model = _build(tmp_path)
    _biased(monkeypatch, 0.05)
    run = optimization.optimize(_case(tmp_path, "sched", extra=_with_surrogate(
        model, simulate_every=5, outside="simulator")))  # fmt: skip
    history = layout.read_history(run.run_dir)
    assert [r.get("iteration_source") for r in history if r["kind"] == "step"][-1] == "simulator"
    check = layout.read_result(run.run_dir)["surrogate"]["optimum_check"]
    assert abs(check["objectives"][0]["difference"]) > 0
    assert abs(check["ensemble"]["difference"]["mean"]) > 0


@pytest.mark.parametrize("surrogate", [False, True])
def test_a_resume_at_the_last_step_gives_the_same_final_ensemble(
    tmp_path: Path, surrogate: bool
) -> None:
    """Stopped after its last accepted step and resumed: the final ensemble (drawn around
    the final optimum from its own stream) and the final check are bit-identical to an
    uninterrupted run's (the reviewer's probe)."""
    _case(tmp_path, "case")
    extra = _with_surrogate(_build(tmp_path)) if surrogate else ""

    def config(name: str) -> Path:
        path = _case(tmp_path, name, extra=extra)
        return path if surrogate else _with_final_ensemble(path)

    full = optimization.optimize(config("full"))
    k = len(_steps(full.run_dir))
    part = optimization.optimize(config("part"), max_iterations=k)
    assert not (part.run_dir / "result.json").exists()
    optimization.resume(part.run_dir)
    whole, resumed = layout.read_result(full.run_dir), layout.read_result(part.run_dir)
    assert "final_ensemble" in whole
    assert whole["final_ensemble"] == resumed["final_ensemble"]
    if surrogate:
        assert whole["surrogate"]["optimum_check"] == resumed["surrogate"]["optimum_check"]


def test_a_failed_last_iteration_reuses_its_ensemble(tmp_path: Path) -> None:
    """A run that ends because its last iteration found no improving step (a tolerance no
    step meets): that ensemble was drawn around the final optimum and is reused, so the
    final ensemble adds no journal row; one that ends on an accepted step draws one around
    its optimum (ne new rows)."""
    _case(tmp_path, "case")
    enopt = "options = { ne = 6, maxiter = 2, alpha = 0.1, resample = 1 }"

    def extra_rows(run_dir: Path) -> int:
        result = layout.read_result(run_dir)
        evaluated = int(result["member_evaluations"]) + int(result["nfev"])
        return len(layout.read_evaluations(run_dir)) - evaluated

    path = _with_final_ensemble(_case(tmp_path, "stuck", maxiter=2))
    path.write_text(
        path.read_text().replace(enopt, enopt.replace("resample = 1", "resample = 0, tol = 1e12")),
        encoding="utf-8",
    )
    failed = optimization.optimize(path)
    result = layout.read_result(failed.run_dir)
    assert "failed" in str(result.get("message", "")).lower()
    assert result["final_ensemble"]["members"] == 6
    accepted = optimization.optimize(_with_final_ensemble(_case(tmp_path, "short", maxiter=2)))
    assert "failed" not in str(layout.read_result(accepted.run_dir).get("message", "")).lower()
    assert layout.read_result(accepted.run_dir)["final_ensemble"]["members"] == 6
    assert extra_rows(failed.run_dir) == 0
    assert extra_rows(accepted.run_dir) == 6


def test_smcopts_final_ensemble_is_its_particles(tmp_path: Path) -> None:
    """SmcOpt: its particles (checkpointed, one model), for a plain and a surrogate run."""
    smc = 'name = "smcopt"\noptions = { ne = 6, maxiter = 4 }'
    enopt = 'name = "enopt"\noptions = { ne = 6, maxiter = 4, alpha = 0.1, resample = 1 }'

    def smc_case(name: str, extra: str = "") -> Path:
        path = _case(tmp_path, name, maxiter=4, extra=extra)
        path.write_text(path.read_text().replace(enopt, smc), encoding="utf-8")
        return path

    _case(tmp_path, "case")
    model = _build(tmp_path)
    plain = optimization.optimize(_with_final_ensemble(smc_case("plain")))
    assert layout.read_result(plain.run_dir)["final_ensemble"]["members"] == 6
    fast = optimization.optimize(smc_case("fast", _with_surrogate(model)))
    ensemble = layout.read_result(fast.run_dir)["surrogate"]["optimum_check"]["ensemble"]
    assert ensemble["members"] == 6
    assert ensemble["new_simulator_runs"] <= 6


def test_old_runs_resume_without_the_final_ensemble(tmp_path: Path) -> None:
    """A run whose config.json predates the final ensemble resumes without it: its
    simulator runs were never approved."""
    _case(tmp_path, "case")
    model = _build(tmp_path)
    for name, extra in (("plain", ""), ("fast", _with_surrogate(model))):
        run = optimization.optimize(_case(tmp_path, name, extra=extra), max_iterations=2)
        config = layout.read_config(run.run_dir)
        config["optimization"].pop("final_ensemble", None)
        if "surrogate" in config:
            config["surrogate"].pop("final_ensemble_check", None)
        layout.write_config(run.run_dir, config)
        optimization.resume(run.run_dir)
        result = layout.read_result(run.run_dir)
        assert "final_ensemble" not in result
        if name == "fast":
            assert result["surrogate"]["optimum_check"]["ensemble"] == {
                "skipped": "final_ensemble_check = false"
            }


def test_the_final_check_can_be_switched_off(tmp_path: Path) -> None:
    _case(tmp_path, "case")
    model = _build(tmp_path)
    run = optimization.optimize(_case(tmp_path, "off", extra=_with_surrogate(
        model, final_ensemble_check=False)))  # fmt: skip
    result = layout.read_result(run.run_dir)
    assert result["surrogate"]["optimum_check"]["ensemble"] == {
        "skipped": "final_ensemble_check = false"
    }
    assert "final_ensemble" not in result


def test_a_plain_run_and_its_summary_report_the_final_ensemble(tmp_path: Path) -> None:
    """A plain run records the objective over the ensemble around its optimum (value and
    minimised), and apex summary shows it, as it shows a surrogate run's final check."""
    from apex.services.summaries import OptimizationSummarizer

    _case(tmp_path, "case")
    model = _build(tmp_path)
    assert "final_ensemble" not in layout.read_result(
        optimization.optimize(_case(tmp_path, "default")).run_dir
    )  # off by default for a plain run
    plain = optimization.optimize(_with_final_ensemble(_case(tmp_path, "plain")))
    result = layout.read_result(plain.run_dir)
    assert result["final_ensemble"]["members"] == 6
    assert result["final_ensemble"]["source"] == "objective"
    assert result["final_ensemble"]["value"]["n"] == 6
    summary = OptimizationSummarizer().summarize(plain.run_dir)
    assert any(m.metric == "final_ensemble" and m.label == "value" for m in summary.metrics)
    assert any("the final ensemble (6 members" in n for n in summary.notes)
    fast = optimization.optimize(_case(tmp_path, "fast", extra=_with_surrogate(model)))
    notes = OptimizationSummarizer().summarize(fast.run_dir).notes
    assert any("the optimum's objective value" in n for n in notes)
    assert any("paired difference" in n for n in notes)


def test_a_failed_final_ensemble_never_loses_the_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failure while evaluating the final ensemble (a plain run's member, the surrogate's
    side of the final check) is recorded and the result written (the reviewer's probe)."""
    from apex.services.summaries import OptimizationSummarizer
    from apex.workflows import optimization as workflow
    from apex.workflows import surrogate_optimization

    _case(tmp_path, "case")
    model = _build(tmp_path)

    def member_failed(*args: object, **kwargs: object) -> None:
        raise WorkflowError("member failed")

    monkeypatch.setattr(workflow, "final_ensemble", member_failed)
    plain = optimization.optimize(_with_final_ensemble(_case(tmp_path, "plain")))
    result = layout.read_result(plain.run_dir)
    assert result["final_ensemble"] == {"error": "member failed"}
    notes = OptimizationSummarizer().summarize(plain.run_dir).notes
    assert any("could not be evaluated: member failed" in n for n in notes)

    def surrogate_failed(*args: object, **kwargs: object) -> None:
        raise WorkflowError("boom")

    monkeypatch.setattr(
        surrogate_optimization.SurrogateObjective, "_surrogate_only", surrogate_failed
    )
    fast = optimization.optimize(_case(tmp_path, "fast", extra=_with_surrogate(model)))
    check = layout.read_result(fast.run_dir)["surrogate"]["optimum_check"]
    assert check["error"] == "boom"
    notes = OptimizationSummarizer().summarize(fast.run_dir).notes
    assert any("the final check could not be made: boom" in n for n in notes)
