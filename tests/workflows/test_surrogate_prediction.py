"""Predictions with a surrogate.

The case is linear (``y = G x``) with two report times beyond its four observed ones, and
the surrogates are test-only exact maps (``surrogate_cases.Affine`` from the inputs, and
``EarlyLinear`` from each member's own run up to time "2"), built on series that reach the
prediction's horizon. That is the independent reference: a prediction with them gives the
plain prediction's forecasts to round-off, its history check passes within the gate, the
true model is the simulator's, and each member's source is recorded. Refused: times beyond
the model's keys (its horizon), vectors it does not answer, another deck than the build's.
"""

import dataclasses
import importlib.util
import json
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest

from apex.core.errors import ConfigError, SurrogateDomainError, WorkflowError
from apex.core.plugins import simulators, surrogate_models
from apex.services import composition, surrogates
from apex.services.prediction import predict
from apex.storage.surrogate_files import read_surrogate, write_surrogate


def _load_cases() -> ModuleType:
    path = Path(__file__).with_name("surrogate_cases.py")
    spec = importlib.util.spec_from_file_location("_surrogate_cases_prediction", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cases = _load_cases()
AFFINE, EARLY, STOPPING = "test_affine_pred", "test_early_pred", "test_linear_stops_pred"
#: The history's report times and two beyond it.
TIMES = (*cases.TIMES, "5", "6")
ROUND_OFF = 1e-9
LHS = 'plan = "lhs"\nbox = { x = [-6.0, 6.0] }'


@pytest.fixture(autouse=True)
def _registered() -> Iterator[None]:
    surrogate_models.register(AFFINE)(cases.Affine)
    surrogate_models.register(EARLY)(cases.EarlyLinear)
    simulators.register(STOPPING)(cases.StoppingLinear)
    surrogates.fitted_model.cache_clear()
    try:
        yield
    finally:
        surrogate_models.remove(AFFINE)
        surrogate_models.remove(EARLY)
        simulators.remove(STOPPING)


def _case(folder: Path, simulator: str = STOPPING) -> Path:
    """The linear case whose simulator answers two report times beyond its observations."""
    config: Path = cases.write_case(folder, name="hm", simulator=simulator, members=40)
    forward = cases.forward_matrix()
    observed = cases.keys_in_order()
    rng = np.random.default_rng(5)
    rows, outputs = [], []
    for datatype in cases.DATATYPES:
        for time in TIMES:
            key = (time, datatype)
            rows.append(forward[observed.index(key)] if key in observed else rng.normal(size=3))
            outputs.append(f'["{time}", "{datatype}"]')
    np.savez(folder / "forward.npz", matrix=np.array(rows))
    text = config.read_text()
    start = text.index("outputs = [")
    end = text.index("]\n", text.index("]]", start)) + 1
    config.write_text(text[:start] + f"outputs = [{', '.join(outputs)}]" + text[end:])
    return config


def _build(folder: Path, plugin: str, name: str, design: str = "") -> Path:
    vectors = ", ".join(f'"{d}"' for d in cases.DATATYPES)
    times = ", ".join(f'"{t}"' for t in TIMES)
    path = folder / f"build_{name}.toml"
    path.write_text(f"""
[surrogate]
name = "{name}"
model = "{plugin}"
seed = 7

[case]
config_file = "hm.toml"
outputs = {{ vectors = [{vectors}], times = [{times}] }}

[design]
training = 30
held_out = 10
{design or LHS}
""")
    result = surrogates.build(path)
    assert result.summary.gate is not None
    assert result.summary.gate.passed, result.summary.gate.failures()
    return result.path / "model" / "surrogate.json"


def _prediction(folder: Path, name: str, surrogate: str = "", times: str = '"report"') -> Path:
    path = folder / f"{name}.toml"
    path.write_text(f"""
[prediction]
name = "{name}"
run_dir = "runs/hm"
ensembles = ["posterior", "prior", "truth"]

[prediction.outputs]
vectors = ["WOPR:*", "WBHP:*"]
times = {times}

{surrogate}
""")
    return path


@pytest.fixture
def run(tmp_path: Path) -> Path:
    """A finished ES-MDA run of the case."""
    composition.start(_case(tmp_path))
    return tmp_path


@pytest.mark.parametrize("plugin", [AFFINE, EARLY])
def test_a_prediction_with_an_exact_surrogate_is_the_simulators(run: Path, plugin: str) -> None:
    """Members by the model (an early-start one after each member's own early run), the
    truth by the simulator; the forecasts are the plain prediction's to round-off, and the
    history check passes within the gate."""
    model = _build(run, plugin, f"m_{plugin}")
    times = ", ".join(f'"{t}"' for t in TIMES)
    plain = predict(_prediction(run, "plain", times=f"[{times}]"))
    cases.StoppingLinear.stopped.clear()
    section = f'[surrogate]\nmodel_file = "{model}"'
    result = predict(_prediction(run, "fast", section))
    for name, forecast in result.forecasts.items():
        assert forecast.times == TIMES
        np.testing.assert_allclose(
            forecast.values, plain.forecasts[name].values, rtol=0, atol=ROUND_OFF
        )
    assert result.truth is not None
    assert plain.truth is not None
    np.testing.assert_array_equal(result.truth, plain.truth)
    folder = run / "runs" / "hm" / "predictions" / "fast"
    state = json.loads((folder / "state.json").read_text())
    sources = state["member_sources"]
    assert set(sources) == {"posterior", "prior"}
    assert all(s == "surrogate" for by in sources.values() for s in by.values())
    from apex.services.summaries import summarize

    [summary] = summarize([folder])
    assert any("40 member(s) by the surrogate" in note for note in summary.notes)
    provenance = json.loads((folder / "provenance.json").read_text())
    assert provenance["surrogate"]["identity"] == read_surrogate(model).identity
    stopped = cases.StoppingLinear.stopped
    if plugin == EARLY:
        assert len(stopped) == 2 * 40  # each member of both ensembles, once
        assert {date for _, date, _ in stopped} == {cases.EARLY_UNTIL}
    else:
        assert not stopped


def test_what_a_surrogate_prediction_refuses(run: Path) -> None:
    model = _build(run, AFFINE, "m")
    section = f'[surrogate]\nmodel_file = "{model}"'
    with pytest.raises(ConfigError, match=r"7 is not a report time of the surrogate"):
        predict(_prediction(run, "far", section, times='["5", "7"]'))
    path = _prediction(run, "gas", section)
    path.write_text(path.read_text().replace('"WBHP:*"', '"WGPR:*"'))
    with pytest.raises(ConfigError, match="no vector matches 'WGPR:\\*'"):
        predict(path)
    # Another deck than the build's: a changed forward model.
    np.savez(run / "forward_other.npz", matrix=2.0 * np.load(run / "forward.npz")["matrix"])
    other = _prediction(run, "other", section)
    other.write_text(
        other.read_text() + '\n[simulator.options]\nforward_file = "forward_other.npz"\n'
    )
    with pytest.raises(ConfigError, match="built for another simulator stack"):
        predict(other)


def test_members_outside_the_domain_stop_or_run_by_the_simulator(run: Path) -> None:
    """A model built on a narrow box: the prior's members lie outside it."""
    path = _build_narrow(run)
    with pytest.raises(SurrogateDomainError):
        predict(_prediction(run, "stop", f'[surrogate]\nmodel_file = "{path}"'))
    section = f'[surrogate]\nmodel_file = "{path}"\noutside = "simulator"'
    result = predict(_prediction(run, "mixed", section))
    folder = run / "runs" / "hm" / "predictions" / "mixed"
    sources = json.loads((folder / "state.json").read_text())["member_sources"]["prior"]
    assert "simulator" in sources.values()
    assert len(result.forecasts["prior"].member_ids) == 40


def _build_narrow(folder: Path, half_width: float = 0.3) -> Path:
    path = folder / "build_narrow.toml"
    _build(folder, AFFINE, "wide")  # writes build_wide.toml, the template
    path.write_text(
        (folder / "build_wide.toml").read_text()
        .replace('name = "wide"', 'name = "narrow"')
        .replace("box = { x = [-6.0, 6.0] }", f"box = {{ x = [{-half_width}, {half_width}] }}")
    )  # fmt: skip
    result = surrogates.build(path)
    return result.path / "model" / "surrogate.json"


def test_the_history_check_fails_a_surrogate_that_does_not_hold(run: Path) -> None:
    """A model biased by 3 sigma, its gate recorded as passed: the history check within the
    gate fails the prediction."""
    model = _build(run, AFFINE, "m")
    stored = read_surrogate(model)
    fitted = cases.Affine.from_arrays(stored.manifest.model, stored.arrays)
    fitted.weights = fitted.weights.copy()
    fitted.weights[:, -1] += 3.0 * np.sqrt(cases.VARIANCE)
    biased = model.parent.parent / "model_biased" / "surrogate.json"
    manifest = stored.manifest
    write_surrogate(
        biased, plugin=manifest.plugin, model=fitted, domain=manifest.training_domain(),
        provenance=manifest.provenance, options=manifest.options, gate=manifest.gate,
        snapshots=manifest.snapshots, fit=manifest.fit, apex_commit=manifest.apex_commit,
    )  # fmt: skip
    with pytest.raises(WorkflowError, match="within its gate"):
        predict(_prediction(run, "biased", f'[surrogate]\nmodel_file = "{biased}"'))


def test_a_resumed_prediction_knows_the_surrogates_members(
    run: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stopped while the simulator runs the members outside the domain: the surrogate's
    members, saved already, keep their source on resume (review), so the history check
    gates them instead of comparing them exactly."""
    from apex.workflows.prediction import PredictionWorkflow

    # A box the posterior lies in and the prior only partly: the prior is mixed.
    path = _build_narrow(run, half_width=1.5)
    section = f'[surrogate]\nmodel_file = "{path}"\noutside = "simulator"'
    config = _prediction(run, "resumed", section)
    original = PredictionWorkflow._forecast_columns

    def interrupted(*args: object, **kwargs: object) -> dict[int, str]:
        raise KeyboardInterrupt

    monkeypatch.setattr(PredictionWorkflow, "_forecast_columns", interrupted)
    with pytest.raises(KeyboardInterrupt):
        predict(config)
    folder = run / "runs" / "hm" / "predictions" / "resumed"
    saved = json.loads((folder / "state.json").read_text())["member_sources"]["prior"]
    assert saved
    assert set(saved.values()) == {"surrogate"}
    monkeypatch.setattr(PredictionWorkflow, "_forecast_columns", original)
    predict(config)
    final = json.loads((folder / "state.json").read_text())["member_sources"]["prior"]
    assert {k: v for k, v in final.items() if k in saved} == saved
    assert "simulator" in final.values()
    assert len(final) == 40


def test_non_finite_surrogate_values_stop_the_prediction(run: Path) -> None:
    model = _build(run, AFFINE, "m")
    stored = read_surrogate(model)
    fitted = cases.Affine.from_arrays(stored.manifest.model, stored.arrays)
    fitted.weights = fitted.weights.copy()
    fitted.weights[0, -1] = np.nan
    broken = model.parent.parent / "model_nan" / "surrogate.json"
    manifest = stored.manifest
    write_surrogate(
        broken, plugin=manifest.plugin, model=fitted, domain=manifest.training_domain(),
        provenance=manifest.provenance, options=manifest.options, gate=manifest.gate,
        snapshots=manifest.snapshots, fit=manifest.fit, apex_commit=manifest.apex_commit,
    )  # fmt: skip
    with pytest.raises(WorkflowError, match="non-finite"):
        predict(_prediction(run, "nan", f'[surrogate]\nmodel_file = "{broken}"'))


def test_the_mean_model_is_the_surrogates_too(run: Path) -> None:
    model = _build(run, AFFINE, "m")
    times = ", ".join(f'"{t}"' for t in TIMES)
    plain_path = _prediction(run, "plain_mean", times=f"[{times}]")
    plain_path.write_text(plain_path.read_text().replace(
        "[prediction.outputs]", "include_mean_model = true\n\n[prediction.outputs]"))  # fmt: skip
    path = _prediction(run, "fast_mean", f'[surrogate]\nmodel_file = "{model}"')
    path.write_text(path.read_text().replace(
        "[prediction.outputs]", "include_mean_model = true\n\n[prediction.outputs]"))  # fmt: skip
    plain, fast = predict(plain_path), predict(path)
    for name, forecast in fast.forecasts.items():
        mine, theirs = forecast.mean_model, plain.forecasts[name].mean_model
        assert mine is not None
        assert theirs is not None
        assert float(np.max(np.abs(mine - theirs))) <= ROUND_OFF
    state = json.loads(
        (run / "runs" / "hm" / "predictions" / "fast_mean" / "state.json").read_text()
    )
    assert set(state["member_sources"]["posterior:mean"].values()) == {"surrogate"}


def test_report_times_are_in_time_order(monkeypatch: pytest.MonkeyPatch) -> None:
    """Step labels "1".."12": "10" after "9", not after "1" (review)."""
    from types import SimpleNamespace
    from typing import Any, cast

    from apex.core.simulation import SeriesRequest
    from apex.domain.observations import DataKey
    from apex.domain.surrogate import GateTolerances

    labels = [str(i) for i in range(1, 13)]
    model = SimpleNamespace(keys=tuple(DataKey(t, "WOPR:P1") for t in sorted(labels)))
    manifest = SimpleNamespace(
        gate=SimpleNamespace(passed=True, tolerances=GateTolerances(), datatypes=[]),
        provenance=SimpleNamespace(stack_mismatches=lambda other: [], case_digest=None),
        control_box=None,
    )
    loaded = SimpleNamespace(manifest=manifest, model=model, identity="i", domain=None,
                             simulator=None)  # fmt: skip
    monkeypatch.setattr(surrogates, "active_model", lambda path: loaded)
    monkeypatch.setattr(surrogates, "last_check", lambda path, identity: None)
    monkeypatch.setattr(surrogates, "stack_provenance", lambda case, simulator: None)
    monkeypatch.setattr(
        surrogates, "check_request", lambda domain, keys: SimpleNamespace(inside=True)
    )
    section = SimpleNamespace(model_file=Path("m.json"), workers=None, outside="stop")
    _, request = surrogates.prediction_surrogate(
        cast(Any, section), cast(Any, None), cast(Any, None), None,
        cast(Any, SimpleNamespace(identity=True)), SeriesRequest(("WOPR:*",), None), "serial",
    )  # fmt: skip
    assert request.times == tuple(labels)


def test_a_prediction_killed_while_it_saves_knows_every_saved_members_source(
    run: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The surrogate's members' sources are recorded before any is saved (coder's review):
    killed after the first save, the resumed prediction gates them all within the gate."""
    from apex.storage.prediction_directory import PredictionDirectory

    model = _build(run, AFFINE, "m")
    config = _prediction(run, "killed", f'[surrogate]\nmodel_file = "{model}"')
    original = PredictionDirectory.save_member
    saved: list[int] = []

    def dies(self: PredictionDirectory, ensemble: str, member_id: int, values: object) -> None:
        if ensemble == "posterior" and len(saved) == 1:
            raise KeyboardInterrupt  # as a SIGKILL would, between two saves
        original(self, ensemble, member_id, values)  # type: ignore[arg-type]
        if ensemble == "posterior":
            saved.append(member_id)

    monkeypatch.setattr(PredictionDirectory, "save_member", dies)
    with pytest.raises(KeyboardInterrupt):
        predict(config)
    folder = run / "runs" / "hm" / "predictions" / "killed"
    sources = json.loads((folder / "state.json").read_text())["member_sources"]["posterior"]
    assert sources[str(saved[0])] == "surrogate"
    monkeypatch.setattr(PredictionDirectory, "save_member", original)
    result = predict(config)  # its history check gates the saved member, which passes
    assert len(result.forecasts["posterior"].member_ids) == 40


def _with_depth(config: Path, values: np.ndarray) -> None:
    """Add the state variable ``depth`` with these members to a case; nothing reads it."""
    text = config.read_text()
    file = config.with_name(f"{config.stem}_depth.npz")
    np.savez(file, depth=values[None, :])
    variable = '\n[[state.variables]]\nname = "depth"\nsize = 1\nlower = 0.0\nupper = 9.0\n'
    prior = (
        f'\n[prior.variables.depth]\nname = "file"\noptions = {{ ensemble_file = "{file.name}" }}\n'
    )
    text = text.replace("\n[prior]\n", f"{variable}\n[prior]\n")
    config.write_text(text.replace("\n[observations]\n", f"{prior}\n[observations]\n"))
    np.savez(config.parent / "truth.npz", x=cases.TRUTH, depth=np.array([5.0]))


def _depth_run(folder: Path, build: float | None, members: np.ndarray, plugin: str = AFFINE) -> str:
    """Build a surrogate with ``depth`` at one value (``None``: without it) and run a history
    match, by the simulator, whose members have ``members``; return its ``[surrogate]``.

    With ``outside = "simulator"``: this model's domain holds ``depth`` to the build's value,
    so that members with another one are the simulator's; "stop" would stop at the first."""
    config = _case(folder)
    plain, design = config.read_text(), ""
    if build is not None:
        _with_depth(config, np.full(40, build))
        rng = np.random.default_rng(3)
        x = rng.uniform(-6.0, 6.0, (cases.TRUTH.size, 40))
        np.savez(folder / "design.npz", x=x, depth=np.full((1, 40), build))
        design = 'plan = "file"\nensemble_file = "design.npz"'
    model = _build(folder, plugin, "deep", design)
    config.write_text(plain)
    _with_depth(config, members)
    composition.start(config)
    return f'[surrogate]\nmodel_file = "{model}"\noutside = "simulator"'


SPREAD = np.linspace(1.0, 8.0, 40)


def _said(path: Path) -> list[str]:
    from apex.services.prediction import check_prediction, load_prediction_config

    return check_prediction(load_prediction_config(path))


def _refused(folder: Path, path: Path, match: str) -> str:
    """Validation and the start refuse the prediction alike, before anything is written."""
    with pytest.raises(ConfigError, match=match) as validation:
        _said(path)
    with pytest.raises(ConfigError, match=match) as start:
        predict(path)
    assert str(start.value) == str(validation.value)
    assert not (folder / "runs" / "hm" / "predictions" / path.stem).exists()
    return str(start.value)


@pytest.mark.parametrize("outside", ["stop", "simulator"])
def test_a_variable_the_surrogate_never_saw_is_refused(tmp_path: Path, outside: str) -> None:
    section = _depth_run(tmp_path, None, SPREAD).replace('"simulator"', f'"{outside}"')
    said = _refused(tmp_path, _prediction(tmp_path, "p", section), "was not trained on depth")
    assert "predict without [surrogate]" in said
    assert "estimate" not in said
    plain = _prediction(tmp_path, "plain")
    assert _said(plain) == []
    times = ", ".join(f'"{t}"' for t in TIMES)
    predict(_prediction(tmp_path, "plain", times=f"[{times}]"))


def test_a_variable_the_build_held_constant_is_refused_when_an_ensemble_varies_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each ensemble is judged, on a fresh start and a resume; a model whose manifest does not
    record its inputs by its build's snapshots, without which it is only warned of."""
    section = _depth_run(tmp_path, 1.0, SPREAD)
    path = _prediction(tmp_path, "p", section)
    said = _refused(tmp_path, path, "had one value of depth")
    assert "(depth: 1.0), and the ensemble 'posterior' varies it" in said
    later = _prediction(tmp_path, "q", section)
    later.write_text(later.read_text().replace('"posterior", "prior", "truth"', '"prior"'))
    _refused(tmp_path, later, "the ensemble 'prior' varies it")
    # Large stored ensembles: left to the start.
    with monkeypatch.context() as patched:
        patched.setattr(surrogates, "VALIDATION_READ_BYTES", 0)
        notes = _said(path)
    assert len(notes) == 2
    assert all("too large" in n and "start will tell" in n for n in notes)
    # A prediction begun before this was checked is refused when it is resumed.
    folder = tmp_path / "runs" / "hm" / "predictions" / "p"
    from apex.services import prediction

    with monkeypatch.context() as patched:
        patched.setattr(prediction, "_judge_ensembles", lambda *args, **kwargs: [])
        predict(path)

    def written() -> dict[str, bytes]:  # the lock names each start
        return {p.name: p.read_bytes() for p in folder.iterdir()
                if p.is_file() and p.name != "run.lock"}  # fmt: skip

    # Finished, it forecasts nothing and stays usable.
    assert _said(path) == []
    predict(path)
    # But not with a model that is not there, or was built again.
    model = tmp_path / "runs" / "deep" / "model" / "surrogate.json"
    held = model.read_bytes()
    model.unlink()
    with pytest.raises(ConfigError, match="surrogate"):
        _said(path)
    model.write_bytes(held)
    record = folder / "provenance.json"
    made = record.read_text()
    other = json.loads(made)
    other["surrogate"]["identity"] = "0" * 64
    record.write_text(json.dumps(other))
    with pytest.raises(ConfigError, match="is finished, with another surrogate"):
        _said(path)
    record.write_text(made)
    # Another configuration, or a member to forecast again: judged, though it is complete.
    text = path.read_text()
    path.write_text(text.replace('"posterior", "prior"', '"prior"'))
    with pytest.raises(ConfigError, match="had one value of depth"):
        _said(path)
    path.write_text(text)
    next((folder / "members").glob("prior*.npz")).unlink()
    assert json.loads((folder / "state.json").read_text())["complete"] is True
    with pytest.raises(ConfigError, match="had one value of depth"):
        _said(path)
    kept = written()
    with pytest.raises(ConfigError, match="had one value of depth"):
        predict(path)
    assert written() == kept
    # An older manifest.
    document = json.loads(model.read_text())
    del document["input_sizes"], document["constant_inputs"]
    model.write_text(json.dumps(document))
    old = _prediction(tmp_path, "old", section)
    _refused(tmp_path, old, "had one value of depth")
    (model.parent.parent / "snapshots.npz").unlink()
    [note] = _said(old)
    assert "cannot be told" in note
    assert "this run estimates" not in note


@pytest.mark.parametrize("other", [False, True])
def test_a_variable_constant_in_the_ensembles_too_is_accepted(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, other: bool
) -> None:
    """With another value than the build's a warning names each ensemble. The varied truth is
    the simulator's, so it is not judged."""
    section = _depth_run(tmp_path, 1.0, np.full(40, 0.7 if other else 1.0))
    path = _prediction(tmp_path, "p", section)
    notes = _said(path)
    assert [("'posterior'" in n, "'prior'" in n) for n in notes] == (
        [(True, False), (False, True)] if other else []
    )
    assert all("has another one" in n for n in notes)
    caplog.clear()
    result = predict(path)
    assert result.truth is not None
    logged = [
        r.getMessage() for r in caplog.records if getattr(r, "event", "") == "surrogate_inputs"
    ]
    assert logged == notes


def test_round_off_is_no_spread(tmp_path: Path) -> None:
    """What an update leaves in a variable without spread does not count as varied."""
    noisy = np.full(40, 0.7)
    noisy[::3] = np.nextafter(0.7, 1.0)
    path = _prediction(tmp_path, "p", _depth_run(tmp_path, 1.0, noisy))
    notes = _said(path)
    assert len(notes) == 2
    assert all("has another one" in n for n in notes)
    predict(path)


def test_petro_elastic_variables_are_left_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A prediction forecasts the deck's series, which do not depend on them."""
    section = _depth_run(tmp_path, None, SPREAD)
    model = Path(section.split('"')[1])
    config = composition.load_config(tmp_path / "hm.toml")
    layout = composition.build_layout(config)
    with pytest.raises(ConfigError, match="was not trained on depth"):
        surrogates.refuse_unlearnt_prediction(config, model, layout)
    owner = SimpleNamespace(state_variables=("depth",))
    monkeypatch.setattr(composition, "build_geophysics", lambda config: owner)
    seismic = config.model_copy(update={"geophysics": object()})
    assert surrogates.refuse_unlearnt_prediction(seismic, model, layout) == ([], None)

    def missing(config: object) -> None:
        raise FileNotFoundError("grid.EGRID")

    monkeypatch.setattr(composition, "build_geophysics", missing)
    with pytest.raises(ConfigError, match=r"run's \[geophysics\] cannot be built.*grid"):
        surrogates.refuse_unlearnt_prediction(seismic, model, layout)


def test_every_validation_says_what_the_start_will_tell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The service (so the command, the REST API and a submission) and the tools."""
    from apex.client import Client
    from apex.services import tools

    path = _prediction(tmp_path, "p", _depth_run(tmp_path, 1.0, SPREAD))
    client = Client(tmp_path / "service")
    found = client.validate_prediction(path)
    assert not found.valid
    assert "had one value of depth" in found.errors[0]
    monkeypatch.setattr(surrogates, "VALIDATION_READ_BYTES", 0)
    found = client.validate_prediction(path)
    assert found.valid
    assert len(found.notes) == 2
    monkeypatch.setattr(tools, "_confine_config", lambda *args, **kwargs: None)
    monkeypatch.setattr(tools, "_issue_token", lambda *args: {})
    session = cast(Any, SimpleNamespace())
    assert tools._validate_prediction(session, path)["notes"] == found.notes


def test_a_finished_prediction_with_a_failed_member_is_judged(tmp_path: Path) -> None:
    """The member would be forecast again, with the surrogate."""
    from apex.services import prediction
    from apex.storage.prediction_directory import PredictionDirectory

    path = _prediction(tmp_path, "p", _depth_run(tmp_path, 1.0, SPREAD))
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(prediction, "_judge_ensembles", lambda *args, **kwargs: [])
        predict(path)
    config = prediction.load_prediction_config(path)
    assert prediction._is_finished(config)
    original = PredictionDirectory.load_forecast

    def failed(self: PredictionDirectory, name: str) -> Any:  # noqa: ANN401
        found = original(self, name)
        return dataclasses.replace(
            found,
            member_ids=found.member_ids[1:],
            values=found.values[..., 1:],
            failed_member_ids=found.member_ids[:1],
        )

    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(PredictionDirectory, "load_forecast", failed)
        assert not prediction._is_finished(config)
        with pytest.raises(ConfigError, match="had one value of depth"):
            _said(path)


def test_an_empty_checkpoint_is_left_to_the_start(tmp_path: Path) -> None:
    path = _prediction(tmp_path, "p", _depth_run(tmp_path, 1.0, SPREAD))
    for file in (tmp_path / "runs" / "hm" / "checkpoints").glob("iter_*.npz"):
        file.write_bytes(b"")
    notes = _said(path)
    assert len(notes) == 2
    assert all("cannot be read now" in n for n in notes)


def test_an_early_start_model_misses_part_of_the_effect(tmp_path: Path) -> None:
    """Each member's own simulation follows the variable, what the surrogate adds does not."""
    path = _prediction(tmp_path, "p", _depth_run(tmp_path, 1.0, SPREAD, EARLY))
    said = _refused(tmp_path, path, "had one value of depth")
    assert "only the simulation each forecast starts from follows it" in said
    assert "miss part of the effect of depth" in said


def test_a_property_is_judged_after_its_parameterization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ensembles vary the state variable, but the property the deck reads is what counts."""
    section = _depth_run(tmp_path, 1.0, SPREAD)
    path = _prediction(tmp_path, "p", section)

    class Excess:
        """The build's 1.0, and what the state variable exceeds ``top`` by."""

        variables = ("depth",)
        outputs = ("depth",)
        top = 9.0  # its upper bound

        def properties(self, state: Any) -> Any:  # noqa: ANN401
            return {"depth": 1.0 + np.maximum(state["depth"] - self.top, 0.0)}

    monkeypatch.setattr(composition, "build_parameterizations", lambda config: [Excess()])
    assert _said(path) == []
    monkeypatch.setattr(Excess, "top", 2.0)
    with pytest.raises(ConfigError, match="the ensemble 'posterior' varies it"):
        _said(path)


def _study_of(folder: Path, surrogate: str) -> Path:
    """A study of the case with a prediction, whose one cell is the run already made."""
    path = folder / "study.toml"
    model = surrogate.split('"')[1]
    path.write_text(f"""
[study]
name = "again"
replicates = 1
metrics = ["rmse:all"]

[study.cases]
case = "hm.toml"

[[study.variants]]
name = "plain"

[[study.predictions]]
prediction = {{ name = "p", ensembles = ["posterior"], outputs = {{ vectors = ["{cases.DATATYPES[0]}"] }} }}
surrogate = {{ model_file = "{model}", outside = "simulator" }}
""")  # noqa: E501
    return path


def test_a_study_judges_the_predictions_of_a_run_it_would_reuse(tmp_path: Path) -> None:
    """At its planning, before a cell is queued; a guest's study does not reuse the owner's."""
    from apex.core.storage import CatalogueEntry
    from apex.services.api import ApexService

    study = _study_of(tmp_path, _depth_run(tmp_path, 1.0, SPREAD))
    service = ApexService(tmp_path / "service")
    before = service.validate_study(study)
    assert before.valid, before.errors
    [plan] = before.plans
    service.store.register(
        CatalogueEntry(plan.run_id, tmp_path / "runs" / "hm", "hm", "2026-01-01T00:00:00", {})
    )
    found = service.validate_study(study)
    assert not found.valid
    [error] = found.errors
    assert "prediction 'p': every training run" in error
    assert "had one value of depth" in error
    with pytest.raises(ConfigError, match=r"invalid study.*had one value of depth"):
        service.submit_study(study, approved=True)
    assert service.jobs.all_records() == []
    guest = service.validate_study(study, annotations={"submitted_by": "guest:someone"})
    assert guest.valid, guest.errors


def test_a_study_says_what_its_predictions_cannot_tell_yet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from apex.core.storage import CatalogueEntry
    from apex.services.api import ApexService

    study = _study_of(tmp_path, _depth_run(tmp_path, 1.0, SPREAD))
    service = ApexService(tmp_path / "service")
    [plan] = service.validate_study(study).plans
    service.store.register(
        CatalogueEntry(plan.run_id, tmp_path / "runs" / "hm", "hm", "2026-01-01T00:00:00", {})
    )
    monkeypatch.setattr(surrogates, "VALIDATION_READ_BYTES", 0)
    found = service.validate_study(study)
    assert found.valid, found.errors
    [note] = found.notes
    assert "prediction 'p': " in note
    assert "start will tell" in note


def test_a_build_with_round_off_records_the_input_as_constant() -> None:
    """Of an updated ensemble, say; a small spread on a large value is a spread."""
    from apex.domain.surrogate import one_value_each
    from apex.storage.surrogate_files import _constant

    noisy = np.full((1, 40), 0.7)
    noisy[0, ::3] = np.nextafter(0.7, 1.0)
    assert _constant({"depth": noisy, "x": SPREAD[None, :]}) == {"depth": noisy[0, 0]}
    assert one_value_each(noisy)
    assert one_value_each(noisy.astype(np.float32))
    assert one_value_each(np.zeros((3, 4)))
    assert not one_value_each(6.5e6 + np.linspace(-6.0, 6.0, 40)[None, :])
    assert not one_value_each(np.array([[0.7, 0.7], [0.0, 1e-30]]))
    assert not one_value_each(np.array([[np.inf, 1.0]]))
    assert not one_value_each(np.array([[np.nan, np.nan]]))
