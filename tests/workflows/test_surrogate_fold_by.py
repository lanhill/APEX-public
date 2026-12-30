"""Folds that keep all runs of a model together.

The case is a robust optimization of a toy reservoir: member ``m`` of the design runs
realization ``m mod 3`` under controls of its own, so the 12 runs hold 3 models.
"""

import importlib.util
import json
import logging
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from types import ModuleType
from typing import ClassVar

import numpy as np
import pytest
from numpy.typing import NDArray

from apex.core.errors import ConfigError, WorkflowError
from apex.core.plugins import parameterizations, simulators, surrogate_models
from apex.core.surrogates import SurrogateCapabilities, equal_columns
from apex.domain.observations import DataKey
from apex.domain.state import StateLayout, StateVariable
from apex.domain.surrogate import DesignSection, SnapshotProvenance, SnapshotSet
from apex.services import surrogates
from apex.storage.surrogate_directory import MemberRecord, SurrogateDirectory
from apex.workflows.surrogate import fold_split, fold_split_by_model


def _load(name: str) -> ModuleType:
    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"_{name}_fold_by", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


toy = _load("test_surrogate_optimization")
cases = _load("surrogate_cases")

PLAIN, NEEDS, CONTROLS = "test_fold_plain", "test_fold_needs", "test_fold_controls"
CALIBRATED, NAMED, UNNAMED = "test_fold_calibrated", "test_fold_named", "test_fold_unnamed"
SHARED = "share their model with training runs"


class _Needs(toy._Features):  # type: ignore[misc, name-defined]
    """The same map, for a procedure that must be validated on unseen models."""

    leaves_out_models = True


class _Controls(toy._Features):  # type: ignore[misc, name-defined]
    """The same map, declared a model of the controls alone."""

    capabilities = SurrogateCapabilities(inputs=frozenset({"controls"}))


class _Calibrated(toy._Features):  # type: ignore[misc, name-defined]
    """The same map; records the models of each fit's runs and of its calibration runs."""

    uses_calibration_runs = True
    fits: ClassVar[list[tuple[set[float], set[float]]]] = []

    def fit(self, snapshots: SnapshotSet, rng: np.random.Generator) -> None:
        extra = snapshots.calibration_inputs
        self.fits.append((
            set(snapshots.inputs["perm"][0].tolist()),
            set() if extra is None else set(extra["perm"][0].tolist()),
        ))  # fmt: skip
        super().fit(snapshots, rng)


class _Named(cases.Affine):  # type: ignore[misc, name-defined]
    """An affine map of a state that holds the control ``u``, and says so."""

    control_variables = ("u",)


@pytest.fixture(autouse=True)
def _registered() -> Iterator[None]:
    simulators.register("test_toy_surrogate_reservoir")(toy.ToyReservoir)
    toy.ToyReservoir.runs = 0
    _Calibrated.fits.clear()
    for name, kind in KINDS.items():
        surrogate_models.register(name)(kind)
    try:
        yield
    finally:
        simulators.remove("test_toy_surrogate_reservoir")
        for name in KINDS:
            surrogate_models.remove(name)


KINDS: dict[str, Callable[..., object]] = {
    PLAIN: toy._Features, NEEDS: _Needs, CONTROLS: _Controls, CALIBRATED: _Calibrated,
    NAMED: _Named, UNNAMED: cases.Affine,
}  # fmt: skip


def _write(
    folder: Path, design: str = "", *, model: str = PLAIN, name: str = "b", realizations: int = 3
) -> Path:
    perm = np.linspace(0.5, 1.5, realizations)[None, :]
    np.savez(folder / f"perm{realizations}.npz", perm=perm)
    extra = f'[model]\nrealizations_file = "perm{realizations}.npz"'
    toy._case(folder, f"case{realizations}", extra=extra)
    path = folder / f"{name}.toml"
    path.write_text(f"""
[surrogate]
name = "{name}"
model = "{model}"
seed = 3

[case]
config_file = "case{realizations}.toml"
outputs = "responses"

[design]
plan = "lhs"
{design or "training = 12" + chr(10) + 'validation = "folds"' + chr(10) + "folds = 3"}
""")
    return path


def _folds(extra: str = "", folds: int = 3) -> str:
    return f'training = 12\nvalidation = "folds"\nfolds = {folds}\n{extra}'


def _record(path: Path) -> dict[str, object]:
    document = json.loads((path / "folds.json").read_text())
    assert isinstance(document, dict)
    return document


def test_equal_columns_label_runs_of_the_same_values() -> None:
    inputs = {
        "k": np.array([[1.0, 2.0, 1.0, 1.0], [0.0, 0.0, -0.0, 5.0]]),
        "u": np.array([[1.0, 2.0, 3.0, 4.0]]),
    }
    assert equal_columns(inputs, ["k"]).tolist() == [0, 1, 0, 2]
    assert equal_columns(inputs, ["k", "u"]).tolist() == [0, 1, 2, 3]
    with pytest.raises(ValueError, match="no variable"):
        equal_columns(inputs, [])


def test_the_split_by_model_cuts_the_models_as_runs_are_cut() -> None:
    ids, models = [9, 1, 4, 7, 2, 8, 3], [5, 0, 5, 2, 0, 7, 2]
    split = fold_split_by_model(ids, models, 3, 11)
    of = dict(zip(ids, models, strict=True))
    # By hand: the models by their first runs are 0 (1), 2 (3), 5 (4), 7 (8).
    parts = np.array_split(np.random.default_rng(11).permutation(4), 3)
    expected = [
        tuple(sorted(r for r in ids if of[r] in {[0, 2, 5, 7][int(p)] for p in part}))
        for part in parts
    ]
    assert split == expected
    # One run per model: the split of runs. Too few models: both numbers.
    assert fold_split_by_model(ids, list(range(7)), 3, 11) == fold_split(ids, 3, 11)
    with pytest.raises(WorkflowError, match=r"at least 5 different models.* 7 .* have 4"):
        fold_split_by_model(ids, models, 5, 0)


def test_an_unset_fold_by_leaves_the_design_and_the_record_as_they_were(tmp_path: Path) -> None:
    unset = DesignSection(training=6, validation="folds")
    assert "fold_by" not in unset.model_dump_json()
    named = DesignSection(training=6, validation="folds", fold_by="run")
    assert json.loads(named.model_dump_json())["fold_by"] == "run"
    with pytest.raises(ValueError, match="fold_by is for validation = 'folds'"):
        DesignSection(training=6, held_out=2, fold_by="model")

    result = surrogates.build(_write(tmp_path))
    record = _record(result.path)
    assert set(record) == {"mode", "folds", "fold_seed", "per_fold", "note"}
    split = [tuple(f["runs"]) for f in record["per_fold"]]  # type: ignore[attr-defined]
    assert split == fold_split(range(12), 3, 3)
    run = surrogates.build(_write(tmp_path, _folds('fold_by = "run"'), name="run"))
    assert _record(run.path) == record


def test_folds_by_model_leave_whole_models_out(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = _write(tmp_path, _folds('fold_by = "model"'))
    assert surrogates.plan_build(surrogates.load_surrogate_config(path)).fold_by == "model"
    with caplog.at_level(logging.WARNING):
        result = surrogates.build(path)
    assert SHARED not in caplog.text
    record = _record(result.path)
    assert record["fold_by"] == "model"
    assert record["models_per_fold"] == [1, 1, 1]
    folds = record["per_fold"]
    assert isinstance(folds, list)
    assert sorted(tuple(f["runs"]) for f in folds) == [
        tuple(range(first, 12, 3)) for first in range(3)
    ]
    # Pooled over the runs, not the models.
    gate = json.loads((result.path / "gate.json").read_text())
    assert sorted(gate["held_out"]) == list(range(12))


def test_changing_fold_by_refits_on_the_runs_made(tmp_path: Path) -> None:
    first = surrogates.build(_write(tmp_path))
    runs = toy.ToyReservoir.runs
    second = surrogates.build(_write(tmp_path, _folds('fold_by = "model"')))
    assert second.path == first.path
    assert toy.ToyReservoir.runs == runs
    assert _record(second.path)["fold_by"] == "model"


def test_shared_models_are_warned_of_once_with_their_number(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING):
        surrogates.build(_write(tmp_path))
    said = [r.getMessage() for r in caplog.records if SHARED in r.getMessage()]
    # Folds of 4 runs over 3 models of 4 runs: count by hand.
    split = fold_split(range(12), 3, 3)
    shared = sum(
        any(q % 3 == r % 3 for other in split if other is not fold for q in other)
        for fold in split
        for r in fold
    )
    assert shared > 0
    assert len(said) == 1
    assert said[0].startswith(f"{shared} of 12 ")
    assert "fold_by = 'model'" in said[0]
    caplog.clear()
    held = "training = 9\nheld_out = 3"
    with caplog.at_level(logging.WARNING):
        surrogates.build(_write(tmp_path, held, name="held"))
    said = [r.getMessage() for r in caplog.records if SHARED in r.getMessage()]
    assert len(said) == 1
    assert said[0].startswith("3 of 3 ")


@pytest.mark.parametrize("realizations", [12, 1])
@pytest.mark.parametrize("design", [_folds(), "training = 9\nheld_out = 3"])
def test_no_warning_without_repeats_or_with_a_single_model(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, realizations: int, design: str
) -> None:
    with caplog.at_level(logging.WARNING):
        surrogates.build(_write(tmp_path, design, realizations=realizations))
    assert SHARED not in caplog.text


def test_a_plugin_that_needs_whole_models_left_out_gets_them_or_refuses(tmp_path: Path) -> None:
    path = _write(tmp_path, model=NEEDS)
    assert surrogates.plan_build(surrogates.load_surrogate_config(path)).fold_by == "model"
    assert _record(surrogates.build(path).path)["fold_by"] == "model"
    run = _write(tmp_path, _folds('fold_by = "run"'), model=NEEDS, name="run")
    with pytest.raises(ConfigError, match="needs folds of whole models"):
        surrogates.plan_build(surrogates.load_surrogate_config(run))
    held = _write(tmp_path, "training = 9\nheld_out = 3", model=NEEDS, name="held")
    with pytest.raises(ConfigError, match="3 of the 3 held-out runs have the model"):
        surrogates.build(held)
    one = _write(tmp_path, model=NEEDS, name="one", realizations=1)
    with pytest.raises(ConfigError, match=r"have 1; .*several realizations"):
        surrogates.build(one)


def test_folds_by_model_that_cannot_be_made_are_refused(tmp_path: Path) -> None:
    few = _write(tmp_path, _folds('fold_by = "model"', folds=4))
    with pytest.raises(ConfigError, match=r"at least 4 different models.* have 3; use fold_by"):
        surrogates.build(few)
    assert toy.ToyReservoir.runs == 0
    controls = _write(tmp_path, _folds('fold_by = "model"'), model=CONTROLS, name="controls")
    with pytest.raises(ConfigError, match="takes controls only"):
        surrogates.build(controls)
    assert toy.ToyReservoir.runs == 0


@pytest.mark.parametrize("design", [_folds(), "training = 9\nheld_out = 3"])
@pytest.mark.parametrize("realizations", [0, 1, 3])
def test_what_a_plugin_cannot_be_validated_on_is_refused_before_any_run(
    tmp_path: Path, design: str, realizations: int
) -> None:
    """No realizations file is one model, as a file of one is; three suit three folds only."""
    path = _write(tmp_path, design, model=NEEDS, realizations=max(realizations, 1))
    if realizations == 0:
        toy._case(tmp_path, "case1")
    if realizations == 3 and "folds" in design:
        surrogates.plan_build(surrogates.load_surrogate_config(path))
        return
    said = "have 1;" if "folds" in design else "held-out runs have the model"
    for refused in (
        lambda: surrogates.plan_build(surrogates.load_surrogate_config(path)),
        lambda: surrogates.build(path),
    ):
        with pytest.raises(ConfigError, match=f"{said}.*several realizations are needed"):
            refused()
    assert toy.ToyReservoir.runs == 0


def test_a_fold_of_models_is_fitted_without_their_calibration_runs(tmp_path: Path) -> None:
    extra = "calibration = 6\n"
    surrogates.build(_write(tmp_path, _folds(extra), model=CALIBRATED))
    assert all(calibration == {0.5, 1.0, 1.5} for _, calibration in _Calibrated.fits)
    _Calibrated.fits.clear()
    # The same runs, folds of models: refitted, no fold saved for single runs taken for it.
    surrogates.build(_write(tmp_path, _folds(extra + 'fold_by = "model"'), model=CALIBRATED))
    *folds, shipped = _Calibrated.fits
    assert len(folds) == 3
    assert all(runs == calibration and len(runs) == 2 for runs, calibration in folds)
    assert shipped == ({0.5, 1.0, 1.5}, {0.5, 1.0, 1.5})


def test_extra_runs_are_kept_by_position() -> None:
    runs = cases_set()
    kept = runs.with_extra_runs([1], [0, 2])
    assert kept.calibration_ids == (8,)
    assert kept.calibration_inputs is not None
    assert kept.calibration_outputs is not None
    assert kept.coarse_only_inputs is not None
    assert kept.calibration_inputs["x"].tolist() == [[8.0]]
    assert kept.calibration_outputs.tolist() == [[80.0]]
    assert kept.coarse_only_inputs["x"].tolist() == [[1.0, 3.0]]
    none = runs.with_extra_runs([], [])
    assert none.calibration_runs() is None
    assert none.n_coarse_only == 0
    np.testing.assert_array_equal(none.outputs, runs.outputs)


def cases_set() -> SnapshotSet:
    """Return a set of two runs with two calibration runs and three coarse-only members."""
    return SnapshotSet(
        layout=StateLayout((StateVariable("x", 1),)),
        inputs={"x": np.array([[1.0, 2.0]])},
        keys=(DataKey("1", "Y", 0),),
        outputs=np.array([[10.0, 20.0]]),
        run_ids=(0, 1),
        provenance=SnapshotProvenance(simulator="toy", plan="prior", seed=1),
        coarse_outputs=np.array([[1.0, 2.0]]),
        coarse_only_inputs={"x": np.array([[1.0, 2.0, 3.0]])},
        coarse_only_outputs=np.array([[1.0, 2.0, 3.0]]),
        calibration_inputs={"x": np.array([[7.0, 8.0]])},
        calibration_outputs=np.array([[70.0, 80.0]]),
        calibration_ids=(7, 8),
    )


def test_a_complete_build_is_validated_again_once_its_plugin_needs_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _write(tmp_path)
    held = _write(tmp_path, "training = 9\nheld_out = 3", name="held")
    first = surrogates.build(path)
    surrogates.build(held)
    runs = toy.ToyReservoir.runs
    monkeypatch.setattr(toy._Features, "leaves_out_models", True, raising=False)
    second = surrogates.build(path)
    assert _record(second.path)["fold_by"] == "model"
    assert second.path == first.path
    with pytest.raises(ConfigError, match="held-out runs have the model"):
        surrogates.build(held)
    with pytest.raises(ConfigError, match="needs folds of whole models"):
        surrogates.build(_write(tmp_path, _folds('fold_by = "run"')))
    assert toy.ToyReservoir.runs == runs


def test_a_stopped_build_resumes_its_folds_of_models(tmp_path: Path) -> None:
    whole = surrogates.build(_write(tmp_path, _folds('fold_by = "model"'), name="whole"))
    path = _write(tmp_path, _folds('fold_by = "model"'), name="parts")
    config = surrogates.load_surrogate_config(path)
    assert config.surrogate.output_dir is not None
    folds = config.surrogate.output_dir / "folds"
    first = surrogates.build_config(config, stopped=lambda: (folds / "fold_0.npz").is_file())
    assert not first.complete
    finished = surrogates.resume_build(first.path)
    assert finished.complete
    for name in ("model/surrogate.json", "model/surrogate.npz", "gate.json", "folds.json"):
        assert (finished.path / name).read_bytes() == (whole.path / name).read_bytes(), name


def _history_match(
    folder: Path, model: str, design: str, *, repeats: bool = True, bounds: str = "",
    extra: str = "", reads: str = "k",
) -> Path:  # fmt: skip
    """Write a build of a history match whose state holds a model ``k`` and a control ``u``.

    The 12 runs of the design's ensemble are 4 models under 3 controls each (else 12 models).
    ``bounds``: more lines of ``u``'s section; ``reads``: what the simulator reads for ``k``.
    """
    rng = np.random.default_rng(1)
    keys = cases.keys_in_order()
    np.savez(folder / "forward.npz", matrix=rng.standard_normal((len(keys), 3)))
    np.savez(folder / "truth.npz", k=np.zeros(2), u=np.zeros(1))
    k = np.tile(rng.standard_normal((2, 4)), 3) if repeats else rng.standard_normal((2, 12))
    np.savez(folder / "ensemble.npz", k=k, u=rng.standard_normal((1, 12)))
    rows = [f"{t},{d},0.0,1.0" for t, d in keys]
    (folder / "observations.csv").write_text(
        "\n".join(["time,datatype,value,variance", *rows]) + "\n"
    )
    outputs = ", ".join(f'["{t}", "{d}"]' for t, d in keys)
    (folder / "hm.toml").write_text(f"""
[run]
name = "hm"
seed = 1

[[state.variables]]
name = "k"
size = 2

[[state.variables]]
name = "u"
size = 1
{bounds}

[prior]
ensemble_size = 12
generator = {{ name = "gaussian", options = {{ mean = 0.0, std = 1.0 }} }}

[observations]
file = "observations.csv"

[case]
truth_file = "truth.npz"

[simulator]
name = "linear"

[simulator.options]
forward_file = "forward.npz"
variables = ["{reads}", "u"]
outputs = [{outputs}]

[execution]
name = "serial"

[method]
{cases.ESMDA}

{extra}
""")
    path = folder / "build_hm.toml"
    path.write_text(f"""
[surrogate]
name = "hm_{model}"
model = "{model}"
seed = 3

[case]
config_file = "hm.toml"

[design]
plan = "file"
ensemble_file = "ensemble.npz"
{design}
""")
    return path


def test_a_history_match_tells_models_by_the_controls_the_plugin_names(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    result = surrogates.build(_history_match(tmp_path, NAMED, _folds('fold_by = "model"')))
    record = _record(result.path)
    assert record["models_per_fold"] == [2, 1, 1]
    folds = record["per_fold"]
    assert isinstance(folds, list)
    for fold in folds:  # runs j, j + 4 and j + 8 are one model
        assert {(r + 4) % 12 for r in fold["runs"]} == set(fold["runs"])
    with pytest.raises(ConfigError, match=r"at least 5 different models.* have 4"):
        surrogates.build(_history_match(tmp_path, NAMED, _folds('fold_by = "model"', folds=5)))
    with caplog.at_level(logging.WARNING):
        surrogates.build(_history_match(tmp_path, NAMED, _folds()))
    assert SHARED in caplog.text


def test_a_plugin_that_does_not_name_its_controls_is_never_taken_to_have_none(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = _history_match(tmp_path, UNNAMED, _folds('fold_by = "model"'))
    for refused in (
        lambda: surrogates.plan_build(surrogates.load_surrogate_config(path)),
        lambda: surrogates.build(path),
    ):
        with pytest.raises(ConfigError, match="does not say which of the case's state variables"):
            refused()
    for design in (_folds(), "training = 9\nheld_out = 3"):
        caplog.clear()
        folder = tmp_path / design.split("\n")[0].replace(" ", "")
        folder.mkdir()
        with caplog.at_level(logging.WARNING):
            surrogates.build(_history_match(folder, UNNAMED, design))
        said = [m for m in caplog.messages if "does not say which inputs are controls" in m]
        assert len(said) == 1
        assert said[0].startswith("some runs have equal values of k. ")
    caplog.clear()
    other = tmp_path / "other"
    other.mkdir()
    with caplog.at_level(logging.WARNING):
        surrogates.build(_history_match(other, UNNAMED, _folds(), repeats=False))
    assert "which inputs are controls" not in caplog.text


def test_early_responses_carry_the_model(tmp_path: Path) -> None:
    """A surrogate of controls and early responses is not one of the controls alone."""

    class Early(cases.EarlyLinear):  # type: ignore[misc, name-defined]
        capabilities = SurrogateCapabilities(inputs=frozenset({"controls", "early_responses"}))
        control_variables = ("u",)

    path = _history_match(tmp_path, NAMED, _folds())
    config = surrogates.load_surrogate_config(path)
    case = surrogates._build_case(config)
    made = surrogates._model_inputs(Early(), case)
    assert made is not None
    assert made.names == ("k",)
    assert not made.unknown


def test_a_held_out_build_of_unseen_models_drops_their_calibration_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_Calibrated, "leaves_out_models", True, raising=False)
    design = "training = 9\nheld_out = 3\ncalibration = 6"
    surrogates.build(_write(tmp_path, design, model=CALIBRATED, realizations=12))
    # Ids 0..2 held out, 3..11 training, 12..17 calibration: realizations 0..5, 0..2 held out.
    perm = np.linspace(0.5, 1.5, 12).tolist()
    assert _Calibrated.fits == [(set(perm[3:]), set(perm[3:6]))]


def test_a_fold_that_loses_every_calibration_run_is_warned_of(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    design = _folds('calibration = 1\nfold_by = "model"')
    with caplog.at_level(logging.WARNING):
        surrogates.build(_write(tmp_path, design, model=CALIBRATED))
    said = [m for m in caplog.messages if "without calibration runs" in m]
    assert len(said) == 1


def test_held_out_runs_drawn_from_a_file_are_judged_by_the_models_drawn(tmp_path: Path) -> None:
    """Plan file picks the ensemble's columns by the seed: 8 realizations over 9 columns."""
    rng = np.random.default_rng(1)
    np.savez(tmp_path / "controls.npz", inj=rng.uniform(50.0, 350.0, (2, 9)))
    accepted = []
    for seed in range(12):
        path = _write(tmp_path, "training = 8\nheld_out = 1", model=NEEDS, name=f"s{seed}",
                      realizations=8)  # fmt: skip
        text = path.read_text().replace(
            'plan = "lhs"', 'plan = "file"\nensemble_file = "controls.npz"'
        )
        path.write_text(text.replace("seed = 3", f"seed = {seed}"))
        surrogates.plan_build(surrogates.load_surrogate_config(path))  # cannot tell yet
        runs = toy.ToyReservoir.runs
        try:
            result = surrogates.build(path)
        except ConfigError as error:
            said = str(error)
            assert "held-out runs have the model" in said
            assert toy.ToyReservoir.runs == runs
        else:
            accepted.append(seed)
            drawn = np.load(result.path / "design.npz")
            names = [str(n) for n in drawn["variables"]]
            held = drawn[f"held_out_{names.index('perm')}"][0]
            assert held[0] not in drawn[f"training_{names.index('perm')}"][0]
    assert 0 < len(accepted) < 12  # both happen over the seeds


class _ThenZero:
    """Maps ``k`` to ``k + 10`` below 5 and to 0 above: applied twice, every model is one."""

    variables = ("k",)

    def __init__(self, output: str = "k") -> None:
        self.outputs = (output,)

    def properties(
        self, state: Mapping[str, NDArray[np.float64]]
    ) -> dict[str, NDArray[np.float64]]:
        k = np.asarray(state["k"])
        return {self.outputs[0]: np.where(k < 5.0, k + 10.0, 0.0)}


@pytest.mark.parametrize("output", ["k", "kk"])
def test_chosen_runs_are_judged_by_the_inputs_they_hold(tmp_path: Path, output: str) -> None:
    """A snapshot file's inputs are the parameterizations' outputs: never mapped again."""
    parameterizations.register("test_fold_then_zero")(_ThenZero)
    try:
        extra = f"""
[[parameterizations]]
name = "test_fold_then_zero"
options = {{ output = "{output}" }}
"""
        path = _history_match(tmp_path, NAMED, _folds(), extra=extra, reads=output)
        bank = surrogates.build(path, runs_only=True).path
        (tmp_path / "runs.json").write_text(json.dumps({"training": list(range(12))}))
        text = path.read_text().split("[design]")[0].replace("hm_test", "chosen_test")
        chosen = tmp_path / "chosen.toml"
        chosen.write_text(f"""{text}
[design]
plan = "snapshots"
snapshots_file = "{bank / "snapshots.npz"}"
runs_file = "runs.json"
{_folds('fold_by = "model"', folds=4)}
""")
        assert _record(surrogates.build(chosen).path)["models_per_fold"] == [1, 1, 1, 1]
    finally:
        parameterizations.remove("test_fold_then_zero")


def test_a_refused_change_leaves_a_complete_build_as_it_was(tmp_path: Path) -> None:
    built = surrogates.build(_history_match(tmp_path, NAMED, _folds('fold_by = "model"')))
    names = ("config.json", "state.json", "design.npz", "summary.json")
    before = {n: (built.path / n).read_bytes() for n in names}
    with pytest.raises(ConfigError, match="at least 5 different models"):
        surrogates.build(_history_match(tmp_path, NAMED, _folds('fold_by = "model"', folds=5)))
    assert {n: (built.path / n).read_bytes() for n in names} == before
    assert surrogates.resume_build(built.path).summary == built.summary


def test_a_complete_held_out_build_is_fitted_again_without_runs_it_would_drop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _write(tmp_path, "training = 9\nheld_out = 3\ncalibration = 6", model=CALIBRATED,
                  realizations=12)  # fmt: skip
    surrogates.build(path)
    monkeypatch.setattr(_Calibrated, "leaves_out_models", True, raising=False)
    assert surrogates.build(path).summary.calibration_runs == 3
    assert [len(calibration) for _, calibration in _Calibrated.fits] == [6, 3]
    surrogates.build(path)  # complete as it is now
    assert len(_Calibrated.fits) == 2


def test_a_complete_build_is_split_again_once_its_controls_are_named_otherwise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _history_match(tmp_path, NAMED, _folds('fold_by = "model"'))
    monkeypatch.setattr(_Named, "control_variables", ())
    assert _record(surrogates.build(path).path)["models_per_fold"] == [4, 4, 4]
    monkeypatch.setattr(_Named, "control_variables", ("u",))
    assert _record(surrogates.build(path).path)["models_per_fold"] == [2, 1, 1]


def test_a_held_out_build_that_loses_every_calibration_run_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(_Calibrated, "leaves_out_models", True, raising=False)
    # Calibration ids 12..14 are realizations 0..2, the held-out runs' own.
    path = _write(tmp_path, "training = 9\nheld_out = 3\ncalibration = 3", model=CALIBRATED,
                  realizations=12)  # fmt: skip
    with caplog.at_level(logging.WARNING):
        result = surrogates.build(path)
    assert [c for _, c in _Calibrated.fits] == [set()]
    assert result.summary.calibration_runs == 0
    assert len([m for m in caplog.messages if "without calibration runs" in m]) == 1


def test_a_file_that_repeats_a_realization_is_not_refused_early(tmp_path: Path) -> None:
    """Realizations a, a, b and two runs: the columns drawn may be a and b."""
    design = _folds('fold_by = "model"', folds=2).replace("training = 12", "training = 2")
    path = _write(tmp_path, design)
    np.savez(tmp_path / "perm3.npz", perm=np.array([[0.5, 0.5, 1.5]]))
    np.savez(tmp_path / "controls.npz", inj=np.array([[100.0, 200.0, 300.0]] * 2))
    file = 'plan = "file"\nensemble_file = "controls.npz"'
    path.write_text(path.read_text().replace('plan = "lhs"', file))
    assert surrogates.plan_build(surrogates.load_surrogate_config(path)).fold_by == "model"
    np.savez(tmp_path / "perm3.npz", perm=np.array([[0.5, 0.5, 0.5]]))
    with pytest.raises(ConfigError, match="have 1"):
        surrogates.plan_build(surrogates.load_surrogate_config(path))


def test_the_way_out_of_shared_held_out_models_names_its_cost(tmp_path: Path) -> None:
    held = _write(tmp_path, "training = 9\nheld_out = 3", model=NEEDS)
    with pytest.raises(ConfigError, match=r"another build, .*its runs again"):
        surrogates.build(held)


@pytest.mark.parametrize("change", ['fold_by = "model"', "fold_seed = 11"])
def test_a_refit_killed_before_its_summary_is_not_taken_for_the_last_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    original = _write(tmp_path)
    first = surrogates.build(original)
    text = original.read_text()

    def killed(*args: object, **kwargs: object) -> None:
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(surrogates, "write_cost", killed)  # after the model, before the summary
        with pytest.raises(KeyboardInterrupt):
            surrogates.build(_write(tmp_path, _folds(change)))
    original.write_text(text)
    again = surrogates.build(original)
    stored = surrogates.load_surrogate(first.path / "model" / "surrogate.json")
    assert again.summary.identity == stored.identity == first.summary.identity


def test_values_clipped_to_their_bounds_are_no_sign_of_shared_models(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = _history_match(tmp_path, UNNAMED, _folds(), repeats=False,
                          bounds="lower = -0.3\nupper = 0.3")  # fmt: skip
    drawn = np.load(tmp_path / "ensemble.npz")
    u = np.clip(drawn["u"], -0.3, 0.3)
    assert len(set(u[0])) < 12 - 1  # several at a bound
    np.savez(tmp_path / "ensemble.npz", k=drawn["k"], u=u)
    with caplog.at_level(logging.WARNING):
        surrogates.build(path)
    assert "controls" not in caplog.text


@pytest.mark.parametrize("size", [1, 3])
def test_a_field_of_bound_values_still_shows_repeats(size: int) -> None:
    """A 0/1 facies field lies on its bounds everywhere; only a scalar is clipped there."""
    variable = StateVariable("facies", size, 0.0, 1.0)
    models = np.array([[0.0, 1.0, 1.0, 0.0], [1.0, 0.0, 1.0, 0.0], [1.0, 1.0, 0.0, 0.0]])[:size]
    assert surrogates._repeats(np.tile(models, 2), variable) == (size > 1)


def test_a_change_refused_for_runs_lost_on_the_coarse_stack_leaves_the_build(
    tmp_path: Path,
) -> None:
    """A pair needs both stacks: a model whose coarse runs all failed is none."""
    built = surrogates.build(_history_match(tmp_path, NAMED, _folds('fold_by = "model"'))).path
    config = (built / "config.json").read_bytes()
    lost = [r for r in range(12) if r % 4 == 0]  # one model's three runs
    (built / "coarse").mkdir()
    SurrogateDirectory(built / "coarse").record(
        [MemberRecord(member_id=m, ok=False, message="lost", seconds=0.0) for m in lost]
    )
    with pytest.raises(ConfigError, match=r"at least 4 different models.* have 3"):
        surrogates.build(_history_match(tmp_path, NAMED, _folds('fold_by = "model"', folds=4)))
    assert (built / "config.json").read_bytes() == config


def test_a_change_refused_for_a_build_known_by_its_paths_leaves_it(tmp_path: Path) -> None:
    built = surrogates.build(_history_match(tmp_path, NAMED, _folds('fold_by = "model"'))).path
    config = surrogates.load_surrogate_config(tmp_path / "build_hm.toml")
    legacy = surrogates.fingerprint_parts(config, surrogates._build_case(config), legacy=True)
    SurrogateDirectory(built).write_state(
        surrogate_fingerprint=surrogates._fingerprint(legacy), fingerprint_parts=legacy
    )
    before = {n: (built / n).read_bytes() for n in ("config.json", "state.json")}
    with pytest.raises(ConfigError, match="at least 5 different models"):
        surrogates.build(_history_match(tmp_path, NAMED, _folds('fold_by = "model"', folds=5)))
    assert {n: (built / n).read_bytes() for n in before} == before
