"""Builds from chosen runs of a snapshot file, and ``--runs-only``.

The reference is the ordinary build whose runs the file holds: the same runs named in the same
order must give the same model, bit for bit, with no simulator run. The cases are the linear
ones of the other surrogate tests (loaded from their files: ``tests/`` is not a package).
"""

import importlib
import importlib.util
import json
import shutil
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from typer.testing import CliRunner

from apex.cli.main import app
from apex.cli.surrogate_commands import surrogate_plan_lines
from apex.core.errors import ConfigError
from apex.core.plugins import simulators, surrogate_models
from apex.domain.case_state import CaseMesh
from apex.domain.cell_graph import CellGraph, cell_graph_arrays
from apex.domain.observations import DataKey
from apex.domain.state import StateLayout, StateVariable
from apex.domain.surrogate import SnapshotProvenance, SnapshotSet, SurrogateBuildPlan
from apex.services import composition, surrogates
from apex.storage.surrogate_directory import (
    JOURNAL,
    SnapshotHeader,
    SurrogateDirectory,
    load_snapshots,
    read_snapshot_header,
    read_snapshot_inputs,
)


def _load(name: str) -> ModuleType:
    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"_{name}_for_snapshots", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cases = _load("surrogate_cases")
workflow = _load("test_surrogate_workflow")
calibrated = _load("test_surrogate_calibration_runs")
optimization = _load("test_surrogate_optimization")
simulated = _load("test_optimization_simulated")
graded = _load("test_surrogate_gradients")


class _PretrainedAffine(cases.Affine):  # type: ignore[misc,name-defined]
    """The affine map that takes a coarse stack's runs in training; it records their number."""

    trains_on_coarse = True

    def fit(self, snapshots: SnapshotSet, rng: np.random.Generator) -> None:
        super().fit(snapshots, rng)
        assert snapshots.coarse_outputs is not None
        only = snapshots.coarse_only_outputs
        self.std = 0.0 if only is None else float(only.shape[1])


PLUGINS = {
    "test_chosen_affine": cases.Affine,
    "test_chosen_coarse": cases.CoarseAffine,
    "test_chosen_pretrained": _PretrainedAffine,
    "test_affine_build": workflow._Affine,
    "test_affine_fields": workflow._AffineFields,
    "test_calibrated": calibrated._Calibrated,
    "test_toy_features": optimization._Features,
    "test_gradiented": graded._Gradiented,
}


@pytest.fixture(autouse=True)
def _registered() -> Iterator[None]:
    for name, plugin in PLUGINS.items():
        surrogate_models.register(name)(plugin)
    simulators.register("test_toy_surrogate_reservoir")(optimization.ToyReservoir)
    try:
        yield
    finally:
        for name in PLUGINS:
            surrogate_models.remove(name)
        simulators.remove("test_toy_surrogate_reservoir")


def _roles(build: Path) -> dict[str, list[int]]:
    design = SurrogateDirectory(build).load_design()
    assert design is not None
    return {"training": list(design.training_ids), "held_out": list(design.held_out_ids)}


def _chosen(
    config: Path,
    bank: Path,
    runs: Mapping[str, Sequence[object]],
    name: str = "chosen",
    **more: object,
) -> Path:
    """Write ``config``'s build again with plan ``snapshots`` over ``bank``'s file."""
    folder = config.parent
    (folder / f"{name}.json").write_text(json.dumps(runs))
    head, _, tail = config.read_text().partition("[design]")
    rest = tail[tail.index("\n[") :] if "\n[" in tail else ""
    lines = [f'snapshots_file = "{bank / "snapshots.npz"}"', f'runs_file = "{name}.json"']
    counts = {"training": len(runs["training"]), "held_out": len(runs.get("held_out", ()))} | more
    lines += [f"{k} = {json.dumps(v)}" for k, v in counts.items()]
    own = next(x for x in head.splitlines() if x.startswith("name = "))
    path = folder / f"{name}.toml"
    design = "\n".join(["[design]", 'plan = "snapshots"', *lines, ""])
    path.write_text(head.replace(own, f'name = "{name}"') + design + rest)
    return path


def _output(config: Path) -> Path:
    """Return a build's folder."""
    folder = surrogates.load_surrogate_config(config).surrogate.output_dir
    assert folder is not None
    return folder


def _plan(config: Path) -> SurrogateBuildPlan:
    """Return what ``apex validate`` says of a build."""
    return surrogates.plan_build(surrogates.load_surrogate_config(config))


def _arrays(build: Path) -> dict[str, NDArray[Any]]:
    with np.load(next((build / "model").glob("*.npz"))) as data:
        return {k: data[k] for k in data.files}


def _same_model(one: Path, other: Path) -> None:
    a, b = _arrays(one), _arrays(other)
    assert a.keys() == b.keys()
    for name in a:
        np.testing.assert_array_equal(a[name], b[name], err_msg=name)
    gates = [json.loads((x / "gate.json").read_text()) for x in (one, other)]
    assert gates[0] == gates[1]


# ---------------------------------------------------------------------------- --runs-only


def test_runs_only_makes_the_runs_and_a_later_build_fits_on_them(tmp_path: Path) -> None:
    """No model, a marked folder, every run in snapshots.npz; then the ordinary build, whose
    model is that of a build never stopped."""
    cases.write_case(tmp_path, name="hm")
    config = cases.write_build(tmp_path, "test_chosen_affine")
    result = CliRunner().invoke(app, ["surrogate", "build", str(config), "--runs-only",
                                      "--no-progress"])  # fmt: skip
    assert result.exit_code == 0, result.output
    assert "no model is fitted (--runs-only)" in result.output.replace("\n", " ")
    build = tmp_path / "runs" / "lin"
    assert not (build / "model").exists()
    assert not (build / "gate.json").exists()
    summary = json.loads((build / "summary.json").read_text())
    assert (summary["status"], summary["runs_only"], summary["simulator_runs"]) == (
        "stopped", True, 40
    )  # fmt: skip
    assert load_snapshots(build / "snapshots.npz").n_runs == 40
    journal = (build / JOURNAL).read_bytes()

    done = surrogates.build(config)
    assert done.complete
    assert "runs_only" not in json.loads((build / "summary.json").read_text())
    assert (build / JOURNAL).read_bytes() == journal  # no run made again
    other = tmp_path / "other"
    cases.write_case(other, name="hm")
    _same_model(build, surrogates.build(cases.write_build(other, "test_chosen_affine")).path)
    again = surrogates.build(config, runs_only=True)  # complete: returned as it is
    assert again.complete


def test_runs_only_is_refused_where_nothing_is_simulated(tmp_path: Path) -> None:
    cases.write_case(tmp_path, name="hm")
    config = cases.write_build(tmp_path, "test_chosen_affine")
    bank = surrogates.build(config, runs_only=True).path
    chosen = _chosen(config, bank, _roles(bank))
    with pytest.raises(ConfigError, match="plan 'snapshots' makes no runs"):
        surrogates.build(chosen, runs_only=True)
    assert not (tmp_path / "runs" / "chosen" / "snapshots.npz").exists()


# ------------------------------------------------------------------------- the plan itself


def test_the_same_runs_give_the_same_model_bit_for_bit(tmp_path: Path) -> None:
    """Against the build that made the runs; no simulator run, and a resume changes nothing."""
    cases.write_case(tmp_path, name="hm")
    config = cases.write_build(tmp_path, "test_chosen_affine")
    bank = surrogates.build(config).path
    chosen = _chosen(config, bank, _roles(bank))
    plan = surrogates.plan_build(surrogates.load_surrogate_config(chosen))
    assert (plan.plan, plan.simulator_runs, plan.training, plan.held_out) == (
        "snapshots", 0, 30, 10
    )  # fmt: skip

    result = surrogates.build(chosen)

    assert result.complete
    assert result.summary.simulator_runs == 0
    _same_model(bank, result.path)
    assert load_snapshots(result.path / "snapshots.npz").run_ids == (
        load_snapshots(bank / "snapshots.npz").run_ids
    )
    files = {p: p.read_bytes() for p in (result.path / "model").iterdir()}
    assert surrogates.build(chosen).complete
    assert all(p.read_bytes() == b for p, b in files.items())
    assert surrogates.resume_build(result.path).complete


def test_a_subset_is_taken_in_its_own_order_and_is_the_builds_identity(tmp_path: Path) -> None:
    """Exactly the runs named, in their order. The fingerprint is the file's content and the
    ids, not the paths: a moved copy is the same build, another choice is not."""
    cases.write_case(tmp_path, name="hm")
    config = cases.write_build(tmp_path, "test_chosen_affine")
    bank = surrogates.build(config, runs_only=True).path
    runs = {"training": [39, 3, 17, 5, 21, 8, 30, 12], "held_out": [2, 11]}
    result = surrogates.build(_chosen(config, bank, runs))
    made, whole = (load_snapshots(p / "snapshots.npz") for p in (result.path, bank))
    assert made.run_ids == (2, 11, 39, 3, 17, 5, 21, 8, 30, 12)
    at = [whole.run_ids.index(i) for i in made.run_ids]
    np.testing.assert_array_equal(made.inputs["x"], whole.inputs["x"][:, at])
    np.testing.assert_array_equal(made.outputs, whole.outputs[:, at])

    moved = tmp_path / "moved"
    shutil.copytree(bank, moved)
    (tmp_path / "runs.json").write_text(json.dumps(runs))
    text = (tmp_path / "chosen.toml").read_text()
    (tmp_path / "chosen.toml").write_text(
        text.replace(str(bank), str(moved)).replace("chosen.json", "runs.json")
    )
    assert surrogates.build(tmp_path / "chosen.toml").summary.identity == result.summary.identity
    runs["training"][0] = 38
    (tmp_path / "runs.json").write_text(json.dumps(runs))
    with pytest.raises(ConfigError, match="of other runs"):
        surrogates.build(tmp_path / "chosen.toml")


def test_a_subset_of_the_keys_is_read_at_their_rows(tmp_path: Path) -> None:
    """The case's keys in its order, not the file's."""
    cases.write_case(tmp_path, name="hm")
    config = cases.write_build(tmp_path, "test_chosen_affine")
    bank = surrogates.build(config).path
    rows = (tmp_path / "observations.csv").read_text().splitlines()
    (tmp_path / "fewer.csv").write_text("\n".join([rows[0], rows[6], rows[2]]) + "\n")
    text = (tmp_path / "hm.toml").read_text()
    (tmp_path / "fewer.toml").write_text(text.replace('"observations.csv"', '"fewer.csv"'))
    chosen = _chosen(config, bank, _roles(bank))
    chosen.write_text(chosen.read_text().replace('"hm.toml"', '"fewer.toml"'))
    made = load_snapshots(surrogates.build(chosen).path / "snapshots.npz")
    whole = load_snapshots(bank / "snapshots.npz")
    assert len(made.keys) == 2
    np.testing.assert_array_equal(
        made.outputs, whole.outputs[[whole.keys.index(k) for k in made.keys]]
    )


def test_history_matching_takes_the_model(tmp_path: Path) -> None:
    """An ordinary model file: the posterior is that with the bank's own model."""
    cases.write_case(tmp_path, name="hm")
    config = cases.write_build(tmp_path, "test_chosen_affine")
    bank = surrogates.build(config).path
    built = surrogates.build(_chosen(config, bank, _roles(bank))).path
    posteriors = []
    for name, build in (("one", bank), ("two", built)):
        model = build / "model" / "surrogate.json"
        section = f'[surrogate]\nmodel_file = "{model}"\ncheck_members = 4'
        case = cases.write_case(tmp_path, name=name, surrogate=section)
        posteriors.append(composition.start(case).posterior)
    np.testing.assert_array_equal(posteriors[0], posteriors[1])


def test_an_optimizations_controls_bank_serves_its_builds(tmp_path: Path) -> None:
    """The same model, with the controls' range its checks draw within."""
    optimization._case(tmp_path, "case")
    model = optimization._build(tmp_path)
    bank = model.parent.parent
    built = surrogates.build(_chosen(tmp_path / "build.toml", bank, _roles(bank))).path
    _same_model(bank, built)
    boxes = [json.loads((b / "model" / "surrogate.json").read_text())["control_box"]
             for b in (bank, built)]  # fmt: skip
    assert boxes[0] == boxes[1]
    case = optimization._case(
        tmp_path, "opt", maxiter=2,
        extra=optimization._with_surrogate(built / "model" / "surrogate.json"),
    )  # fmt: skip
    from apex.services import optimization as services

    result = services.optimize(case)
    assert (result.run_dir / "result.json").is_file()


# ------------------------------------------------------- parameterizations, fields, coarse


def test_a_parameterized_cases_runs_are_its_inputs(tmp_path: Path) -> None:
    """The file holds what the simulator received, so nothing is mapped a second time."""
    importlib.import_module("tests.workflows.toy_parameterization")
    case = cases.write_case(tmp_path, name="hm")
    case.write_text(case.read_text().replace('variables = ["x"]', 'variables = ["y"]') + """
[[parameterizations]]
name = "test_affine"
options = { scale = 2.0, shift = 1.0 }
""")  # fmt: skip
    config = cases.write_build(tmp_path, "test_chosen_affine")
    bank = surrogates.build(config).path
    built = surrogates.build(_chosen(config, bank, _roles(bank))).path
    _same_model(bank, built)
    made = load_snapshots(built / "snapshots.npz")
    assert list(made.inputs) == ["y"]
    check = surrogates.check_surrogate(built / "model" / "surrogate.json", case, runs=4, seed=9)
    assert check.summary.passed, check.summary.notes


def test_state_fields_are_taken_at_the_cases_times(tmp_path: Path) -> None:
    workflow._field_case(tmp_path)
    config = workflow.write_build(tmp_path, name="fields")
    config.write_text(
        config.read_text()
        .replace('"test_affine_build"', '"test_affine_fields"')
        .replace('config_file = "case.toml"', f'config_file = "case.toml"\n{workflow.FIELDS}')
    )
    bank = surrogates.build(config).path
    chosen = _chosen(config, bank, _roles(bank))
    _same_model(bank, surrogates.build(chosen).path)
    later = chosen.with_name("later.toml")
    later.write_text(chosen.read_text().replace('field_times = ["1", "2"]', 'field_times = ["2"]')
                     .replace('name = "chosen"', 'name = "later"'))  # fmt: skip
    made, whole = (load_snapshots(p / "snapshots.npz")
                   for p in (surrogates.build(later).path, bank))  # fmt: skip
    np.testing.assert_array_equal(made.fields["PRESSURE"], whole.fields["PRESSURE"][:, 1:])
    # A file without the fields: named.
    plain = surrogates.build(workflow.write_build(tmp_path, name="plain")).path
    chosen.write_text(chosen.read_text().replace(str(bank), str(plain)))
    with pytest.raises(ConfigError, match=r"lacks the fields \['PRESSURE'\]"):
        surrogates.plan_build(surrogates.load_surrogate_config(chosen))


def test_coarse_outputs_and_coarse_only_runs(tmp_path: Path) -> None:
    """A correction is the same model; coarse-only runs are taken by their positions."""
    cases.write_case(tmp_path, name="hm")
    coarse = cases.write_coarse(tmp_path)
    config = cases.write_build(tmp_path, "test_chosen_coarse", name="cor", extra=coarse)
    bank = surrogates.build(config).path
    chosen = _chosen(config, bank, _roles(bank))
    assert surrogates.plan_build(surrogates.load_surrogate_config(chosen)).simulator_runs == 0
    _same_model(bank, surrogates.build(chosen).path)

    config = cases.write_build(tmp_path, "test_chosen_pretrained", name="pre", extra=coarse)
    config.write_text(config.read_text().replace("held_out = 10", "held_out = 10\ncoarse_only = 6"))
    bank = surrogates.build(config).path
    runs = {**_roles(bank), "coarse_only": [4, 0, 5]}
    chosen = _chosen(config, bank, runs, "pre3", coarse_only=3)
    assert "3 of them on the coarse stack only" in "\n".join(surrogate_plan_lines(_plan(chosen)))
    result = surrogates.build(chosen)
    made, whole = (load_snapshots(p / "snapshots.npz") for p in (result.path, bank))
    assert made.coarse_only_outputs is not None
    assert whole.coarse_only_outputs is not None
    np.testing.assert_array_equal(made.coarse_only_outputs, whole.coarse_only_outputs[:, [4, 0, 5]])
    assert result.summary.coarse_only_runs == 3
    with pytest.raises(ConfigError, match=r"none at the positions \[6\]"):
        surrogates.build(_chosen(config, bank, {**runs, "coarse_only": [6]}, "pre1", coarse_only=1))


def test_calibration_runs_are_named_never_drawn(tmp_path: Path) -> None:
    """From the file's own calibration runs or its others; none without a list."""
    workflow.write_case(tmp_path)
    config = calibrated._build(tmp_path, "cal", laplace=True)
    config.write_text(config.read_text().replace("held_out = 5", "held_out = 5\ncalibration = 4"))
    bank = surrogates.build(config).path
    whole = load_snapshots(bank / "snapshots.npz")
    roles = _roles(bank)
    own = list(whole.calibration_ids)
    _same_model(bank, surrogates.build(
        _chosen(config, bank, {**roles, "calibration": own}, "same")).path)  # fmt: skip
    moved = {"training": roles["training"][2:], "held_out": roles["held_out"],
             "calibration": [own[1], *roles["training"][:2]]}  # fmt: skip
    result = surrogates.build(_chosen(config, bank, moved, "moved"))
    made = load_snapshots(result.path / "snapshots.npz")
    assert made.calibration_ids == tuple(moved["calibration"])
    assert made.calibration_outputs is not None
    assert whole.calibration_outputs is not None
    np.testing.assert_array_equal(made.calibration_outputs[:, 0], whole.calibration_outputs[:, 1])
    np.testing.assert_array_equal(
        made.calibration_outputs[:, 1], whole.outputs[:, whole.run_ids.index(roles["training"][0])]
    )
    assert result.summary.calibration_runs == 3
    none = surrogates.build(_chosen(config, bank, roles, "none"))
    assert none.summary.calibration_runs == 0
    plain = _chosen(config, bank, {**roles, "calibration": own}, "plain")
    plain.write_text(plain.read_text().replace('uncertainty = "laplace"', 'uncertainty = "none"'))
    with pytest.raises(ConfigError, match="does not calibrate a spread"):
        surrogates.build(plain)


def test_folds_train_on_every_named_run(tmp_path: Path) -> None:
    cases.write_case(tmp_path, name="hm")
    config = cases.write_build(tmp_path, "test_chosen_affine")
    bank = surrogates.build(config, runs_only=True).path
    chosen = _chosen(config, bank, {"training": list(range(20))}, validation="folds", folds=4)
    result = surrogates.build(chosen)
    assert result.summary.passed
    assert (result.summary.training_runs, result.summary.held_out_runs) == (20, 0)


# -------------------------------------------------------------------------------- refusals


@pytest.mark.parametrize(
    ("runs", "match"),
    [
        ({"training": [1, 2, 99], "held_out": [3]}, r"holds no training runs \[99\]"),
        ({"training": [1, 2, 4], "held_out": [77]}, r"holds no held_out runs \[77\]"),
        ({"training": [1, 2, 2], "held_out": [3]}, r"name runs \[2\] more than once"),
        ({"training": [1, 2, 3], "held_out": [3]}, r"name runs \[3\] more than once"),
        ({"training": [1, 2], "held_out": [3]}, "training = 3, but runs_file .* names 2"),
        ({"training": [1, 2, 4], "held_out": [3, 5]}, "held_out = 1, but runs_file .* names 2"),
        ({"training": [1, 2, 4], "held_out": [3], "test": [5]}, "test"),
        ({"training": [1, 2, 4.0], "held_out": [3]}, "training"),
        ({"training": [1, 2, True], "held_out": [3]}, "training"),
        ({"training": [1, 2, -1], "held_out": [3]}, "training"),
    ],
)
def test_runs_that_cannot_be_used_are_refused(
    tmp_path: Path, runs: dict[str, list[object]], match: str
) -> None:
    """Named, never replaced; ``apex validate`` says so too."""
    cases.write_case(tmp_path, name="hm")
    config = cases.write_build(tmp_path, "test_chosen_affine")
    bank = surrogates.build(config, runs_only=True).path
    chosen = _chosen(config, bank, runs, training=3, held_out=1)
    with pytest.raises(ConfigError, match=match):
        surrogates.plan_build(surrogates.load_surrogate_config(chosen))
    with pytest.raises(ConfigError, match=match):
        surrogates.build(chosen)


def test_a_failed_run_and_equal_runs_are_refused(tmp_path: Path) -> None:
    cases.write_case(tmp_path, name="hm")
    config = cases.write_build(tmp_path, "test_chosen_affine")
    bank = surrogates.build(config, runs_only=True).path
    whole = load_snapshots(bank / "snapshots.npz")
    import dataclasses

    x = whole.inputs["x"].copy()
    x[:, 5] = x[:, 0]
    keep = list(range(39))
    changed = dataclasses.replace(whole.columns(keep), failed=(whole.run_ids[39],))
    directory = SurrogateDirectory(tmp_path / "edited")
    directory.path.mkdir()
    directory.save_snapshots(dataclasses.replace(changed, inputs={"x": x[:, keep]}))
    failed, first, twin = whole.run_ids[39], whole.run_ids[0], whole.run_ids[5]
    others = [i for i in whole.run_ids[:20] if i not in (first, twin)][:5]
    lost = {"training": [*others, failed], "held_out": [first]}
    same = {"training": [*others, twin], "held_out": [first]}
    for use in (surrogates.build, _plan):
        with pytest.raises(ConfigError, match=rf"training runs \[{failed}\] failed"):
            use(_chosen(config, directory.path, lost))
        with pytest.raises(ConfigError, match=f"held-out run {first} has the inputs of train"):
            use(_chosen(config, directory.path, same))
    # A refused list leaves the folder free for a corrected one.
    runs = {"training": others, "held_out": [first]}
    assert surrogates.build(_chosen(config, directory.path, runs)).complete


def test_a_plan_reads_no_results(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A service validates files that may be large: their header and inputs are enough."""
    cases.write_case(tmp_path, name="hm")
    config = cases.write_build(tmp_path, "test_chosen_affine")
    bank = surrogates.build(config, runs_only=True).path
    chosen = _chosen(config, bank, _roles(bank))

    def refuse(path: Path) -> None:
        raise AssertionError("the whole file was read")

    monkeypatch.setattr("apex.services.chosen_runs.load_snapshots", refuse)
    plan = _plan(chosen)
    assert plan.simulator_runs == 0
    with pytest.raises(AssertionError, match="whole file"):
        surrogates.build(chosen)


def test_a_files_header_says_what_its_content_does(tmp_path: Path) -> None:
    """With state fields, fit-only keys, coarse-only and calibration runs."""
    layout = StateLayout([StateVariable("x", 3, -1.0, 1.0), StateVariable("y", 2, 0.0, 1.0)])
    rng = np.random.default_rng(0)
    key = DataKey("1", "A")
    whole = SnapshotSet(
        layout=layout, inputs={"x": rng.random((3, 4)), "y": rng.random((2, 4))},
        keys=(key, DataKey("1", "B", 2)), outputs=rng.random((2, 4)), run_ids=(4, 0, 7, 2),
        failed=(1,), provenance=SnapshotProvenance(simulator="linear"),
        fields={"SGAS": rng.random((6, 2, 4))}, field_times=("2020-01-01", "2021-01-01"),
        coarse_outputs=rng.random((2, 4)), coarse_only_outputs=rng.random((2, 5)),
        coarse_only_inputs={"x": rng.random((3, 5)), "y": rng.random((2, 5))},
        fit_only_keys=(DataKey("2", "A"),), fit_only_outputs=rng.random((1, 4)),
        calibration_inputs={"x": rng.random((3, 2)), "y": rng.random((2, 2))},
        calibration_outputs=rng.random((2, 2)), calibration_ids=(8, 9),
    )  # fmt: skip
    directory = SurrogateDirectory(tmp_path / "b")
    directory.path.mkdir()
    path = directory.save_snapshots(whole)
    header = read_snapshot_header(path)
    assert header == SnapshotHeader.of(load_snapshots(path))
    assert (header.coarse_only, header.field_cells) == (5, {"SGAS": 6})
    inputs, own = read_snapshot_inputs(path, header)
    for found, expected in ((inputs, whole.inputs), (own, whole.calibration_inputs or {})):
        assert list(found) == ["x", "y"]
        for name, value in expected.items():
            np.testing.assert_array_equal(found[name], value)


def test_another_stacks_runs_and_missing_keys_are_refused(tmp_path: Path) -> None:
    cases.write_case(tmp_path, name="hm")
    config = cases.write_build(tmp_path, "test_chosen_affine")
    bank = surrogates.build(config, runs_only=True).path
    chosen = _chosen(config, bank, _roles(bank))
    with np.load(tmp_path / "forward.npz") as data:
        matrix = data["matrix"]
    np.savez(tmp_path / "forward.npz", matrix=2 * matrix)
    with pytest.raises(ConfigError, match=r"another simulator stack .*options_digest"):
        surrogates.build(chosen)
    with pytest.raises(ConfigError, match=r"another simulator stack .*options_digest"):
        _plan(chosen)
    np.savez(tmp_path / "forward.npz", matrix=matrix)
    rows = (tmp_path / "observations.csv").read_text().replace("\n1,", "\n9,", 1)
    (tmp_path / "observations.csv").write_text(rows)
    with pytest.raises(ConfigError, match=r"lacks 1 of the case's keys"):
        surrogates.build(chosen)


@pytest.mark.parametrize(
    ("design", "match"),
    [
        ('plan = "snapshots"\nsnapshots_file = "a.npz"', "needs runs_file"),
        ('plan = "snapshots"\nruns_file = "a.json"', "needs snapshots_file"),
        ('plan = "prior"\nruns_file = "a.json"', "runs_file is for plan = 'snapshots'"),
    ],
)
def test_the_files_go_with_the_plan(tmp_path: Path, design: str, match: str) -> None:
    cases.write_case(tmp_path, name="hm")
    config = cases.write_build(tmp_path, "test_chosen_affine")
    head = config.read_text().partition("[design]")[0]
    config.write_text(f"{head}[design]\n{design}\ntraining = 4\nheld_out = 2\n")
    with pytest.raises(ConfigError, match=match):
        surrogates.load_surrogate_config(config)


# ------------------------------------------------------------- the review of 2026-12-16


def test_a_damaged_file_is_refused_by_name(tmp_path: Path) -> None:
    """Cut short, empty, an ``.npy`` or no archive: a named refusal, not a traceback."""
    cases.write_case(tmp_path, name="hm")
    config = cases.write_build(tmp_path, "test_chosen_affine")
    bank = surrogates.build(config, runs_only=True).path
    chosen = _chosen(config, bank, _roles(bank))
    path = bank / "snapshots.npz"
    whole = path.read_bytes()
    np.save(tmp_path / "one.npy", np.zeros(3))
    for content in (whole[: len(whole) // 2], b"", (tmp_path / "one.npy").read_bytes(), b"text"):
        path.write_bytes(content)
        with pytest.raises(ConfigError, match="cannot read the snapshots"):
            surrogates.plan_build(surrogates.load_surrogate_config(chosen))
        with pytest.raises(ConfigError, match="cannot read the snapshots"):
            load_snapshots(path)
    result = CliRunner().invoke(app, ["surrogate", "build", str(chosen), "--no-progress"])
    assert result.exit_code == 1
    assert "cannot read the snapshots" in result.output


def test_a_longer_list_is_another_build(tmp_path: Path) -> None:
    cases.write_case(tmp_path, name="hm")
    config = cases.write_build(tmp_path, "test_chosen_affine")
    bank = surrogates.build(config, runs_only=True).path
    runs = {"training": list(range(10, 20)), "held_out": [0, 1]}
    surrogates.build(_chosen(config, bank, runs))
    runs["training"].append(20)
    with pytest.raises(ConfigError, match="of other runs"):
        surrogates.build(_chosen(config, bank, runs))


def test_runs_only_never_takes_a_fitted_models_summary(tmp_path: Path) -> None:
    """The gate changed, so the build is to be fitted again; --runs-only has nothing to do."""
    cases.write_case(tmp_path, name="hm")
    config = cases.write_build(tmp_path, "test_chosen_affine")
    done = surrogates.build(config)
    config.write_text(config.read_text() + "\n[gate]\nsigma_ratio = 0.9\n")
    before = (done.path / "summary.json").read_bytes()
    with pytest.raises(ConfigError, match="holds a fitted model"):
        surrogates.build(config, runs_only=True)
    assert (done.path / "summary.json").read_bytes() == before


@pytest.mark.parametrize("change", ["calibration", "training"])
def test_runs_only_leaves_a_fitted_model_whose_runs_would_grow(tmp_path: Path, change: str) -> None:
    """More calibration runs, or a longer ensemble's training runs: both grow in the folder."""
    workflow.write_case(tmp_path)
    np.savez(tmp_path / "stored.npz", x=np.random.default_rng(4).uniform(-2, 2, (3, 40)))
    design = 'plan = "file"\nensemble_file = "stored.npz"\ntraining = 20\nheld_out = 5'
    config = calibrated._build(tmp_path, "grown", laplace=True, design=design + "\ncalibration = 0")
    done = surrogates.build(config)
    files = {p: p.read_bytes() for p in done.path.glob("*.*") if p.suffix in (".json", ".npz")}
    old, new = {"calibration": ("calibration = 0", "calibration = 4"),
                "training": ("training = 20", "training = 24")}[change]  # fmt: skip
    config.write_text(config.read_text().replace(old, new))
    with pytest.raises(ConfigError, match="holds a fitted model"):
        surrogates.build(config, runs_only=True)
    assert all(p.read_bytes() == content for p, content in files.items())


def test_a_capped_runs_only_build_is_continued_as_one(tmp_path: Path) -> None:
    cases.write_case(tmp_path, name="hm")
    config = cases.write_build(tmp_path, "test_chosen_affine")
    line = ["surrogate", "build", str(config), "--runs-only", "--max-runs", "5", "--no-progress"]
    shown = " ".join(CliRunner().invoke(app, line).output.split())
    assert "35 run(s) to go" in shown
    assert shown.endswith("--runs-only`")


@pytest.mark.parametrize("plan", ["test_farthest", "prior"])
def test_designs_that_cannot_be_runs_only_or_chosen(tmp_path: Path, plan: str) -> None:
    """An adaptive plan fits as it goes; a plugin of gradients needs them from its runs."""
    if plan == "test_farthest":
        from apex.core.plugins import surrogate_designs

        workflow.write_case(tmp_path)
        config = workflow.write_build(
            tmp_path, design='plan = "test_farthest"\ntraining = 8\nheld_out = 4'
        )
        surrogate_designs.register("test_farthest")(workflow._FarthestFirst)
        try:
            with pytest.raises(ConfigError, match="--runs-only: the plan 'test_farthest' chooses"):
                surrogates.build(config, runs_only=True)
        finally:
            surrogate_designs.remove("test_farthest")
        return
    workflow.write_case(tmp_path)
    bank = surrogates.build(workflow.write_build(tmp_path, name="bank"), runs_only=True).path
    chosen = _chosen(graded._build(tmp_path), bank, _roles(bank))
    with pytest.raises(ConfigError, match="gradients"):
        surrogates.build(chosen)


def test_an_optimization_with_parameterizations_reads_its_controls(tmp_path: Path) -> None:
    """Their range is the bank's own, in the optimizer's units; without its design, refused."""
    simulators.register("test_toy_reservoir")(simulated.ToyReservoir)
    try:
        simulated._scaled_config(tmp_path, "case")
        model = optimization._build(tmp_path)
        bank = model.parent.parent
        chosen = _chosen(tmp_path / "build.toml", bank, _roles(bank))
        built = surrogates.build(chosen).path
        _same_model(bank, built)
        boxes = [json.loads((b / "model" / "surrogate.json").read_text())["control_box"]
                 for b in (bank, built)]  # fmt: skip
        assert boxes[0] == boxes[1]
        assert list(boxes[0]) == ["u"]
        # Not from a build that took its own runs from a file: its controls are not there.
        second = _chosen(tmp_path / "build.toml", built, _roles(built), "second")
        with pytest.raises(ConfigError, match="name the file of the build that made the runs"):
            _plan(second)
        moved = tmp_path / "moved"
        moved.mkdir()
        shutil.copyfile(bank / "snapshots.npz", moved / "snapshots.npz")
        alone = _chosen(tmp_path / "build.toml", moved, _roles(bank), "alone")
        with pytest.raises(ConfigError, match=r"design\.npz of the build that made the runs"):
            surrogates.build(alone)
        with pytest.raises(ConfigError, match=r"design\.npz of the build that made the runs"):
            _plan(alone)
        (moved / "design.npz").write_bytes((bank / "design.npz").read_bytes()[:200])
        with pytest.raises(ConfigError, match="cannot read the design"):
            surrogates.build(alone)
    finally:
        simulators.remove("test_toy_reservoir")


def test_fit_only_keys_come_from_the_files_own_or_its_keys(tmp_path: Path) -> None:
    cases.write_case(tmp_path, name="hm")
    config = cases.write_build(tmp_path, "test_chosen_affine")
    whole = surrogates.build(config, runs_only=True).path
    rows = (tmp_path / "observations.csv").read_text().splitlines()
    (tmp_path / "fewer.csv").write_text("\n".join(rows[:3]) + "\n")
    text = (tmp_path / "hm.toml").read_text()
    (tmp_path / "fewer.toml").write_text(text.replace('"observations.csv"', '"fewer.csv"'))
    time, vector = rows[-1].split(",")[:2]
    extra = f'[case.fit_only]\nvectors = ["{vector}"]\ntimes = ["{time}"]\n\n[design]'
    short = config.with_name("short.toml")
    text = config.read_text().replace('"hm.toml"', '"fewer.toml"')
    short.write_text(text.replace('name = "lin"', 'name = "short"').replace("[design]", extra))
    own = surrogates.build(short, runs_only=True).path
    expected = load_snapshots(own / "snapshots.npz").fit_only_outputs
    assert expected is not None
    for name, bank in (("own", own), ("promoted", whole)):
        made = load_snapshots(
            surrogates.build(_chosen(short, bank, _roles(bank), name)).path / "snapshots.npz"
        )
        np.testing.assert_array_equal(made.fit_only_outputs, expected)
        assert len(made.keys) == 2
    (tmp_path / "bare.toml").write_text(short.read_text().replace(extra, "[design]")
                                        .replace('name = "short"', 'name = "bare"'))  # fmt: skip
    bare = surrogates.build(tmp_path / "bare.toml", runs_only=True).path
    with pytest.raises(ConfigError, match="lacks 1 of the case's fit-only keys"):
        surrogates.build(_chosen(short, bare, _roles(bare), "missing"))


def test_a_bank_without_coarse_runs_and_a_repeated_calibration_run(tmp_path: Path) -> None:
    cases.write_case(tmp_path, name="hm")
    bank = surrogates.build(cases.write_build(tmp_path, "test_chosen_affine"), runs_only=True).path
    coarse = cases.write_coarse(tmp_path)
    config = cases.write_build(tmp_path, "test_chosen_coarse", name="cor", extra=coarse)
    with pytest.raises(ConfigError, match="coarse"):
        surrogates.build(_chosen(config, bank, _roles(bank), "fine"))

    import dataclasses

    folder = tmp_path / "cal"
    workflow.write_case(folder)
    config = calibrated._build(folder, "cal", laplace=True)
    bank = surrogates.build(config, runs_only=True).path
    whole = load_snapshots(bank / "snapshots.npz")
    x = whole.inputs["x"].copy()
    x[:, 9] = x[:, 0]
    edited = SurrogateDirectory(tmp_path / "edited")
    edited.path.mkdir()
    edited.save_snapshots(dataclasses.replace(whole, inputs={"x": x}))
    ids = whole.run_ids
    runs = {"training": ids[10:20], "held_out": ids[:1], "calibration": ids[9:10]}
    with pytest.raises(ConfigError, match="has the inputs of calibration run"):
        surrogates.build(_chosen(config, edited.path, runs, "twins"))


def test_the_cell_graph_goes_with_the_runs(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Copied whole for a plugin that takes it; said when the runs have none."""

    class _Graphed(cases.Affine):  # type: ignore[misc,name-defined]
        uses_connectivity = True

    surrogate_models.register("test_graphed")(_Graphed)
    try:
        cases.write_case(tmp_path, name="hm")
        config = cases.write_build(tmp_path, "test_chosen_affine")
        bank = surrogates.build(config, runs_only=True).path
        config.write_text(config.read_text().replace("test_chosen_affine", "test_graphed"))
        loaded = surrogates.load_surrogate_config(_chosen(config, bank, _roles(bank)))
        assert loaded.surrogate.output_dir is not None
        directory = SurrogateDirectory(loaded.surrogate.output_dir)
        directory.path.mkdir(parents=True)
        surrogates._copy_connectivity(loaded, directory)
        assert "no cell graph" in caplog.text
        (bank / "fields_connectivity.npz").write_bytes(b"graph")
        surrogates._copy_connectivity(loaded, directory)
        assert (directory.path / "fields_connectivity.npz").read_bytes() == b"graph"
        # Another graph is another fit, and is copied; one that is gone leaves the copy's.
        before = surrogates._fit_fingerprint(loaded)
        (bank / "fields_connectivity.npz").write_bytes(b"other")
        changed = surrogates._fit_fingerprint(loaded)
        assert changed != before
        surrogates._copy_connectivity(loaded, directory)
        assert (directory.path / "fields_connectivity.npz").read_bytes() == b"other"
        (bank / "fields_connectivity.npz").unlink()
        assert surrogates._fit_fingerprint(loaded) == changed
        assert not list(directory.path.glob(".*tmp"))
    finally:
        surrogate_models.remove("test_graphed")


@pytest.mark.parametrize("folds", [True, False])
def test_another_cell_graph_fits_the_model_and_its_folds_again(
    tmp_path: Path, folds: bool, caplog: pytest.LogCaptureFixture
) -> None:
    """The gate is of the graph the model was fitted on; a finished build needs no plugin."""
    fits: list[int] = []

    class _Graphed(cases.Affine):  # type: ignore[misc,name-defined]
        uses_connectivity = True
        n_pairs = 0

        def use_connectivity(self, mesh: object, graph: Any) -> None:  # noqa: ANN401
            self.n_pairs = len(graph.pairs)

        def fit(self, snapshots: SnapshotSet, rng: np.random.Generator) -> None:
            fits.append(self.n_pairs)
            super().fit(snapshots, rng)

    def graph(path: Path, n_cells: int) -> None:
        mesh = CaseMesh(
            cells=n_cells,
            centres=np.arange(3.0 * n_cells).reshape(n_cells, 3),
            volumes=np.ones(n_cells),
        )
        pairs = np.stack([np.arange(n_cells - 1), np.arange(1, n_cells)], axis=1)
        np.savez(path, **cell_graph_arrays(mesh, CellGraph(n_cells, pairs)))  # type: ignore[arg-type]

    surrogate_models.register("test_graphed")(_Graphed)
    try:
        cases.write_case(tmp_path, name="hm")
        config = cases.write_build(tmp_path, "test_chosen_affine")
        bank = surrogates.build(config, runs_only=True).path
        config.write_text(config.read_text().replace("test_chosen_affine", "test_graphed"))
        chosen = (
            _chosen(config, bank, {"training": list(range(20))}, validation="folds", folds=3)
            if folds
            else _chosen(config, bank, _roles(bank))
        )
        beside = bank / "fields_connectivity.npz"
        graph(beside, 4)
        each = 4 if folds else 1
        assert surrogates.build(chosen).complete
        assert fits == [3] * each
        surrogates.build(chosen)
        assert len(fits) == each  # unchanged: nothing is fitted
        graph(beside, 6)
        surrogates.build(chosen)
        assert fits == [3] * each + [5] * each
        # The build's own copy stands in for a graph that is gone, without a warning.
        beside.unlink()
        chosen_path = SurrogateDirectory(_output(chosen)).path
        kept = chosen_path / beside.name
        beside_bytes = kept.read_bytes()
        summary = chosen_path / "model" / "surrogate.json"
        summary.unlink()  # so that the build is fitted again, on its own copy
        caplog.clear()
        with caplog.at_level("INFO"):
            surrogates.build(chosen)
        assert fits == [3] * each + [5] * (each + 1)  # the folds are saved, the model is not
        assert "the build's own copy is used" in caplog.text
        assert "keeps to its own geometry" not in caplog.text
        beside.write_bytes(beside_bytes)
    finally:
        surrogate_models.remove("test_graphed")
    made = len(fits)
    assert surrogates.build(chosen).complete  # the graph beside the file, unchanged
    beside.unlink()
    assert surrogates.build(chosen).complete  # and the build's own copy
    assert len(fits) == made
    beside.mkdir()  # there, but not readable as a file: refused, whatever the copy says
    with pytest.raises(ConfigError, match="cannot read the cell graph"):
        surrogates.build(chosen)


def test_copying_the_cell_graph_refuses_a_path_that_is_not_a_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A folder where the graph belongs is refused, never taken for a graph that is gone."""
    from types import SimpleNamespace

    monkeypatch.setattr(surrogates, "_wants_connectivity", lambda model, options: True)
    bank, build = tmp_path / "bank", tmp_path / "build"
    (bank / "fields_connectivity.npz").mkdir(parents=True)
    build.mkdir()
    (build / "fields_connectivity.npz").write_bytes(b"the build's copy")
    config = SimpleNamespace(
        design=SimpleNamespace(snapshots_file=bank / "snapshots.json"),
        surrogate=SimpleNamespace(model="any", options={}),
    )
    with caplog.at_level("INFO"), pytest.raises(ConfigError, match="not a file"):
        surrogates._copy_connectivity(config, SurrogateDirectory(build))  # type: ignore[arg-type]
    assert "the build's own copy is used" not in caplog.text


def test_a_history_matching_refit_starts_from_the_chosen_runs(tmp_path: Path) -> None:
    """A run that refits adds its checks' runs to the model's own snapshots."""
    matching = _load("test_surrogate_history_matching")
    cases.write_case(tmp_path, name="hm")
    config = cases.write_build(tmp_path, "test_chosen_affine")
    bank = surrogates.build(config).path
    posteriors = []
    for label, build in (
        ("one", bank), ("two", surrogates.build(_chosen(config, bank, _roles(bank))).path)
    ):  # fmt: skip
        biased = matching._biased(build / "model" / "surrogate.json")
        section = matching._section(
            biased, check_every=1, check_members=6, on_check_failure="refit"
        )
        case = cases.write_case(tmp_path, name=label, surrogate=section)
        posteriors.append(composition.start(case).posterior)
        assert matching._named(tmp_path / "runs" / label, "surrogate_refit")
    np.testing.assert_array_equal(posteriors[0], posteriors[1])
