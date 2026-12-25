"""History matching with data computed from the states a run wrote.

A stand-in deck simulator writes each member's ``swat`` as the restart's SWAT at one date, so
a ``group_sum`` datum is a known linear map of the state and every forecast has an exact value.
"""

import dataclasses
import datetime as dt
import json
import pickle
import shutil
import tomllib
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar, Self, cast

import numpy as np
import pytest
from numpy.typing import NDArray
from pydantic import ValidationError

from apex.algorithms.surrogates.gate import gate as gate_runs
from apex.core.errors import ConfigError, SimulationError
from apex.core.plugins import case_state_readers, simulators, surrogate_models
from apex.core.simulation import MemberInput
from apex.core.surrogates import SurrogateInputs, SurrogateModel, SurrogateParts
from apex.domain.config import HistoryMatchConfig
from apex.domain.observations import DataKey
from apex.domain.surrogate import (
    CoarseSection,
    DatatypeGate,
    GateResult,
    GateTolerances,
    SnapshotSet,
    SurrogateCheckSummary,
    TrainingDomain,
)
from apex.execution.local import SerialExecutor
from apex.services import composition, identity, surrogates, validation
from apex.services.plugins import plugin_sections
from apex.services.policy import named
from apex.simulation.eclipse_files import EclipseFiles
from apex.simulation.state_fields import ACTIVITY_COMPLETE
from apex.simulation.surrogate import SurrogateSimulator
from apex.storage.surrogate_directory import (
    ACTIVE_CELLS,
    JOURNAL,
    SNAPSHOTS,
    load_snapshots,
)
from apex.workflows import history_matching
from apex.workflows import surrogate as workflow_surrogate
from apex.workflows.surrogate import DerivedData

SHAPE = (4, 3, 3)
N_CELLS = 36
DATE = "2020-07-01"
TRUTH = np.clip(0.5 + 0.3 * np.sin(np.arange(N_CELLS) / 3.0), 0.15, 0.85)
#: Later dates the simulator writes too, with what it adds to SWAT there (a test may set some).
LATER: dict[str, float] = {}
#: The deck's active cells (a test may switch some off).
ACTIVE = np.ones(N_CELLS, dtype=bool)
#: Each column's mean: the 12 columns, 3 cells each (i fastest).
WEIGHTS = np.kron(np.full((1, 3), 1 / 3), np.eye(12))

ENTRY = """
[[field_responses]]
datatype = "water_map"
operator = "group_sum"
field = "SWAT"
options = { groups_file = "groups.npz" }
"""


@pytest.fixture(autouse=True)
def _simulator(write_case: Callable[..., Path]) -> Iterator[None]:
    class Flow:
        """Writes the member's ``swat`` as SWAT; its one summary datum is the mean."""

        needs_work_dir = True

        def __init__(self, deck_template_file: str | None = None) -> None:
            pass

        def simulate(self, member: MemberInput) -> Path:
            assert member.work_dir is not None
            restarts = {
                dt.date.fromisoformat(date): {
                    "PRESSURE": 250.0,
                    "SWAT": np.asarray(member.state["swat"])[ACTIVE] + added,
                }
                for date, added in {DATE: 0.0, **LATER}.items()
            }
            return write_case(
                member.work_dir / "MODEL", SHAPE, restarts, porosity=0.25, actnum=ACTIVE
            )

        def read(self, case: Path, keys: Sequence[DataKey]) -> NDArray[np.float64]:
            assert all(k.index is None for k in keys)  # the map's keys never reach the deck
            reader = EclipseFiles(case)
            return np.full(len(keys), reader.state(reader.times()[0], ["SWAT"])["SWAT"].mean())

        def clean(self, case: Path) -> None:
            for path in case.parent.glob(f"{case.name}.*"):
                path.unlink()

        def run(self, member: MemberInput, keys: Sequence[DataKey]) -> NDArray[np.float64]:
            case = self.simulate(member)
            values = self.read(case, keys)
            self.clean(case)
            return values

    simulators.register("test_state_flow")(Flow)
    case_state_readers.add("test_state_flow", EclipseFiles)
    try:
        yield
    finally:
        simulators._factories.pop("test_state_flow")
        case_state_readers.remove("test_state_flow")


def _case(folder: Path, *, scalar: bool = True, entry: str = ENTRY, extra: str = "") -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(
        folder / "groups.npz",
        cell=np.arange(N_CELLS),
        group=np.arange(N_CELLS) % 12,
        weight=np.full(N_CELLS, 1 / 3),
    )
    np.save(folder / "map.npy", WEIGHTS @ TRUTH)
    np.savez(folder / "truth.npz", swat=TRUTH)
    (folder / "observations.csv").write_text(
        f"time,datatype,value,variance\n{DATE},SWMEAN,{float(TRUTH.mean())!r},2.5e-5\n"
    )
    path = folder / "config.toml"
    path.write_text(f"""
[run]
name = "run"
seed = 3

[[state.variables]]
name = "swat"
size = {N_CELLS}

[prior]
ensemble_size = 60
generator = {{ name = "gaussian", options = {{ mean = 0.5, std = 0.05 }} }}

[observations]
{'file = "observations.csv"' if scalar else ""}

[[observations.fields]]
time = "{DATE}"
datatype = "water_map"
file = "map.npy"
variance = 1e-4

[case]
truth_file = "truth.npz"

[simulator]
name = "test_state_flow"

[method]
name = "esmda"
strategy = "approx"
options = {{ inflation = [2.0, 2.0] }}
{entry}
{extra}
""")
    return path


def _load(path: Path) -> HistoryMatchConfig:
    return composition.load_config(path)


def _with_deck(config: HistoryMatchConfig, folder: Path, schedule: str) -> HistoryMatchConfig:
    deck = folder / "deck.mako"
    deck.write_text(f"RUNSPEC\nSTART\n 1 JAN 2020 /\nGRID\nSCHEDULE\n{schedule}\nEND\n")
    options = {"deck_template_file": str(deck)}
    simulator = config.simulator.model_copy(update={"options": options})
    return config.model_copy(update={"simulator": simulator})


@pytest.mark.parametrize("scalar", [True, False], ids=["with-scalar-data", "map-only"])
def test_a_map_is_matched_and_is_the_operator_of_the_states(tmp_path: Path, scalar: bool) -> None:
    composition.start(_case(tmp_path, scalar=scalar))
    errors = []
    for k in (0, 2):
        with np.load(tmp_path / "runs" / "run" / "checkpoints" / f"iter_{k}.npz") as saved:
            states, predicted = saved["state"], saved["predicted"]
        # Restarts hold 32-bit floats.
        expected = WEIGHTS @ states
        np.testing.assert_allclose(predicted[1 if scalar else 0 :], expected, rtol=0, atol=2e-7)
        errors.append(np.abs(expected.mean(axis=1) - WEIGHTS @ TRUTH).mean())
    prior, posterior = errors
    assert posterior < 0.2 * prior


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        (ENTRY + ENTRY, "repeat the datatypes"),
        (ENTRY.replace("water_map", "other"), "no .*observations.fields.* observes"),
        (ENTRY.replace("{ groups", '{ field = "SGAS", groups'), "give field beside operator"),
    ],
)
def test_a_section_that_cannot_mean_anything_is_refused(
    tmp_path: Path, entry: str, message: str
) -> None:
    raw = tomllib.loads(_case(tmp_path, entry=entry).read_text())
    with pytest.raises(ValidationError, match=message):
        HistoryMatchConfig.model_validate(raw)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (("group_sum", "no_such"), "no_such"),
        (("groups_file", "unknown"), "water_map: invalid options"),
        (("groups.npz", "absent.npz"), "absent.npz"),
    ],
)
def test_an_operator_that_cannot_be_built_is_refused(
    tmp_path: Path, change: tuple[str, str], message: str
) -> None:
    config = _load(_case(tmp_path, entry=ENTRY.replace(*change)))
    with pytest.raises(ConfigError, match=message):
        composition.build_field_responses(config)


def test_a_map_observed_in_part_is_refused(tmp_path: Path) -> None:
    path = _case(tmp_path)
    np.save(tmp_path / "map.npy", (WEIGHTS @ TRUTH)[:-1])
    with pytest.raises(ConfigError, match=r"\[\[field_responses\]\] cannot forecast.*0 to 11"):
        composition.forecast_stack(_load(path))


def test_a_simulator_whose_states_cannot_be_read_is_refused(tmp_path: Path) -> None:
    config = _load(_case(tmp_path))
    other = config.simulator.model_copy(update={"name": "linear"})
    with pytest.raises(ConfigError, match="no case-state reader"):
        composition.build_field_responses(config.model_copy(update={"simulator": other}))


def test_the_adjoint_update_and_fidelity_levels_are_refused(tmp_path: Path) -> None:
    config = _load(_case(tmp_path))

    def method(**options: object) -> HistoryMatchConfig:
        changed = config.method.model_copy(update={"options": options})
        return config.model_copy(update={"method": changed})

    with pytest.raises(ConfigError, match="adjoint"):
        composition.build_field_responses(method(sensitivities=True))
    with pytest.raises(ConfigError, match="fidelity levels"):
        composition.build_field_responses(method(levels=[]))


def test_the_decks_restarts_at_the_observed_times_are_checked(tmp_path: Path) -> None:
    config = _load(_case(tmp_path))
    ok = _with_deck(config, tmp_path, "RPTRST\n BASIC=2 /\nDATES\n 1 JUL 2020 /\n/")
    assert composition.field_response_restart_warnings(ok) == []
    off = _with_deck(config, tmp_path, "RPTRST\n BASIC=2 /\nDATES\n 1 JUN 2020 /\n/")
    with pytest.raises(ConfigError, match=r"field_responses.*2020-07-01 \(not a report time\)"):
        composition.forecast_stack(off)


def test_the_files_are_resolved_declared_and_in_the_identity(tmp_path: Path) -> None:
    config = _load(_case(tmp_path))
    groups = str(tmp_path / "groups.npz")
    assert config.field_responses[0].options == {"groups_file": groups}
    assert ("input", "field_operators.group_sum: groups_file", groups) in named(config)
    assert "field_operators" in {registry for registry, _ in plugin_sections(config)}
    before = identity.run_id(config)
    assert identity.run_id(_load(_case(tmp_path / "b"))) == before  # files by content
    with np.load(groups) as stored:
        arrays = dict(stored)
    np.savez(groups, **{**arrays, "weight": arrays["weight"] * 2})
    assert identity.run_id(config) != before


def test_ert_export_is_refused(tmp_path: Path) -> None:
    from apex.integrations.ert.export import _check_exportable

    with pytest.raises(ConfigError, match=r"\[\[field_responses\]\]"):
        _check_exportable(_load(_case(tmp_path)))


def test_a_guest_needs_the_operator_allowed(tmp_path: Path) -> None:
    from apex.services.access import Access, UIAccess

    rules = UIAccess.model_validate({
        "plugins": {"methods": ["esmda"], "simulators": ["test_state_flow"],
                    "executors": ["serial"], "priors": ["gaussian"],
                    "update_strategies": ["approx"]},
    })  # fmt: skip
    hidden = Access(rules, [], "alice").hidden_plugins(_load(_case(tmp_path)))
    assert hidden == ["field_operators:group_sum"]


def test_the_groups_file_is_in_the_provenance(tmp_path: Path) -> None:
    files = composition._input_files(_load(_case(tmp_path)))
    assert files["field_responses.water_map.groups_file"] == tmp_path / "groups.npz"


class _Affine:
    """Exact on this case: an affine map from the state to the outputs and the fields."""

    version = "1"

    def __init__(self) -> None:
        self.keys: tuple[DataKey, ...] = ()
        self.times: tuple[str, ...] = ()
        self.shapes: dict[str, tuple[int, int]] = {}
        self.weights: dict[str, NDArray[np.float64]] = {}

    def _map(self, name: str, inputs: SurrogateInputs) -> NDArray[np.float64]:
        w = self.weights[name]
        return np.ascontiguousarray(w[:, :-1] @ inputs["swat"] + w[:, -1:])

    def fit(self, snapshots: SnapshotSet, rng: np.random.Generator) -> None:
        n = snapshots.n_runs
        design = np.vstack([snapshots.inputs["swat"], np.ones((1, n))])
        self.keys, self.times = snapshots.keys, snapshots.field_times
        self.shapes = {k: (v.shape[0], v.shape[1]) for k, v in snapshots.fields.items()}
        flat = {"": snapshots.outputs, **{k: v.reshape(-1, n) for k, v in snapshots.fields.items()}}
        self.weights = {
            k: np.ascontiguousarray(np.linalg.lstsq(design.T, v.T, rcond=None)[0].T)
            for k, v in flat.items()
        }

    def coordinates(
        self, inputs: SurrogateInputs
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        return np.ascontiguousarray(inputs["swat"]), np.zeros(inputs["swat"].shape[1])

    def predict(self, inputs: SurrogateInputs, keys: Sequence[DataKey]) -> NDArray[np.float64]:
        return np.ascontiguousarray(self._map("", inputs)[[self.keys.index(k) for k in keys]])

    def predict_fields(
        self, inputs: SurrogateInputs, names: Sequence[str], times: Sequence[str]
    ) -> dict[str, NDArray[np.float64]]:
        at = [self.times.index(t) for t in times]
        return {n: self._map(n, inputs).reshape(*self.shapes[n], -1)[:, at] for n in names}

    def to_arrays(self) -> SurrogateParts:
        keys = [[k.time, k.datatype, k.index] for k in self.keys]
        own = {"keys": keys, "times": list(self.times),
               "shapes": {k: list(v) for k, v in self.shapes.items()}}  # fmt: skip
        return own, {f"w_{k}": v for k, v in self.weights.items()}

    @classmethod
    def from_arrays(cls, manifest: Mapping[str, Any], arrays: Mapping[str, Any]) -> Self:
        model = cls()
        model.keys = tuple(DataKey(t, d, i) for t, d, i in manifest["keys"])
        model.times = tuple(manifest["times"])
        model.shapes = {k: (v[0], v[1]) for k, v in manifest["shapes"].items()}
        model.weights = {k[2:]: np.asarray(v, np.float64) for k, v in arrays.items()}
        return model


@pytest.fixture
def affine() -> Iterator[None]:
    surrogate_models.register("test_affine_states")(_Affine)
    try:
        yield
    finally:
        surrogate_models.remove("test_affine_states")


def _build(folder: Path, *, case: str = "", design: str = "held_out = 5") -> Path:
    path = folder / "build.toml"
    path.write_text(f"""
[surrogate]
name = "b"
model = "test_affine_states"
output_dir = "build"
seed = 1

[case]
config_file = "config.toml"
outputs = "observations"
field_cells = {N_CELLS}
{case}

[design]
plan = "prior"
training = 45
{design}
""")
    return path


def _with_surrogate(folder: Path, extra: str = "", check_every: int = 1) -> Path:
    path = folder / "surrogate.toml"
    text = (folder / "config.toml").read_text().replace('name = "run"', 'name = "fast"')
    path.write_text(f"""{text}
[surrogate]
model_file = "build/model/surrogate.json"
outside = "surrogate"
check_every = {check_every}
check_members = 4
{extra}
""")
    return path


@pytest.mark.parametrize("scalar", [True, False], ids=["with-scalar-data", "map-only"])
def test_an_exact_surrogate_gives_the_simulators_history_match(
    tmp_path: Path, affine: None, scalar: bool
) -> None:
    """The map is computed from the surrogate's field by the simulator's own operator."""
    case = _case(tmp_path, scalar=scalar)
    result = surrogates.build(_build(tmp_path))
    gate = result.summary.gate
    assert gate is not None
    assert gate.passed
    entries = {d.datatype: (d.measure, d.required) for d in gate.datatypes}
    assert entries["water_map"] == ("sigma_ratio", True)
    assert entries["SWAT"] == ("field_rms", False)  # saved for the map alone: reported
    snapshots = load_snapshots(result.path / "snapshots.npz")
    assert all(k.index is None for k in snapshots.keys)  # the bank holds the states
    assert snapshots.fields["SWAT"].shape == (N_CELLS, 1, 50)

    composition.start(case)
    composition.start(_with_surrogate(tmp_path))
    for k in (0, 2):
        files = [tmp_path / "runs" / n / "checkpoints" / f"iter_{k}.npz" for n in ("run", "fast")]
        with np.load(files[0]) as exact, np.load(files[1]) as fast:
            np.testing.assert_allclose(fast["predicted"], exact["predicted"], rtol=0, atol=1e-6)
            np.testing.assert_allclose(fast["state"], exact["state"], rtol=0, atol=1e-5)


class _Refusing(_Affine):
    """Gives its fields to its build's members only (``core.surrogates.WorkflowRefuser``)."""

    asked: ClassVar[list[tuple[str, tuple[str, ...]]]] = []
    lacks: ClassVar[set[str]] = set()

    def refuses_workflow(self, workflow: str, fields: tuple[str, ...]) -> str | None:
        self.asked.append((workflow, fields))
        lacks = sorted(self.lacks & set(fields))
        return f"it has no {lacks[0]} for updated members; use another model" if lacks else None


def test_a_model_that_refuses_the_fields_a_match_reads_is_refused_before_any_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In validation and at the start, with the model's own reason.

    The map reads SWAT: a refusal of the PRESSURE the model predicts too does not matter.
    """
    monkeypatch.setattr(_Refusing, "asked", [])
    monkeypatch.setattr(_Refusing, "lacks", {"PRESSURE"})
    surrogate_models.register("test_refusing_states")(_Refusing)
    try:
        _case(tmp_path)
        build = _build(tmp_path, case=f'fields = ["PRESSURE", "SWAT"]\nfield_times = ["{DATE}"]')
        build.write_text(build.read_text().replace("test_affine_states", "test_refusing_states"))
        surrogates.build(build)
        path = _with_surrogate(tmp_path)
        accepted = validation.validate_history_match(path)
        assert accepted.valid, accepted.errors
        assert _Refusing.asked == [("history_matching", ()), ("history_matching", ("SWAT",))]
        monkeypatch.setattr(_Refusing, "lacks", {"SWAT"})
        found = validation.validate_history_match(path)
        with pytest.raises(ConfigError) as refused:
            composition.start(path)
    finally:
        surrogate_models.remove("test_refusing_states")
    reason = "cannot serve history matching: it has no SWAT for updated members; use another model"
    assert not found.valid
    assert reason in " ".join(found.errors)
    assert reason in str(refused.value)
    assert not (tmp_path / "runs" / "fast" / "checkpoints").exists()


def test_a_check_asks_the_model_before_any_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A model with fields for its own members only would fail on every member a check draws.

    Refused with its reason, no folder made and nothing recorded against it.
    """
    monkeypatch.setattr(_Refusing, "asked", [])
    monkeypatch.setattr(_Refusing, "lacks", {"SWAT"})
    surrogate_models.register("test_refusing_states")(_Refusing)
    try:
        case = _case(tmp_path)
        build = _build(tmp_path, case=f'fields = ["PRESSURE", "SWAT"]\nfield_times = ["{DATE}"]')
        build.write_text(build.read_text().replace("test_affine_states", "test_refusing_states"))
        model = surrogates.build(build).path / "model" / "surrogate.json"
        monkeypatch.setattr(_Refusing, "asked", [])

        def ran(*_: object, **__: object) -> None:
            raise AssertionError("a simulator run")

        with monkeypatch.context() as patched:
            patched.setattr(surrogates, "run_members", ran)
            with pytest.raises(ConfigError, match="cannot be checked on new runs: it has no SWAT"):
                surrogates.check_surrogate(model, case, runs=3, seed=9, min_inside=0.0)
        assert _Refusing.asked == [("check", ("PRESSURE", "SWAT"))]
        assert not surrogates.checks_folder(model).exists()
        assert surrogates.last_check(model) is None
        monkeypatch.setattr(_Refusing, "lacks", set())
        found = surrogates.check_surrogate(model, case, runs=3, seed=9, min_inside=0.0)
        assert found.summary.passed
    finally:
        surrogate_models.remove("test_refusing_states")


def _regroup(folder: Path, cells: Sequence[int]) -> None:
    """Observe single cells instead of the columns' means."""
    cell = np.asarray(cells)
    np.savez(
        folder / "groups.npz", cell=cell, group=np.arange(cell.size), weight=np.ones(cell.size)
    )
    np.save(folder / "map.npy", TRUTH[cell])


def _entry(result: surrogates.BuildResult, datatype: str) -> DatatypeGate:
    assert result.summary.gate is not None
    return next(d for d in result.summary.gate.datatypes if d.datatype == datatype)


def test_another_map_is_gated_on_the_runs_made_and_needed_by_a_history_match(
    tmp_path: Path, affine: None
) -> None:
    """Other groups make no new run in a build; a history match refuses a map not gated."""
    _case(tmp_path)
    path = _build(tmp_path)
    first = surrogates.build(path)
    model = first.path / "model" / "surrogate.json"
    journal = (first.path / JOURNAL).read_bytes()
    _regroup(tmp_path, [3, 30])
    with pytest.raises(ConfigError, match="was not gated on this case's water_map@2020-07-01"):
        composition.start(_with_surrogate(tmp_path))
    check = surrogates.check_surrogate(
        model, tmp_path / "config.toml", runs=3, seed=9, min_inside=0.0
    )
    assert check.summary.passed
    composition.start(_with_surrogate(tmp_path))
    with np.load(tmp_path / "runs" / "fast" / "checkpoints" / "iter_0.npz") as saved:
        np.testing.assert_allclose(saved["predicted"][1:], saved["state"][[3, 30]], atol=1e-5)
    again = surrogates.build(path)
    assert (_entry(first, "water_map").values, _entry(again, "water_map").values) == (60, 10)
    assert (first.path / JOURNAL).read_bytes() == journal


class _HalfWrong(_Affine):
    """Right in the first half of the cells, 0.3 too high in the others."""

    error = 0.3

    def predict_fields(
        self, inputs: SurrogateInputs, names: Sequence[str], times: Sequence[str]
    ) -> dict[str, NDArray[np.float64]]:
        found = super().predict_fields(inputs, names, times)
        for values in found.values():
            values[N_CELLS // 2 :] += self.error
        return found


def test_a_check_that_failed_on_another_map_does_not_stand_against_this_one(
    tmp_path: Path,
) -> None:
    surrogate_models.register("test_affine_states")(_HalfWrong)
    try:
        case = _case(tmp_path)
        _regroup(tmp_path, [0, 1])
        model = surrogates.build(_build(tmp_path)).path / "model" / "surrogate.json"

        def check() -> bool:
            found = surrogates.check_surrogate(model, case, runs=3, seed=9, min_inside=0.0)
            return found.summary.passed

        _regroup(tmp_path, [2, 3])
        assert check()
        _regroup(tmp_path, [30, 31])
        assert not check()
        with pytest.raises(ConfigError, match="failed its last check"):
            composition.start(_with_surrogate(tmp_path))
        _regroup(tmp_path, [2, 3])  # checked before, in the same file
        composition.start(_with_surrogate(tmp_path))
        _regroup(tmp_path, [4, 5])
        assert check()  # a newer check, passed on another map, clears no failure
        _regroup(tmp_path, [30, 31])
        with pytest.raises(ConfigError, match="failed its last check"):
            composition.start(_with_surrogate(tmp_path))
    finally:
        surrogate_models.remove("test_affine_states")


def test_a_failed_check_stands_against_a_map_the_build_passed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Gate passed on A, a check on A failed, a check on B passed: A stays refused."""
    surrogate_models.register("test_affine_states")(_HalfWrong)
    try:
        case = _case(tmp_path)
        _regroup(tmp_path, [30, 31])
        monkeypatch.setattr(_HalfWrong, "error", 0.0)
        model = surrogates.build(_build(tmp_path)).path / "model" / "surrogate.json"
        monkeypatch.setattr(_HalfWrong, "error", 0.3)  # wrong on the new runs only

        def check() -> bool:
            found = surrogates.check_surrogate(model, case, runs=3, seed=9, min_inside=0.0)
            return found.summary.passed

        assert not check()
        _regroup(tmp_path, [0, 1])
        assert check()
        _regroup(tmp_path, [30, 31])
        with pytest.raises(ConfigError, match="failed its last check"):
            composition.start(_with_surrogate(tmp_path))
    finally:
        surrogate_models.remove("test_affine_states")


def test_smaller_observation_errors_need_the_map_to_pass_by_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The gate's measure is the error over sigma: passed at one sigma says nothing at less."""
    surrogate_models.register("test_affine_states")(_HalfWrong)
    monkeypatch.setattr(_HalfWrong, "error", 0.004)  # 0.4 sigma at the case's 0.01
    try:
        case = _case(tmp_path)
        _regroup(tmp_path, [30, 31])
        model = surrogates.build(_build(tmp_path)).path / "model" / "surrogate.json"
        gated = case.read_text()

        def errors(variance: str) -> None:
            case.write_text(gated.replace("variance = 1e-4", f"variance = {variance}"))

        def start(name: str) -> None:
            path = _with_surrogate(tmp_path)
            path.write_text(path.read_text().replace('name = "fast"', f'name = "{name}"'))
            composition.start(path)

        errors("8.1e-5")  # 0.44 sigma: still passes, no check needed
        start("near")
        errors("1e-6")
        with pytest.raises(ConfigError, match="water_map@2020-07-01, but the error last found"):
            start("tight")
        check = surrogates.check_surrogate(model, case, runs=3, seed=9, min_inside=0.0)
        assert not check.summary.passed
        with pytest.raises(ConfigError, match="failed its last check"):
            start("tight")
        errors("1e-4")  # what that check found passes by these errors
        start("wide")
    finally:
        surrogate_models.remove("test_affine_states")


def test_a_check_with_too_few_runs_inside_accepts_no_map(
    tmp_path: Path, affine: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It failed for saying too little, so what it measured vouches for nothing."""
    case = _case(tmp_path)
    model = surrogates.build(_build(tmp_path)).path / "model" / "surrogate.json"
    _regroup(tmp_path, [3, 30])
    runs = 12
    first = surrogates.check_surrogate(model, case, runs=runs, seed=9, min_inside=1.0).summary
    assert 0 < first.inside < runs
    assert not first.passed
    _regroup(tmp_path, [4, 31])
    assert surrogates.check_surrogate(model, case, runs=runs, seed=9, min_inside=0.0).summary.passed
    _regroup(tmp_path, [3, 30])
    with pytest.raises(ConfigError, match="was not gated on this case's water_map"):
        composition.start(_with_surrogate(tmp_path))


def _derived(indices: Sequence[int], variances: Sequence[float]) -> DerivedData:
    return DerivedData(
        operators={},
        keys=tuple(DataKey(DATE, "m", i) for i in indices),
        variances=np.array(variances, dtype=np.float64),
        reported=frozenset(),
        signatures={f"m@{DATE}": "operator"},
    )


def _gate(derived: DerivedData, error: Sequence[float]) -> GateResult:
    """The gate of ``derived`` on one run that is off by ``error``, at half a sigma."""
    off = np.array(error, dtype=np.float64)[:, None]
    ratio = float(np.sqrt(np.mean(np.square(off[:, 0]) / derived.variances)))
    entry = DatatypeGate(datatype="m", measure="sigma_ratio", error=ratio, tolerance=0.5,
                         values=off.size, passed=ratio <= 0.5)  # fmt: skip
    return GateResult(held_out=[1], datatypes=[entry], tolerances=GateTolerances(sigma_ratio=0.5),
                      passed=entry.passed,
                      responses=derived.gated(off, np.zeros_like(off)))  # fmt: skip


def test_an_error_over_a_whole_map_vouches_for_no_part_of_it() -> None:
    """All of the error in one value of a hundred: a tenth of it over the map."""
    label = f"m@{DATE}"
    whole = _derived(range(100), [1.0] * 100)
    gate = _gate(whole, [4.0] + [0.0] * 99)
    assert surrogates._accurate(gate, label, whole)  # RMS 0.4
    for part in (_derived([0], [1.0]), _derived(range(1, 101), [1.0] * 100)):
        assert not surrogates._compared(gate, label, part)
        assert not surrogates._accurate(gate, label, part)
    reordered = _derived(range(99, -1, -1), [1.0] * 100)
    assert surrogates._compared(gate, label, reordered)


def test_errors_that_differ_by_value_are_judged_by_the_smallest() -> None:
    """Off where sigma is small: by the mean variance it would pass, and must not."""
    label = f"m@{DATE}"
    gate = _gate(_derived([0, 1], [100.0, 100.0]), [1.0, 0.0])  # RMS 0.71
    assert not surrogates._accurate(gate, label, _derived([0, 1], [1.0, 100.0]))
    assert surrogates._accurate(gate, label, _derived([0, 1], [4.0, 100.0]))
    swapped = _derived([1, 0], [100.0, 4.0]).errors[label]
    assert swapped == _derived([0, 1], [4.0, 100.0]).errors[label]
    assert swapped.variances != _derived([0, 1], [100.0, 4.0]).errors[label].variances


def _summary(sequence: int, gate: GateResult, inside: int) -> SurrogateCheckSummary:
    """A complete check of ten runs, ``inside`` of them in the model's domain."""
    return SurrogateCheckSummary(
        id=str(sequence), identity="x", model="m.json", against="case.toml", source="prior",
        status="complete", runs=10, sequence=sequence, gate=gate, succeeded=10, inside=inside,
        passed=gate.passed and inside >= 8, created="2026-01-01T00:00:00",
    )  # fmt: skip


def _accepted(
    monkeypatch: pytest.MonkeyPatch, mine: DerivedData, build: GateResult, *checks: GateResult,
    inside: Sequence[int] = (),
) -> bool:  # fmt: skip
    """Whether a run of ``mine`` may use a model: its build's gate, then its checks in order.

    ``inside``: how many of each check's ten runs lay inside the domain (all by default).
    """
    summaries = [
        _summary(n, gate, count)
        for n, (gate, count) in enumerate(zip(checks, inside or [10] * len(checks), strict=True))
    ]
    monkeypatch.setattr(surrogates, "_complete_checks", lambda path: summaries)
    outputs = surrogates.ObservedOutputs((), mine.variances, (), (), mine)
    monkeypatch.setattr(surrogates, "derived_data", lambda *args: outputs)
    name, manifest = Path("m.json"), cast(Any, SimpleNamespace(gate=build))
    standing = surrogates._standing_check(name, "x", cast(Any, None), cast(
        Any, SimpleNamespace(keys=(), variances=())))  # fmt: skip
    if standing is not None and not standing.passed:
        return False
    try:
        surrogates._refuse_ungated(name, "x", manifest, mine)
    except ConfigError:
        return False
    return True


def test_the_newest_comparison_of_a_map_decides(monkeypatch: pytest.MonkeyPatch) -> None:
    """Passed by larger errors since, the model was found worse than its own build found it."""
    mine, wide = _derived([0, 1], [1.0, 1.0]), _derived([0, 1], [100.0, 100.0])
    build = _gate(mine, [0.1, 0.1])
    assert _accepted(monkeypatch, mine, build)
    assert not _accepted(monkeypatch, mine, build, _gate(wide, [4.0, 4.0]))
    assert _accepted(monkeypatch, mine, build, _gate(wide, [4.0, 4.0]), _gate(wide, [0.2, 0.2]))
    uneven = _derived([0, 1], [1.0, 1e4])
    build = _gate(uneven, [0.1, 0.1])
    assert not _accepted(monkeypatch, uneven, build, _gate(wide, [4.0, 0.0]))


def test_a_check_with_too_few_runs_inside_condemns_and_never_vouches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mine = _derived([0, 1], [1.0, 1.0])
    other = dataclasses.replace(mine, signatures={f"m@{DATE}": "another operator"})
    build, elsewhere = _gate(mine, [0.1, 0.1]), _gate(other, [0.0, 0.0])
    bad, good = _gate(mine, [4.0, 4.0]), _gate(mine, [0.0, 0.0])
    assert build.passed
    assert not bad.passed
    # Found bad by seven runs of ten, the map is bad, whatever another map's check says since.
    assert not _accepted(monkeypatch, mine, build, bad, elsewhere, inside=[7, 10])
    # Bad by this run's errors, though it passed by the larger ones it was made with.
    larger = _gate(_derived([0, 1], [100.0, 100.0]), [4.0, 4.0])
    assert larger.passed
    assert not _accepted(monkeypatch, mine, build, larger, elsewhere, inside=[7, 10])
    # Found good by as few, it hides no failure before it; a full check does clear it.
    assert not _accepted(monkeypatch, mine, build, bad, good, elsewhere, inside=[10, 7, 10])
    assert _accepted(monkeypatch, mine, build, bad, good, elsewhere)
    # Nor does it stand in for the build's own gate.
    assert not _accepted(monkeypatch, mine, elsewhere, good, elsewhere, inside=[7, 10])


def test_a_check_failed_by_well_data_still_accepts_the_map_it_passed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """By the gate's verdict on the map at these errors, not by the smallest of them."""
    mine = _derived([0, 1], [1.0, 1e4])
    other = dataclasses.replace(mine, signatures={f"m@{DATE}": "another operator"})
    elsewhere = _gate(other, [0.0, 0.0])
    gate = _gate(mine, [0.0, 10.0])  # RMS 7 over a smallest sigma of 1, yet 0.07 sigma
    wells = DatatypeGate(datatype="WOPR:P1", measure="sigma_ratio", error=3.0, tolerance=0.5,
                         values=1, passed=False)  # fmt: skip
    both = gate.model_copy(update={"passed": False, "datatypes": [*gate.datatypes, wells]})
    # The failed wells stand while nothing newer passed; the map is good all the same, and
    # counts where the build never saw it.
    assert not _accepted(monkeypatch, mine, gate, both)
    assert not _accepted(monkeypatch, mine, elsewhere)
    assert _accepted(monkeypatch, mine, elsewhere, both, elsewhere)
    # A map the same check found bad does not count, though newer checks passed elsewhere.
    map_failed = _gate(mine, [4.0, 0.0])
    assert not _accepted(monkeypatch, mine, gate, map_failed, elsewhere)


def test_a_failure_on_another_map_hides_neither_the_wells_nor_this_map(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mine = _derived([0, 1], [1.0, 1.0])
    other = dataclasses.replace(mine, signatures={f"m@{DATE}": "another operator"})
    build, bad_elsewhere = _gate(mine, [0.1, 0.1]), _gate(other, [4.0, 4.0])
    assert not bad_elsewhere.passed
    assert _accepted(monkeypatch, mine, build, bad_elsewhere)
    assert not _accepted(monkeypatch, mine, build, _gate(mine, [4.0, 4.0]), bad_elsewhere)
    wells = DatatypeGate(datatype="WOPR:P1", measure="sigma_ratio", error=3.0, tolerance=0.5,
                         values=1, passed=False)  # fmt: skip
    both = bad_elsewhere.model_copy(update={"datatypes": [*bad_elsewhere.datatypes, wells]})
    assert not _accepted(monkeypatch, mine, build, both)


def test_the_newest_check_stands_when_too_few_runs_lay_inside(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """It judged nothing, on this map or another, so it clears nothing and is not passed over."""
    mine = _derived([0, 1], [1.0, 1.0])
    other = dataclasses.replace(mine, signatures={f"m@{DATE}": "another operator"})
    outputs = surrogates.ObservedOutputs((), mine.variances, (), (), mine)
    monkeypatch.setattr(surrogates, "derived_data", lambda *args: outputs)
    observations = cast(Any, SimpleNamespace(keys=(), variances=()))
    good = _gate(mine, [0.0, 0.0])
    for newest in (good, _gate(other, [0.0, 0.0]), _gate(other, [4.0, 4.0])):
        checks = [_summary(1, good, 10), _summary(2, newest, 7)]
        monkeypatch.setattr(surrogates, "_complete_checks", lambda path, found=checks: found)
        standing = surrogates._standing_check(Path("m.json"), "x", cast(Any, None), observations)
        assert standing is not None
        assert standing.sequence == 2
        assert not standing.passed


def test_a_map_good_at_one_time_of_two_is_accepted_there_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The gate itself, by time, into a run's refusal: a good year hides no bad one."""
    dates = ("2001-01-01", "2002-01-01")
    keys = tuple(DataKey(date, "m", k) for date in dates for k in range(2))

    def derived(*times: str) -> DerivedData:
        mine = tuple(key for key in keys if key.time in times)
        return dataclasses.replace(
            _derived([0], [1.0]), keys=mine, variances=np.ones(len(mine)),
            signatures={f"m@{time}": "operator" for time in times},
        )  # fmt: skip

    simulator = np.zeros((4, 3))
    surrogate = simulator + np.array([0.1, 0.1, 0.6, 0.6])[:, None]
    both = derived(*dates)
    verdict = gate_runs(surrogate, simulator, keys, [1, 2, 3], variances=both.variances,
                   tolerances=GateTolerances(sigma_ratio=0.5), per_time={"m"})  # fmt: skip
    pooled = gate_runs(surrogate, simulator, keys, [1, 2, 3], variances=both.variances,
                  tolerances=GateTolerances(sigma_ratio=0.5))  # fmt: skip
    assert pooled.passed  # 0.43 sigma over both times
    assert not verdict.passed
    found = verdict.model_copy(update={"responses": both.gated(surrogate, simulator)})
    manifest = cast(Any, SimpleNamespace(gate=found))
    monkeypatch.setattr(surrogates, "_complete_checks", lambda path: [])
    surrogates._refuse_ungated(Path("m.json"), "x", manifest, derived(dates[0]))
    for times in (dates[1:], dates):
        with pytest.raises(ConfigError, match=f"compared on m@{dates[1]}, but the error"):
            surrogates._refuse_ungated(Path("m.json"), "x", manifest, derived(*times))


@pytest.mark.parametrize("text", ["{", '{"id": 3}', ""])
def test_a_damaged_check_is_named_and_not_skipped(tmp_path: Path, text: str) -> None:
    """A regression: pydantic's error reached the user, without the file's name."""
    model = tmp_path / "surrogate.json"
    folder = surrogates.checks_folder(model) / "abc"
    folder.mkdir(parents=True)
    (folder / "check.json").write_text(text)
    with pytest.raises(ConfigError, match=r"check .*abc/check\.json cannot be read"):
        surrogates.last_check(model)


def test_a_damaged_check_is_found_before_any_run_and_repairs_itself(
    tmp_path: Path, affine: None
) -> None:
    """A regression: another check made its runs and then lost its verdict, and the damaged
    one could not be made again."""
    case = _case(tmp_path)
    model = surrogates.build(_build(tmp_path)).path / "model" / "surrogate.json"
    first = surrogates.check_surrogate(model, case, runs=3, seed=9, min_inside=0.0)
    (first.path / "check.json").write_text("{")
    journal = (first.path / JOURNAL).read_bytes()

    before = set(surrogates.checks_folder(model).iterdir())
    with pytest.raises(ConfigError, match="cannot be read"):
        surrogates.check_surrogate(model, case, runs=3, seed=10, min_inside=0.0)
    assert set(surrogates.checks_folder(model).iterdir()) == before

    again = surrogates.check_surrogate(model, case, runs=3, seed=9, min_inside=0.0)
    assert again.summary.passed
    assert (again.path / JOURNAL).read_bytes() == journal  # nothing simulated
    second = surrogates.check_surrogate(model, case, runs=3, seed=10, min_inside=0.0)

    # Two of them: neither can be made again while the other is there, and the message says so.
    for check in (first, second):
        (check.path / "check.json").write_text("{")
    with pytest.raises(ConfigError, match=r"config\.json says which.*move their check\.json"):
        surrogates.check_surrogate(model, case, runs=3, seed=9, min_inside=0.0)
    for check in (first, second):
        (check.path / "check.json").unlink()
    for seed in (9, 10):
        assert surrogates.check_surrogate(
            model, case, runs=3, seed=seed, min_inside=0.0
        ).summary.passed
    assert (first.path / JOURNAL).read_bytes() == journal


def test_a_map_named_as_a_single_value_is_refused_with_a_surrogate(
    tmp_path: Path, affine: None
) -> None:
    """A regression: the build passed with one gate entry for both; without a surrogate the
    name is harmless, and stays accepted."""
    path = _case(tmp_path)
    observations = tmp_path / "observations.csv"
    text = observations.read_text().replace("SWMEAN", "water_map").replace(DATE, "2020-01-01")
    observations.write_text(text)
    composition.forecast_stack(_load(path))
    refused = "water_map, which the observations' file holds"
    with pytest.raises(ConfigError, match=refused):
        surrogates.build(_build(tmp_path))
    assert not list(tmp_path.rglob(JOURNAL))

    # A model of a case without the clash: its history match is refused, and a check judges the
    # wells alone and says so.
    observations.write_text(text.replace("water_map", "SWMEAN"))
    model = surrogates.build(_build(tmp_path)).path / "model" / "surrogate.json"
    both = text + text.splitlines()[1].replace("water_map", "SWMEAN") + "\n"
    observations.write_text(both)
    with pytest.raises(ConfigError, match=refused):
        composition.start(_with_surrogate(tmp_path))
    summary = surrogates.check_surrogate(model, path, runs=3, seed=9, min_inside=0.0).summary
    assert summary.gate is not None
    assert "water_map" not in {d.datatype for d in summary.gate.datatypes}
    assert any("not checked" in note and refused in note for note in summary.notes)


def test_a_posterior_off_at_one_of_two_times_is_beyond_the_gate(
    tmp_path: Path, affine: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A regression: over both times the error is within the gate, at the later one it is not."""
    later = "2020-10-01"
    monkeypatch.setitem(LATER, later, 0.0)
    entry = (
        ENTRY
        + f"""
[[observations.fields]]
time = "{later}"
datatype = "water_map"
file = "map.npy"
variance = 1e-4
"""
    )
    _case(tmp_path, entry=entry)
    surrogates.build(_build(tmp_path))
    LATER[later] = 0.006  # the simulator moves by 0.6 standard deviations after the build
    composition.start(_with_surrogate(tmp_path, check_every=100))
    summary = json.loads((tmp_path / "runs" / "fast" / "summary.json").read_text())
    report = summary["surrogate"]["posterior"]
    (found,) = [
        d for d in report["gates"]["history_matching"]["datatypes"] if d["datatype"] == "water_map"
    ]
    # Over both times the error is 0.6 / sqrt(2) = 0.42, which would pass.
    assert found["error"] == pytest.approx(0.6, abs=1e-3)
    assert not found["passed"]
    assert report["beyond_gate"]


def test_the_build_a_check_and_a_run_gate_the_map_by_time(
    tmp_path: Path, affine: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each of the gate's callers asks for it: pooled, a good year would hide a bad one. (A
    regression: a run's last comparison, of its posterior, pooled the times.)"""
    asked: list[tuple[str, frozenset[str]]] = []
    for module in (surrogates, workflow_surrogate, history_matching):

        def spy(*args: object, _name: str = module.__name__, **options: object) -> GateResult:
            asked.append((_name, frozenset(cast(Any, options.get("per_time", ())))))
            return cast(Any, gate_runs)(*args, **options)  # type: ignore[no-any-return]

        monkeypatch.setattr(module, "gate", spy)
    case = _case(tmp_path)
    model = surrogates.build(_build(tmp_path)).path / "model" / "surrogate.json"
    surrogates.check_surrogate(model, case, runs=3, seed=9, min_inside=0.0)
    composition.start(_with_surrogate(tmp_path))
    assert {name for name, _ in asked} == {
        m.__name__ for m in (surrogates, workflow_surrogate, history_matching)
    }
    assert {times for _, times in asked} == {frozenset({"water_map"})}


def test_a_map_key_without_an_index_is_refused() -> None:
    derived = dataclasses.replace(_derived([0], [1.0]), keys=(DataKey(DATE, "m"),))
    with pytest.raises(ValueError, match="has no index"):
        _ = derived.errors


@pytest.mark.parametrize("old", ["digest", {"operator": "o", "variances": "v", "rms": 0.1}])
def test_a_gate_recorded_before_the_indices_says_what_to_do(old: object) -> None:
    record = json.loads(_gate(_derived([0], [1.0]), [0.1]).model_dump_json())
    GateResult.model_validate(record)
    record["responses"] = {f"m@{DATE}": old}
    with pytest.raises(ValidationError, match="build the surrogate again"):
        GateResult.model_validate(record)


def test_a_prediction_that_is_not_finite_fails_its_member(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    surrogate_models.register("test_affine_states")(_HalfWrong)
    monkeypatch.setattr(_HalfWrong, "error", 0.0)
    try:
        case = _case(tmp_path)
        model = surrogates.build(_build(tmp_path)).path / "model" / "surrogate.json"
        responses = composition.build_field_responses(surrogates.case_config(case))  # type: ignore[arg-type]
        assert responses is not None
        monkeypatch.setattr(_HalfWrong, "error", np.nan)
        simulator = surrogates.active_model(
            model, extrapolate=True, responses=responses.operators
        ).simulator
        with pytest.raises(SimulationError, match="water_map a value that is not finite"):
            simulator.run(MemberInput(0, {"swat": TRUTH}), [DataKey(DATE, "water_map", 1)])
    finally:
        surrogate_models.remove("test_affine_states")


def test_fields_are_refused_where_members_run_whole_on_other_hosts(
    tmp_path: Path, affine: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Those hosts rebuild the stack from its configuration, which has no state fields."""
    _case(tmp_path)
    path = _build(tmp_path)
    monkeypatch.setattr(SerialExecutor, "remote", True, raising=False)
    with pytest.raises(ConfigError, match="runs members whole on other hosts"):
        surrogates.build(path)


def test_what_names_a_map_is_its_operator_field_and_groups(tmp_path: Path) -> None:
    """Not the whole section: a setting added later would make every stored gate stale."""
    case = surrogates.case_config(_case(tmp_path))
    assert isinstance(case, HistoryMatchConfig)
    key = DataKey(DATE, "water_map", 0)
    first = surrogates._signatures(case, [key])
    section = case.field_responses[0]
    renamed = section.model_copy(update={"datatype": "other"})
    other = case.model_copy(update={"field_responses": [renamed]})
    again = surrogates._signatures(other, [DataKey(DATE, "other", 0)])
    assert list(first.values()) == list(again.values())
    _regroup(tmp_path, [1, 2])
    assert surrogates._signatures(case, [key]) != first


def test_runs_made_before_activity_was_recorded_are_said(
    tmp_path: Path, affine: None, caplog: pytest.LogCaptureFixture
) -> None:
    """A record begun midway would pass for every run's."""
    _case(tmp_path)
    path = _build(tmp_path)
    surrogates.build(path, max_runs=10)
    shutil.rmtree(tmp_path / "build" / ACTIVE_CELLS)  # as an earlier version left it
    caplog.clear()
    surrogates.build(path)
    assert any(getattr(r, "event", "") == "surrogate_activity_unknown" for r in caplog.records)


@pytest.mark.parametrize(
    ("complete", "reason"),
    [(True, "no run recorded them"), (False, "made by an earlier version")],
)
def test_the_warning_says_why_the_active_cells_are_unknown(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, complete: bool, reason: str
) -> None:
    if complete:
        (tmp_path / ACTIVE_CELLS).mkdir()
        (tmp_path / ACTIVE_CELLS / ACTIVITY_COMPLETE).touch()
    surrogates._refuse_inactive(tmp_path, _derived([0], [1.0]))
    assert reason in caplog.text
    caplog.clear()
    surrogates._refuse_inactive(tmp_path, _derived([0], [1.0]), quiet=True)
    assert not caplog.records


def test_a_map_must_pass_and_its_field_need_not(tmp_path: Path) -> None:
    surrogate_models.register("test_affine_states")(_HalfWrong)
    try:
        _case(tmp_path)
        _regroup(tmp_path, [0, 1])
        path = _build(tmp_path)
        good = surrogates.build(path)
        assert not _entry(good, "SWAT").passed
        assert good.summary.gate is not None
        assert good.summary.gate.passed
        composition.start(_with_surrogate(tmp_path))
        # The same model where it is wrong: refused ungated, and its gate fails.
        _regroup(tmp_path, [30, 31])
        other = _with_surrogate(tmp_path)
        other.write_text(other.read_text().replace('name = "fast"', 'name = "other"'))
        with pytest.raises(ConfigError, match="was not gated on"):
            composition.start(other)
        bad = surrogates.build(path)
        assert bad.summary.gate is not None
        assert bad.summary.gate.failures() == [
            f"water_map: sigma_ratio error {_entry(bad, 'water_map').error:.4g} > 0.5"
        ]
        with pytest.raises(ConfigError, match="did not pass its gate"):
            composition.start(other)
    finally:
        surrogate_models.remove("test_affine_states")


def test_a_new_error_or_time_of_the_map_is_gated_again(tmp_path: Path, affine: None) -> None:
    """The stored gate would otherwise stand for data it never compared."""
    case = _case(tmp_path)
    config = surrogates.load_surrogate_config(_build(tmp_path))
    keys = [surrogates._fit_fingerprint(config)]
    for old, new in (("variance = 1e-4", "variance = 1e-6"), (DATE, "2020-08-01")):
        case.write_text(case.read_text().replace(old, new))
        keys.append(surrogates._fit_fingerprint(config))
    assert len(set(keys)) == 3


def test_groups_with_inactive_cells_are_refused_on_runs_already_made(
    tmp_path: Path, affine: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Their stored 0 would be compared with a predicted 0, and pass."""
    _case(tmp_path)
    _regroup(tmp_path, [2, 3])
    monkeypatch.setitem(globals(), "ACTIVE", np.arange(N_CELLS) >= 2)
    path = _build(tmp_path)
    first = surrogates.build(path)
    model = first.path / "model" / "surrogate.json"
    surrogates.check_surrogate(model, tmp_path / "config.toml", runs=3, seed=9, min_inside=0.0)
    _regroup(tmp_path, [1, 3])
    with pytest.raises(ConfigError, match=r"water_map reads 1 cell\(s\) that are inactive"):
        surrogates.build(path)
    with pytest.raises(ConfigError, match=r"water_map reads 1 cell\(s\) that are inactive"):
        surrogates.check_surrogate(model, tmp_path / "config.toml", runs=3, seed=9, min_inside=0.0)
    last = surrogates.last_check(model)
    assert last is not None
    assert last.passed  # nothing recorded against the model
    # A bank of chosen runs carries the record with it.
    chosen = tmp_path / "runs.json"
    chosen.write_text(json.dumps({"training": list(range(5, 50)), "held_out": list(range(5))}))
    bank = _build(tmp_path, design="held_out = 5")
    bank.write_text(
        bank.read_text()
        .replace('output_dir = "build"', 'output_dir = "bank"')
        .replace('plan = "prior"', f'plan = "snapshots"\nsnapshots_file = "build/{SNAPSHOTS}"\n'
                 'runs_file = "runs.json"')
    )  # fmt: skip
    with pytest.raises(ConfigError, match=r"water_map reads 1 cell\(s\) that are inactive"):
        surrogates.build(bank)


def test_a_model_gated_by_relative_errors_is_checked_on_the_map(
    tmp_path: Path, affine: None
) -> None:
    case = _case(tmp_path)
    path = _build(tmp_path, case=f'fields = ["SWAT"]\nfield_times = ["{DATE}"]')
    keys = f'outputs = {{ vectors = ["SWMEAN"], times = ["{DATE}"] }}'
    path.write_text(path.read_text().replace('outputs = "observations"', keys))
    model = surrogates.build(path).path / "model" / "surrogate.json"
    with pytest.raises(ConfigError, match="was not gated on"):
        composition.start(_with_surrogate(tmp_path))
    gate = surrogates.check_surrogate(model, case, runs=3, seed=9, min_inside=0.0).summary.gate
    assert gate is not None
    assert {d.datatype: d.measure for d in gate.datatypes} == {
        "SWMEAN": "relative",
        "water_map": "sigma_ratio",
        "SWAT": "field_rms",
    }
    composition.start(_with_surrogate(tmp_path))


def test_a_check_with_nothing_to_gate_makes_no_run(tmp_path: Path, affine: None) -> None:
    """It would be recorded as failed and condemn a good model."""
    case = _case(tmp_path, scalar=False)
    model = surrogates.build(_build(tmp_path)).path / "model" / "surrogate.json"
    other = tmp_path / "other.toml"
    (tmp_path / "observations.csv").write_text(
        f"time,datatype,value,variance\n{DATE},SWMEAN,0.5,1e-4\n"
    )
    i = case.read_text().index("[[observations.fields]]")
    text = case.read_text()
    other.write_text(
        text[:i].replace("[observations]", '[observations]\nfile = "observations.csv"')
        + text[text.index("[case]") :].replace(ENTRY, "")
    )
    with pytest.raises(ConfigError, match="gives nothing to check"):
        surrogates.check_surrogate(model, other, runs=3)
    assert surrogates.last_check(model) is None


def test_the_plan_names_the_maps_and_the_fields_saved_for_them(
    tmp_path: Path, affine: None
) -> None:
    _case(tmp_path, scalar=False)
    plan = surrogates.plan_build(surrogates.load_surrogate_config(_build(tmp_path)))
    assert (plan.keys, plan.datatypes) == (12, ["water_map"])
    assert any("the runs save SWAT at 2020-07-01" in w for w in plan.warnings)


def test_the_surrogate_is_rebuilt_in_worker_processes(tmp_path: Path, affine: None) -> None:
    """Pickled as a reference, with the operators."""
    _case(tmp_path)
    model = surrogates.build(_build(tmp_path)).path / "model" / "surrogate.json"
    operators = composition.build_field_responses(_load(tmp_path / "config.toml"))
    assert operators is not None
    active = surrogates.active_model(model, extrapolate=True, responses=operators.operators)
    copied = pickle.loads(pickle.dumps(active.simulator))
    keys = [DataKey(DATE, "water_map", 3), DataKey(DATE, "SWMEAN"), DataKey(DATE, "water_map", 0)]
    expected = [(WEIGHTS @ TRUTH)[3], TRUTH.mean(), (WEIGHTS @ TRUTH)[0]]
    np.testing.assert_allclose(
        copied.run(MemberInput(0, {"swat": TRUTH}, None), keys), expected, atol=1e-5
    )


def test_folds_gate_the_map_too(tmp_path: Path, affine: None) -> None:
    _case(tmp_path)
    path = _build(tmp_path, design='held_out = 0\nvalidation = "folds"\nfolds = 3')
    path.write_text(path.read_text().replace("training = 45", "training = 75"))
    result = surrogates.build(path)
    assert result.summary.validation is not None
    for found in [result.summary.gate, *(f.gate for f in result.summary.validation.per_fold)]:
        assert found is not None
        assert found.passed
        assert "water_map" in {d.datatype for d in found.datatypes}


def test_a_listed_field_must_pass_as_before(tmp_path: Path, affine: None) -> None:
    _case(tmp_path)
    listed = f'fields = ["swat"]\nfield_times = ["{DATE}"]'
    gate = surrogates.build(_build(tmp_path, case=listed)).summary.gate
    assert gate is not None
    assert {d.datatype: d.required for d in gate.datatypes}["SWAT"]


def test_what_a_surrogate_cannot_give_is_refused(tmp_path: Path, affine: None) -> None:
    case = _case(tmp_path)
    scalars = _build(tmp_path)
    keys = f'outputs = {{ vectors = ["SWMEAN"], times = ["{DATE}"] }}'
    scalars.write_text(scalars.read_text().replace('outputs = "observations"', keys))
    surrogates.build(scalars)
    with pytest.raises(ConfigError, match=r"not gated on what the .*fields SWAT"):
        composition.start(_with_surrogate(tmp_path))
    for option in ('on_check_failure = "refit"', "variance_in_errors = true"):
        config = _load(_with_surrogate(tmp_path, option))
        assert "[[field_responses]]" in "".join(surrogates.refusals(config))
    config = _load(case)
    layout = composition.build_layout(config)
    with pytest.raises(ConfigError, match="fine grid's cells"):
        surrogates.coarse_stack(config, CoarseSection(), layout, None)


class _Continues(_Affine):
    """Declares itself an early-start model."""

    early_until = DATE

    def early_keys(self) -> tuple[DataKey, ...]:
        return ()

    def early_coordinates(
        self, early: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        return early, np.zeros(early.shape[1])

    def predict_from_early(
        self,
        inputs: Mapping[str, NDArray[np.float64]],
        early: NDArray[np.float64],
        keys: Sequence[DataKey],
    ) -> NDArray[np.float64]:
        return early


class _Corrects(_Affine):
    """Declares itself a coarse-corrected model."""

    def coarse_coordinates(
        self, coarse: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        return coarse, np.zeros(coarse.shape[1])

    def predict_corrected(
        self,
        inputs: Mapping[str, NDArray[np.float64]],
        coarse: NDArray[np.float64],
        keys: Sequence[DataKey],
    ) -> NDArray[np.float64]:
        return coarse


@pytest.mark.parametrize("kind", [_Continues, _Corrects])
def test_a_model_that_needs_runs_of_each_member_is_refused(
    tmp_path: Path, kind: type[_Affine]
) -> None:
    case = surrogates.case_config(_case(tmp_path))
    keys = [DataKey(DATE, "water_map", i) for i in range(12)]
    outputs = surrogates.derived_data(case, keys, np.full(12, 1e-4))
    domain = cast(TrainingDomain, None)  # refused before it is looked at
    with pytest.raises(ConfigError, match="predicts from runs of each member"):
        surrogates._refuse_unserved(Path("m.json"), kind(), domain, outputs)


def test_what_should_have_been_refused_earlier_is_said(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two states no configuration reaches: an error that says so, not an attribute's."""
    case = surrogates.case_config(_case(tmp_path))
    keys = [DataKey(DATE, "water_map", i) for i in range(12)]
    monkeypatch.setattr(composition, "build_field_responses", lambda config: None)
    with pytest.raises(ConfigError, match="no operator to compute them"):
        surrogates.derived_data(case, keys, np.full(12, 1e-4))
    simulator = SurrogateSimulator(
        cast(SurrogateModel, object()), cast(TrainingDomain, object()), identity="x",
        loader=cast(Any, None), guard=cast(Any, None),
    )  # fmt: skip
    with pytest.raises(ConfigError, match="predicts no state fields"):
        simulator._needs(keys, ())


def test_a_plugin_without_fields_is_refused_before_any_run(tmp_path: Path) -> None:
    _case(tmp_path)

    class Scalars:
        version = "1"

    surrogate_models.register("test_affine_states")(Scalars)
    try:
        config = surrogates.load_surrogate_config(_build(tmp_path))
        with pytest.raises(ConfigError, match=r"\[\[field_responses\]\] are computed from"):
            surrogates.design_plan(config)
    finally:
        surrogate_models.remove("test_affine_states")


def test_a_run_without_the_section_keeps_its_snapshot(tmp_path: Path) -> None:
    config = _load(_case(tmp_path, entry=""))
    assert "field_responses" not in config.model_dump()
    assert "field_responses" not in config.model_dump_json()
