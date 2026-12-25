"""A history match whose AVO data come from a field surrogate's fields.

The whole composition (``composition.start``) with nothing of the surrogate path patched
out; the build keeps the reference pack of its runs. A stand-in deck simulator writes each member's
``swat`` as the restart's SWAT; a field surrogate, exact on it (affine in the state), is
built on that flow stack; the run's ``[geophysics]`` AVO maps are computed from its predicted
fields by the same forward model a deck run's are. The run forecasts, checks the surrogate
against the deck stack, and resumes bit for bit. No simulator runs.
"""

import dataclasses
import datetime as dt
import hashlib
import json
import shutil
import tomllib
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar, Self, cast

import numpy as np
import pytest
from numpy.typing import NDArray

from apex.core.errors import (
    ConfigError,
    MemberRefusal,
    SimulationError,
    SurrogateFieldError,
    WorkflowError,
)
from apex.core.plugins import (
    case_state_readers,
    model_error_models,
    parameterizations,
    simulators,
    surrogate_models,
)
from apex.core.simulation import MemberInput
from apex.core.surrogates import FieldCorrection, SurrogateInputs, SurrogateParts
from apex.domain.config import HistoryMatchConfig
from apex.domain.observations import DataKey
from apex.domain.reference_pack import reference_pack_arrays, reference_pack_from_arrays
from apex.domain.surrogate import SnapshotSet, SurrogateCaseSection
from apex.services import composition, surrogate_registry, surrogates, validation
from apex.simulation.eclipse_files import EclipseFiles
from apex.simulation.predicted_case import PredictedCase, member_name
from apex.simulation.reference_pack import _digest
from apex.workflows.geophysics import GeophysicsModel
from apex.workflows.predicted_geophysics import PredictedGeophysics
from apex.workflows.surrogate_forecasts import SurrogateCheckFailed, SurrogateForecasting

SHAPE = (4, 3, 3)
N_CELLS = 36
VINTAGE = "2020-07-01"
TRUTH = np.clip(0.5 + 0.1 * np.sin(np.arange(N_CELLS) / 3.0), 0.15, 0.85)


class _Writers:
    write_case: Callable[..., Path]
    write_grid: Callable[..., Path]
    actnum: NDArray[np.bool_] | None = None


_cases = _Writers()


class Flow:
    """A deck simulator stand-in: the member's ``swat`` is the restart's SWAT at VINTAGE."""

    needs_work_dir = True
    extra: ClassVar[dict[str, float]] = {}  # other restart arrays at VINTAGE

    def __init__(self, deck_template_file: str | None = None) -> None:
        pass

    def simulate(self, member: MemberInput) -> Path:
        assert member.work_dir is not None
        active = slice(None) if _cases.actnum is None else _cases.actnum
        swat = np.asarray(member.state["swat"])[active]
        poro = np.broadcast_to(np.asarray(member.state.get("poro", 0.25)), (N_CELLS,))[active]
        restarts = {
            dt.date(2020, 1, 1): {"PRESSURE": 250.0, "SWAT": 0.5, "FLOWATI+": 0.0},
            dt.date.fromisoformat(VINTAGE): {"PRESSURE": 240.0, "SWAT": swat, **self.extra},
        }
        return _cases.write_case(
            member.work_dir / "MODEL",
            SHAPE,
            restarts,
            porosity=poro,
            actnum=_cases.actnum,
        )

    def read(self, case: Path, keys: Sequence[DataKey]) -> NDArray[np.float64]:
        assert all(k.index is None and k.datatype == "SWMEAN" for k in keys)
        reader = EclipseFiles(case)
        return np.full(len(keys), reader.state(reader.times()[-1], ["SWAT"])["SWAT"].mean())

    def clean(self, case: Path) -> None:
        for path in case.parent.glob(f"{case.name}.*"):
            path.unlink()

    def run(self, member: MemberInput, keys: Sequence[DataKey]) -> NDArray[np.float64]:
        case = self.simulate(member)
        values = self.read(case, keys)
        self.clean(case)
        return values


class Affine:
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


@pytest.fixture(autouse=True)
def _plugins(write_case: Callable[..., Path], write_grid: Callable[..., Path]) -> Iterator[None]:
    _cases.write_case, _cases.write_grid, _cases.actnum = write_case, write_grid, None
    simulators.register("test_predicted_flow")(Flow)
    case_state_readers.add("test_predicted_flow", EclipseFiles)
    surrogate_models.register("test_predicted_affine")(Affine)
    try:
        yield
    finally:
        simulators._factories.pop("test_predicted_flow")
        case_state_readers.remove("test_predicted_flow")
        surrogate_models.remove("test_predicted_affine")


GEOPHYSICS = """
[geophysics]
pem = { name = "standard" }
grid_file = "REF.EGRID"
overburden_pressure = { gradient = 22600.0, surface = 101325.0 }

[[geophysics.data]]
kind = "avo"
datatype = "avo"
vintages = ["2020-07-01"]

[geophysics.data.options]
angles = [10, 25]
wavelet = { frequency = 45.0, length = 0.05 }
overburden = { vp = 2450.0, vs = 849.0, density = 2300.0 }
times = { start = 1.62, end = 1.67, step = 0.002 }
"""

FLOW = f"""
[run]
name = "run"
seed = 3

[[state.variables]]
name = "swat"
size = {N_CELLS}
lower = 0.05
upper = 0.95

[prior]
ensemble_size = 50
generator = {{ name = "gaussian", options = {{ mean = 0.5, std = 0.05 }} }}

[observations]
file = "observations.csv"
#FIELDS
[case]
truth_file = "truth.npz"

[simulator]
name = "test_predicted_flow"

[method]
name = "esmda"
options = {{ inflation = [2.0, 2.0] }}
"""


#: The porosity as a second state variable, which the deck writes into its INIT.
POROSITY = f"""
[[state.variables]]
name = "poro"
size = {N_CELLS}
lower = 0.2
upper = 0.3

[prior.variables.poro]
name = "gaussian"
options = {{ mean = 0.25, std = 0.01 }}

[prior]
"""
PORO = np.clip(0.25 + 0.01 * np.cos(np.arange(N_CELLS)), 0.2, 0.3)


def _case(folder: Path, *, porosity: bool = False) -> Path:
    """Write the flow case, the surrogate's build, and the run with [geophysics] AVO data.

    ``porosity``: the porosity is estimated too, so each member's INIT has its own.
    """
    flow = FLOW.replace("\n[prior]\n", POROSITY) if porosity else FLOW
    state = {"swat": TRUTH, **({"poro": PORO} if porosity else {})}
    folder.mkdir(parents=True, exist_ok=True)
    _cases.write_grid(folder / "REF.EGRID", SHAPE, actnum=_cases.actnum)
    truth = Flow().simulate(MemberInput(0, state, folder / "truth"))
    (folder / "observations.csv").write_text(
        f"time,datatype,value,variance\n{VINTAGE},SWMEAN,{float(TRUTH.mean())!r},2.5e-5\n"
    )
    np.savez(folder / "truth.npz", **state)  # type: ignore[arg-type]
    (folder / "flow.toml").write_text(flow.replace("#FIELDS", ""))
    (folder / "build.toml").write_text(f"""
[surrogate]
name = "b"
model = "test_predicted_affine"
output_dir = "build"
seed = 1

[case]
config_file = "flow.toml"
outputs = "observations"
field_cells = {N_CELLS}
fields = ["PRESSURE", "SWAT"]
field_times = ["{VINTAGE}"]

[design]
plan = "prior"
training = 45
held_out = 5
""")
    geophysics = GEOPHYSICS.replace('"REF.EGRID"', f'"{folder / "REF.EGRID"}"')
    raw = tomllib.loads(flow.replace("#FIELDS", "") + geophysics)
    model = composition.build_geophysics(HistoryMatchConfig.model_validate(raw))
    assert model is not None
    fields = ""
    for angle in ("10", "25"):
        n = model.field_sizes()[f"avo_{angle}"]
        keys = [DataKey(VINTAGE, f"avo_{angle}", i) for i in range(n)]
        values = model.forecast(truth, keys)
        np.save(folder / f"avo_{angle}.npy", values)
        variance = float((0.02 * np.abs(values).mean()) ** 2)
        fields += (
            f'\n[[observations.fields]]\ntime = "{VINTAGE}"\ndatatype = "avo_{angle}"\n'
            f'file = "avo_{angle}.npy"\nvariance = {variance!r}\n'
        )
    path = folder / "config.toml"
    path.write_text(
        flow.replace("#FIELDS", fields)
        + geophysics
        + """
[surrogate]
model_file = "build/model/surrogate.json"
outside = "surrogate"
check_every = 1
check_members = 4
"""
    )
    return path


def test_avo_data_from_the_predicted_fields_forecast_check_and_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run's AVO maps are computed by the forward model on the surrogate's fields;
    every check against the deck stack passes, with its errors on both maps below 1e-4; a
    stopped run resumes bit for bit."""
    whole, split = _case(tmp_path / "whole"), _case(tmp_path / "split")
    for folder in (tmp_path / "whole", tmp_path / "split"):
        surrogates.build(folder / "build.toml")
    forecast = PredictedGeophysics.forecast
    members: list[int] = []

    def counted(self: PredictedGeophysics, member_id: int, *args: Any) -> NDArray[np.float64]:  # noqa: ANN401
        members.append(member_id)
        return forecast(self, member_id, *args)

    monkeypatch.setattr(PredictedGeophysics, "forecast", counted)
    result = composition.start(whole)
    assert members  # the maps came from the predicted fields
    run = tmp_path / "whole" / "runs" / "run"
    events = [json.loads(line) for line in (run / "events.jsonl").read_text().splitlines()]
    checks = [e for e in events if e.get("event") == "surrogate_check"]
    assert checks
    assert all(c["passed"] for c in checks)
    # The checks compare the maps with the deck stack's own (from the runs' files).
    for check in checks:
        errors = check["errors"]["history_matching"]
        assert errors["avo_10"] < 1e-4
        assert errors["avo_25"] < 1e-4
    # The posterior is forecast again by the deck stack, every member of it.
    posterior = [e for e in events if e.get("event") == "surrogate_posterior"]
    assert len(posterior) == 1
    final = len(result.history) - 1
    with (
        np.load(run / "checkpoints" / f"full_{final}.npz") as full,
        np.load(run / "checkpoints" / f"iter_{final}.npz") as saved,
    ):
        assert full["requested_ids"].tolist() == saved["member_ids"].tolist()
        np.testing.assert_allclose(full["predicted"], saved["predicted"], rtol=1e-4)
    with np.load(run / "checkpoints" / "iter_0.npz") as saved:
        sources = saved["forecast_source"]
        predicted = saved["predicted"]
    assert (sources == "surrogate").any()
    assert predicted.shape[0] == 1 + 2 * 12  # SWMEAN and two maps of 12 columns
    assert result.history[-1].data_mismatch_mean < result.history[0].data_mismatch_mean

    composition.start(split, max_steps=1)
    resumed = composition.resume(tmp_path / "split" / "runs" / "run")
    assert [h.data_mismatch_mean for h in resumed.history] == [
        h.data_mismatch_mean for h in result.history
    ]
    last = f"iter_{len(result.history) - 1}.npz"
    with (
        np.load(run / "checkpoints" / last) as a,
        np.load(tmp_path / "split" / "runs" / "run" / "checkpoints" / last) as b,
    ):
        for name in a.files:
            np.testing.assert_array_equal(a[name], b[name], err_msg=name)


class Spread(Affine):
    """With a predictive standard deviation, so ``variance_in_errors`` passes the model's own
    refusals."""

    def predict_std(self, inputs: SurrogateInputs, keys: Sequence[DataKey]) -> NDArray[np.float64]:
        return np.full((len(keys), inputs["swat"].shape[1]), 1e-3)


@pytest.mark.parametrize(
    ("option", "message"),
    [
        ('on_check_failure = "refit"', r"was fitted on state fields"),
        ("variance_in_errors = true", r"variance_in_errors with \[geophysics\] data computed"),
    ],
)
def test_a_refit_and_the_variance_are_refused_when_the_run_is_composed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, option: str, message: str
) -> None:
    """As with [[field_responses]]: the checks' runs save no state fields to refit from, and
    the predictive variance is of the model's own outputs, not of the AVO maps; refused when
    the run is composed (apex validate), not after a forecast."""
    surrogate_models.register("test_predicted_spread")(Spread)
    try:
        path = _case(tmp_path)
        build = tmp_path / "build.toml"
        build.write_text(
            build.read_text().replace("test_predicted_affine", "test_predicted_spread")
        )
        surrogates.build(build)
        path.write_text(path.read_text() + option + "\n")
        with pytest.raises(ConfigError, match=message):
            composition.build_run(composition.load_config(path))
    finally:
        surrogate_models.remove("test_predicted_spread")


def _refuse(monkeypatch: pytest.MonkeyPatch, refused: Mapping[int, int]) -> dict[int, int]:
    """Refuse members' own inputs on their predicted cases only, member ``m`` at its
    ``refused[m]``-th forecast and after, as a survey marks its member's own refusal
    (``MemberRefusal``); the deck stack's checks and re-forecast are untouched. Returns
    the forecasts counted per member (clear it to start a new run)."""
    read = GeophysicsModel.forecast_reader
    calls: dict[int, int] = {}

    def refusing(self: GeophysicsModel, reader: Any, keys: Sequence[DataKey]) -> Any:  # noqa: ANN401
        if isinstance(reader, PredictedCase):
            n = calls[reader.member_id] = calls.get(reader.member_id, 0) + 1
            if reader.member_id in refused and n >= refused[reader.member_id]:
                # As a survey plugin marks its member's own refusal (the Survey protocol).
                who = member_name(reader.member_id)
                raise MemberRefusal(f"{who}: porosity beyond the model's range")
        return read(self, reader, keys)

    monkeypatch.setattr(GeophysicsModel, "forecast_reader", refusing)
    return calls


def test_a_member_whose_own_inputs_are_refused_is_dropped_and_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The PI's decision (2026-12-22): a member whose own inputs the forward model refuses
    on the surrogate's path is dropped and reported, as on the deck path, and the others go
    on. Member 7 is refused at the prior's forecast, member 3 at iteration 1's, which is
    checked on every member: the check leaves 3 out (it has no prediction to check), the
    posterior is re-forecast by the simulator without either, and a stopped run resumes bit
    for bit, both still dropped."""
    whole, split = _case(tmp_path / "whole"), _case(tmp_path / "split")
    for folder in (tmp_path / "whole", tmp_path / "split"):
        surrogates.build(folder / "build.toml")
        config = folder / "config.toml"
        config.write_text(config.read_text().replace("check_members = 4", 'check_members = "all"'))
    calls = _refuse(monkeypatch, {7: 1, 3: 2})
    result = composition.start(whole)
    run = tmp_path / "whole" / "runs" / "run"
    events = [json.loads(line) for line in (run / "events.jsonl").read_text().splitlines()]
    refusals = [e for e in events if e.get("event") == "surrogate_member_refused"]
    assert {(e["iteration"], e["member_id"]) for e in refusals} == {(0, 7), (1, 3)}
    assert all(e["reason"] == f"member {e['member_id']}: porosity beyond the model's range"
               for e in refusals)  # fmt: skip
    failed = [e for e in events if e.get("event") == "member_failed"]
    assert {e["member_id"] for e in failed} == {3, 7}
    assert all(e["member_refused"] for e in failed)
    checks = [e for e in events if e.get("event") == "surrogate_check"]
    assert checks
    assert all(c["passed"] for c in checks)
    state = json.loads((run / "state.json").read_text())
    first = next(c for c in state["surrogate"]["checks"] if c["iteration"] == 1)
    assert len(first["members"]) == 48  # every member forecast at iteration 1 but 3
    assert 3 not in first["members"]
    last = len(result.history) - 1
    assert last == 2
    with np.load(run / "checkpoints" / f"iter_{last}.npz") as saved:
        ids = set(saved["member_ids"].tolist())
    assert len(ids) == 48
    assert not {3, 7} & ids
    # The posterior's re-forecast by the deck stack, without the dropped members.
    with np.load(run / "checkpoints" / f"full_{last}.npz") as full:
        assert set(full["requested_ids"].tolist()) == ids
    summary = json.loads((run / "summary.json").read_text())
    reported = summary["surrogate"]["member_refusals"]
    assert [(r["iteration"], r["member_id"]) for r in reported] == [(0, 7), (1, 3)]

    calls.clear()
    composition.start(split, max_steps=1)
    resumed = composition.resume(tmp_path / "split" / "runs" / "run")
    assert [h.data_mismatch_mean for h in resumed.history] == [
        h.data_mismatch_mean for h in result.history
    ]
    other = tmp_path / "split" / "runs" / "run"
    with (
        np.load(run / "checkpoints" / f"iter_{last}.npz") as a,
        np.load(other / "checkpoints" / f"iter_{last}.npz") as b,
    ):
        for name in a.files:
            np.testing.assert_array_equal(a[name], b[name], err_msg=name)
    # Equal but for the model's path (each run has its own build folder).
    kept = json.loads((other / "state.json").read_text())["surrogate"]
    assert kept.pop("original")["identity"] == state["surrogate"].pop("original")["identity"]
    assert kept == state["surrogate"]
    again = json.loads((other / "summary.json").read_text())
    assert again["surrogate"]["member_refusals"] == reported


def test_a_refused_mean_model_stops_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only an ensemble's forecast drops members: GIES's mean model, refused, stops the run
    naming it (never "member -1"), not as a dropped member."""
    path = _case(tmp_path)
    path.write_text(path.read_text().replace(
        'name = "esmda"\noptions = { inflation = [2.0, 2.0] }',
        'name = "gies"\nstrategy = { name = "rlmmac", options = { energy = 1.0 } }\n'
        "schedule = { data_mismatch_tolerance = 1e-9 }\nmax_iterations = 2",
    ))  # fmt: skip
    surrogates.build(tmp_path / "build.toml")
    _refuse(monkeypatch, {-1: 1})
    with pytest.raises(WorkflowError, match="the mean model's own inputs are refused") as error:
        composition.start(path)
    assert "member -1" not in str(error.value)
    assert "forecast whole, never without a member" in str(error.value)


def test_a_switch_to_the_simulator_forgets_the_refusals_it_forecasts_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed check with on_check_failure = "simulator" forecasts the iteration again by
    the simulator, refused members too: their refusals are forgotten, so member 7, refused
    on the surrogate's path at iteration 1, stays in the ensemble and nothing is
    reported."""
    path = _case(tmp_path)
    path.write_text(path.read_text().replace(
        "check_members = 4", 'check_members = 4\non_check_failure = "simulator"'
    ))  # fmt: skip
    surrogates.build(tmp_path / "build.toml")
    _refuse(monkeypatch, {7: 2})  # at iteration 1, the first checked
    exact = Affine.predict

    def off(self: Affine, inputs: SurrogateInputs, keys: Sequence[DataKey]) -> Any:  # noqa: ANN401
        return exact(self, inputs, keys) + 0.5  # fails the first check

    monkeypatch.setattr(Affine, "predict", off)
    result = composition.start(path)
    run = tmp_path / "runs" / "run"
    events = [json.loads(line) for line in (run / "events.jsonl").read_text().splitlines()]
    assert any(e.get("event") == "surrogate_switched" for e in events)
    assert any(e.get("event") == "surrogate_member_refused" for e in events)  # then forgotten
    with np.load(run / "checkpoints" / f"iter_{len(result.history) - 1}.npz") as saved:
        assert 7 in saved["member_ids"].tolist()
    summary = json.loads((run / "summary.json").read_text())
    assert not summary["surrogate"].get("member_refusals")


def test_too_many_refused_members_stop_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Dropped members count against min_success_fraction (0.9) like a simulator's failed
    ones: 10 of 50 refused stop the run."""
    path = _case(tmp_path)
    surrogates.build(tmp_path / "build.toml")
    _refuse(monkeypatch, dict.fromkeys(range(10), 1))
    with pytest.raises(WorkflowError, match=r"only 40 of 50 members") as error:
        composition.start(path)
    # A reason all share is not each member's: what to check is said.
    assert "10 of them were dropped because their own inputs were refused" in str(error.value)
    assert "the prior and bounds of the state variables" in str(error.value)
    assert "the [geophysics] options and the surrogate's reference pack" in str(error.value)


def test_a_failed_check_offers_the_simulator_and_no_refit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run stopped by a check (on_check_failure = "stop") says only what a resume accepts:
    "simulator", and not "refit", which data computed from the predicted fields refuse."""
    path = _case(tmp_path)
    surrogates.build(tmp_path / "build.toml")
    exact = Affine.predict

    def off(self: Affine, inputs: SurrogateInputs, keys: Sequence[DataKey]) -> Any:  # noqa: ANN401
        return exact(self, inputs, keys) + 0.5

    monkeypatch.setattr(Affine, "predict", off)
    with pytest.raises(SurrogateCheckFailed) as error:
        composition.start(path)
    assert 'what to do (on_check_failure = "simulator"), or rebuild' in str(error.value)


def test_a_failure_of_the_surrogate_itself_still_stops_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Told apart by type, not message: a member failure that is not a MemberRefusal (here
    the surrogate's own prediction failing) stops the run; no member is dropped for it."""
    path = _case(tmp_path)
    surrogates.build(tmp_path / "build.toml")

    def failing(self: Affine, inputs: SurrogateInputs, *args: Any) -> Any:  # noqa: ANN401
        raise SimulationError("member 3: porosity beyond the model's range")

    monkeypatch.setattr(Affine, "predict_fields", failing)
    with pytest.raises(WorkflowError, match="the surrogate failed member"):
        composition.start(path)


def test_saturations_beyond_the_limit_stop_the_run_with_a_message_the_user_sees(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The user's decision (2026-12-22): predicted saturations off by more than 0.03 stop
    the run, and the reason reaches the user in plain words, in the CLI's error and in the
    run's events (which a job's record receives): which fault, the worst value and its
    cell, how many cells, why the run stops, and what can be done."""
    from typer.testing import CliRunner

    from apex.cli.main import app

    path = _case(tmp_path)
    surrogates.build(tmp_path / "build.toml")
    fields = Affine.predict_fields

    def wet(
        self: Affine, inputs: SurrogateInputs, names: Sequence[str], times: Sequence[str]
    ) -> dict[str, NDArray[np.float64]]:
        found = fields(self, inputs, names, times)
        if "SWAT" in found:
            found["SWAT"] = found["SWAT"].copy()
            found["SWAT"][0] = 1.2  # the first cell, (1, 1, 1): beyond 1 + 0.03
        return found

    monkeypatch.setattr(Affine, "predict_fields", wet)
    outcome = CliRunner().invoke(app, ["run", str(path), "--no-progress"])
    assert outcome.exit_code == 1, outcome.output
    said = " ".join(outcome.output.split())
    assert "the surrogate's predicted saturations are outside 0 to 1: worst SWAT = 1.2" in said
    assert "in cell (1, 1, 1). 1 of 36 active cells are off by more than 0.03." in said
    assert "Why the run stops:" in said
    assert "What you can do:" in said
    events = [
        json.loads(line)
        for line in (tmp_path / "runs" / "run" / "events.jsonl").read_text().splitlines()
    ]
    failed = [e for e in events if e.get("event") == "run_failed"]
    assert len(failed) == 1
    assert failed[0]["error"].startswith("SurrogateFieldError: member ")
    assert "1 of 36 active cells are off by more than 0.03." in failed[0]["error"]
    assert "What you can do:" in failed[0]["error"]
    # The first remedy runs as the message names it: the build's flow case, without
    # [geophysics] (the stopped run's own case is refused by a check); this toy model's
    # members mostly lie outside its domain, so the share inside is not gated here.
    assert "apex surrogate check MODEL --against FLOW_CASE" in said
    monkeypatch.setattr(Affine, "predict_fields", fields)
    remedy = CliRunner().invoke(
        app,
        ["surrogate", "check", str(tmp_path / "build" / "model" / "surrogate.json"),
         "--against", str(tmp_path / "flow.toml"), "--runs", "3", "--min-inside", "0",
         "--no-progress"],
    )  # fmt: skip
    assert remedy.exit_code == 0, remedy.output


class Limited(Affine):
    """:class:`Affine` that can hold its water saturation within limits (``LimitedFields``).

    ``wet``: its first cell's saturation is then predicted as this, before the limits.
    """

    wet: float | None = None
    skips = False  # the limits leave the first cell alone
    fails = False
    tells = False  # what else its limits hide: counts and extremes of its own

    def __init__(self, swat_limits: Sequence[float] | None = None) -> None:
        super().__init__()
        self.limits = None if swat_limits is None else (swat_limits[0], swat_limits[1])

    def to_arrays(self) -> SurrogateParts:
        own, arrays = super().to_arrays()
        return {**own, "limits": None if self.limits is None else list(self.limits)}, arrays

    @classmethod
    def from_arrays(cls, manifest: Mapping[str, Any], arrays: Mapping[str, Any]) -> Self:
        model = super().from_arrays(manifest, arrays)
        limits = manifest["limits"]
        model.limits = None if limits is None else (limits[0], limits[1])
        return model

    def limited_fields(self) -> tuple[str, ...]:
        return () if self.limits is None else ("SWAT",)

    def field_limits_setting(self, limits: Mapping[str, tuple[float, float]]) -> str:
        assert dict(limits) == {"SWAT": (0.0, 1.0)}  # the saturations it predicts, only
        return "" if self.limits is not None else "swat_limits = [0.0, 1.0]"

    def _raw(self, inputs: SurrogateInputs, times: Sequence[str]) -> NDArray[np.float64]:
        swat = super().predict_fields(inputs, ["SWAT"], times)["SWAT"].copy()
        if self.wet is not None:
            swat[0] = self.wet
        return swat

    def predict_fields(
        self, inputs: SurrogateInputs, names: Sequence[str], times: Sequence[str]
    ) -> dict[str, NDArray[np.float64]]:
        found = super().predict_fields(inputs, names, times)
        if "SWAT" in found:
            raw = self._raw(inputs, times)
            found["SWAT"] = raw if self.limits is None else np.clip(raw, *self.limits)
            if self.skips:
                found["SWAT"][0] = raw[0]
        return found

    def field_corrections(
        self, inputs: SurrogateInputs, names: Sequence[str], times: Sequence[str]
    ) -> dict[str, FieldCorrection]:
        assert self.limits is not None
        assert list(names) == ["SWAT"]
        if self.fails:
            raise RuntimeError("no report today")
        raw = self._raw(inputs, times)
        moved = np.abs(np.clip(raw, *self.limits) - raw)
        cells, largest = np.count_nonzero(moved, axis=(0, 1)), moved.max(axis=(0, 1))
        if not self.tells:
            return {"SWAT": FieldCorrection(cells, largest)}
        return {"SWAT": FieldCorrection(
            cells, largest, counts={"high": np.count_nonzero(raw > 0.58, axis=(0, 1))},
            extremes={"most": raw.max(axis=(0, 1))},
        )}  # fmt: skip


@pytest.fixture
def limited() -> Iterator[None]:
    surrogate_models.register("test_predicted_limited")(Limited)
    try:
        yield
    finally:
        surrogate_models.remove("test_predicted_limited")


def _limited_case(folder: Path, limits: str | None = None) -> Path:
    """The case, its surrogate built with the option ``limits``, no checks in its run."""
    path = _case(folder)
    path.write_text(path.read_text().replace("check_every = 1", "check_every = 0"))
    build = folder / "build.toml"
    options = "" if limits is None else f"\noptions = {{ swat_limits = {limits} }}"
    build.write_text(
        build.read_text().replace('"test_predicted_affine"', f'"test_predicted_limited"{options}')
    )
    surrogates.build(build)
    return path


@pytest.mark.usefixtures("limited")
def test_a_stop_for_saturations_out_of_range_says_how_to_go_on_and_it_works(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run stopped by the bound tells how to turn the surrogate's 0-1 limits on. Followed
    here as it is written: the run then ends, no simulator run is made for the model, and the
    summary says what the limits changed."""
    path = _limited_case(tmp_path)
    monkeypatch.setattr(Limited, "wet", 1.2)
    with pytest.raises(SurrogateFieldError) as stopped:
        composition.start(path)
    said = str(stopped.value)
    assert "worst SWAT = 1.2" in said
    assert "What you can do:" in said
    assert "more than 0.03 off 1: the run still stops for those" in said
    for step in ("turn on its limits of 0 to 1", "a new name (and output_dir", "snapshots_file =",
                 "runs_file = a JSON file", "start a new run"):  # fmt: skip
        assert step in said
    setting = said.split("0 to 1: set ")[1].split(" in the options of the build's")[0]

    with np.load(tmp_path / "build" / "snapshots.npz") as bank:
        ids = bank["run_ids"].tolist()
    (tmp_path / "ids.json").write_text(json.dumps({"training": ids[:45], "held_out": ids[45:]}))
    text = (tmp_path / "build.toml").read_text()
    text = text.replace('name = "b"', 'name = "b2"').replace('"build"', '"limited"')
    model = 'model = "test_predicted_limited"'
    text = text.replace(model, f"{model}\noptions = {{ {setting} }}")
    text = text.replace(
        'plan = "prior"',
        'plan = "snapshots"\nsnapshots_file = "build/snapshots.npz"\nruns_file = "ids.json"',
    )
    (tmp_path / "limited.toml").write_text(text)
    monkeypatch.setattr(Limited, "wet", None)  # the gate judges the model as it was fitted

    def refused(self: Flow, member: MemberInput) -> Path:
        raise AssertionError("a simulator run")

    with monkeypatch.context() as patched:
        patched.setattr(Flow, "simulate", refused)
        surrogates.build(tmp_path / "limited.toml")
    monkeypatch.setattr(Limited, "wet", 1.2)
    again = tmp_path / "again.toml"
    again.write_text(
        path.read_text().replace('name = "run"', 'name = "again"')
        .replace("build/model", "limited/model")
    )  # fmt: skip
    composition.start(again)
    found = json.loads((tmp_path / "runs" / "again" / "summary.json").read_text())["surrogate"]
    total = found["field_corrections"]["SWAT"]
    assert set(total) == {"member_forecasts", "corrected", "cells", "largest"}
    assert total["corrected"] == total["cells"] == total["member_forecasts"] > 0
    assert total["largest"] == pytest.approx(0.2)


@pytest.mark.usefixtures("limited")
def test_a_stop_with_the_limits_on_does_not_advise_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _limited_case(tmp_path, "[0.0, 1.0]")
    monkeypatch.setattr(Limited, "wet", 1.2)
    monkeypatch.setattr(Limited, "skips", True)
    with pytest.raises(SurrogateFieldError, match="are on already, but were not applied") as said:
        composition.start(path)
    assert "turn on" not in str(said.value)


@pytest.mark.usefixtures("limited")
def test_the_summary_adds_up_what_the_limits_changed_and_a_resume_the_same(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With limits on, the totals over the member forecasts are in the summary; a run
    stopped and resumed, one forecast repeated included, has the same totals and posterior;
    without limits nothing is recorded; a failing report is a warning and changes no result.
    What the totals leave out is stated: a failed report's, and those of a run's part from
    before they were recorded. What else the model tells is added up, or its largest kept,
    under the model's names, and is the sum of the events'."""
    monkeypatch.setattr(Limited, "tells", True)
    _limited_case(tmp_path / "off")
    for name in ("whole", "split", "failing", "older"):
        _limited_case(tmp_path / name, "[0.42, 0.58]")  # narrow, so that they act
    composition.start(tmp_path / "off" / "config.toml")
    composition.start(tmp_path / "whole" / "config.toml")
    composition.start(tmp_path / "split" / "config.toml", max_steps=1)
    split = tmp_path / "split" / "runs" / "run"

    # The next forecast is made and counted, then lost before its checkpoint; the resume
    # makes it again.
    record = SurrogateForecasting.record_corrections
    lost: list[int] = []

    def losing(self: SurrogateForecasting, *args: Any) -> None:  # noqa: ANN401
        record(self, *args)
        lost.append(self.field_corrections["SWAT"]["member_forecasts"])
        raise OSError("lost")

    monkeypatch.setattr(SurrogateForecasting, "record_corrections", losing)
    with pytest.raises(OSError, match="lost"):
        composition.resume(split)
    assert lost
    monkeypatch.setattr(SurrogateForecasting, "record_corrections", record)
    composition.resume(split)
    # A run stopped by a version that recorded none: its state holds the evaluations only.
    composition.start(tmp_path / "older" / "config.toml", max_steps=1)
    file = tmp_path / "older" / "runs" / "run" / "state.json"
    state = json.loads(file.read_text())
    before = state["surrogate"].pop("field_corrections")["SWAT"]["member_forecasts"]
    file.write_text(json.dumps(state))
    composition.resume(file.parent)
    monkeypatch.setattr(Limited, "fails", True)
    composition.start(tmp_path / "failing" / "config.toml")

    def summary(name: str) -> dict[str, Any]:
        path = tmp_path / name / "runs" / "run" / "summary.json"
        found: dict[str, Any] = json.loads(path.read_text())["surrogate"]
        return found

    def same_posterior(name: str) -> None:
        folders = [tmp_path / n / "runs" / "run" / "checkpoints" for n in (name, "whole")]
        last = sorted(p.name for p in folders[1].glob("iter_*.npz"))[-1]
        with np.load(folders[0] / last) as a, np.load(folders[1] / last) as b:
            assert set(a.files) == set(b.files)
            for key in a.files:
                np.testing.assert_array_equal(a[key], b[key], err_msg=key)

    assert "field_corrections" not in summary("off")
    assert "field_corrections" not in (tmp_path / "off" / "runs" / "run" / "state.json").read_text()
    total = summary("whole")["field_corrections"]["SWAT"]
    assert total["member_forecasts"] == summary("whole")["evaluations"]
    assert 0 < total["corrected"] <= total["member_forecasts"]
    assert total["cells"] >= total["corrected"]
    assert total["largest"] > 0
    lines = (tmp_path / "whole" / "runs" / "run" / "events.jsonl").read_text().splitlines()
    told = [e["fields"]["SWAT"] for e in map(json.loads, lines)
            if e.get("event") == "surrogate_field_corrections"]  # fmt: skip
    high = [n for e in told for n in e["counts"]["high"]]
    assert len(high) == total["member_forecasts"]
    assert total["counts"] == {"high": {
        "values": sum(high), "members": sum(n > 0 for n in high), "member_forecasts": len(high),
    }}  # fmt: skip
    assert 0 < total["counts"]["high"]["values"] < total["cells"]
    assert total["extremes"] == {"most": max(v for e in told for v in e["extremes"]["most"])}
    assert summary("split")["field_corrections"] == summary("whole")["field_corrections"]
    same_posterior("split")
    assert "field_corrections" not in summary("failing")
    assert summary("failing")["field_corrections_uncounted"] == summary("failing")["evaluations"]
    for name in ("off", "whole", "split"):
        assert "field_corrections_uncounted" not in summary(name)
    older = summary("older")
    assert older["field_corrections_uncounted"] == before > 0
    assert older["field_corrections"]["SWAT"]["member_forecasts"] == older["evaluations"] - before
    same_posterior("older")
    same_posterior("failing")


def _forecasting(*reports: FieldCorrection) -> tuple[SurrogateForecasting, Callable[[], None]]:
    """A run's bookkeeping alone, and a call that records the next report."""
    told = iter(reports)
    run = SurrogateForecasting.__new__(SurrogateForecasting)
    run.field_corrections = {}
    run.active = cast(Any, SimpleNamespace(simulator=SimpleNamespace(
        limited_fields=lambda keys: (("SWAT",), ()),
        field_corrections=lambda inputs, keys: {"GOOD": PLAIN, "SWAT": next(told)},
    )))  # fmt: skip
    return run, lambda: run.record_corrections(dict, [], 1, "ensemble")


PLAIN = FieldCorrection(np.array([0, 2]), np.array([0.0, 0.5]))


def test_what_a_model_tells_is_added_up_with_the_forecasts_it_covers(
    caplog: pytest.LogCaptureFixture,
) -> None:
    more = dataclasses.replace(PLAIN, counts={"n": np.array([3, 0])},
                               extremes={"x": np.array([-2.0, -1.0], np.longdouble)})  # fmt: skip
    run, record = _forecasting(PLAIN, more, more)
    with caplog.at_level("INFO"):
        record()
        plain = {"member_forecasts": 2, "corrected": 1, "cells": 2, "largest": 0.5}
        assert run.field_corrections == {"GOOD": plain, "SWAT": plain}
        told = cast(Any, caplog.records[-1]).fields
        assert told["SWAT"] == {"cells": [0, 2], "largest": [0.0, 0.5]}
        record()
        record()
    assert run.field_corrections["SWAT"] == {
        "member_forecasts": 6, "corrected": 3, "cells": 6, "largest": 0.5,
        "counts": {"n": {"values": 6, "members": 2, "member_forecasts": 4}},
        "extremes": {"x": -1.0},
    }  # fmt: skip
    json.dumps(run.field_corrections)


@pytest.mark.parametrize(
    "more",
    [
        {"counts": {"n": np.array([1, 2, 3])}},
        {"counts": {"n": np.array([0.5, 0.7])}},
        {"counts": {"n": np.array([3, -1])}},
        {"cells": np.array([0, -2])},
        {"counts": None},
        {"extremes": {"x": np.array([1.0, np.nan])}},
        {"extremes": {"x": np.array(1.0)}},
        {"extremes": {"x": np.array([1.0, 2j])}},
    ],
)
def test_a_malformed_report_adds_nothing(
    more: dict[str, Any], caplog: pytest.LogCaptureFixture
) -> None:
    run, record = _forecasting(dataclasses.replace(PLAIN, **more))
    record()
    assert run.field_corrections == {}
    assert "could not be told" in caplog.text


@pytest.mark.usefixtures("limited")
def test_limits_that_cannot_be_told_leave_every_forecast_uncounted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _limited_case(tmp_path, "[0.42, 0.58]")

    def broken(self: Limited) -> tuple[str, ...]:
        raise RuntimeError("no fields today")

    monkeypatch.setattr(Limited, "limited_fields", broken)
    composition.start(path)
    found = json.loads((tmp_path / "runs" / "run" / "summary.json").read_text())["surrogate"]
    assert found["field_corrections_uncounted"] == found["evaluations"] > 0


def _read(folder: Path) -> dict[str, Any]:
    document: dict[str, Any] = json.loads((folder / "surrogate.json").read_text())
    return document


def test_a_build_keeps_what_its_runs_share_in_a_file_its_identity_covers(tmp_path: Path) -> None:
    """The reference pack holds the runs' grid, units, equal INIT arrays and initial state,
    as the deck wrote them, and not what differed; without it the manifest says nothing of
    it, and a changed or missing file is refused."""
    path = _case(tmp_path, porosity=True)
    surrogates.build(tmp_path / "build.toml")
    folder = tmp_path / "build" / "model"
    pack = surrogates.reference_pack(folder / "surrogate.json")
    assert pack is not None
    truth = EclipseFiles(tmp_path / "truth" / "MODEL")
    assert set(pack.statics) == {"DEPTH"}  # every run's PORO is its own
    np.testing.assert_array_equal(pack.statics["DEPTH"], truth.static("DEPTH"))
    assert pack.initial_equal
    first = truth.state(truth.times()[0], ["PRESSURE", "SWAT", "FLOWATI+"])
    assert set(pack.initial) == set(first)
    for name, values in first.items():
        np.testing.assert_array_equal(pack.initial[name], values)
    assert (pack.start, pack.field_times) == ("2020-01-01", (VINTAGE,))
    assert pack.unit_system == truth.unit_system
    assert pack.phases == truth.phases
    for name in ("actnum", "top", "bottom", "centres", "boxes", "volume"):
        np.testing.assert_array_equal(
            getattr(pack.grid, name), getattr(truth.corner_geometry(), name)
        )
    whole = _read(folder)
    assert whole["reference_pack"]["file"] == "surrogate.reference_pack.npz"
    stored = folder / "surrogate.reference_pack.npz"
    data = stored.read_bytes()
    stored.write_bytes(data + b"0")
    with pytest.raises(ConfigError, match="is not the one its manifest"):
        composition.build_run(composition.load_config(path))
    surrogates.build(tmp_path / "build.toml")  # a changed pack is mended, as a missing one is
    assert stored.read_bytes() == data
    stored.unlink()
    with pytest.raises(ConfigError, match="a copied model needs all its files"):
        surrogates.reference_pack(folder / "surrogate.json")
    surrogates.build(tmp_path / "build.toml")  # no run again: the fit, and the pack with it
    assert stored.read_bytes() == data
    assert _read(folder)["reference_pack"] == whole["reference_pack"]

    # The same build without one: the same model, nothing in its manifest or folder.
    build = tmp_path / "build.toml"
    text = build.read_text()
    build.write_text(
        text.replace('output_dir = "build"', 'output_dir = "plain"').replace(
            "field_cells", "reference_pack = false\nfield_cells"
        )
    )
    surrogates.build(build)
    plain = tmp_path / "plain" / "model"
    assert not (plain / "surrogate.reference_pack.npz").exists()
    assert not (tmp_path / "plain" / "reference_pack").exists()
    assert "reference_pack" not in _read(plain)
    assert _read(plain)["arrays"] == whole["arrays"]
    assert surrogates.reference_pack(plain / "surrogate.json") is None
    # Asked of the runs made without a record: refused before a fit, saying why.
    build.write_text(build.read_text().replace("reference_pack = false", "reference_pack = true"))
    with pytest.raises(ConfigError, match="were made without a record for it"):
        surrogates.build(build)


def test_the_pack_takes_round_off_for_one_value_as_the_manifest_does(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A build on an updated ensemble: the pack's record is asked before the snapshots'."""
    _case(tmp_path)
    surrogates.build(tmp_path / "build.toml")
    pack = surrogates.reference_pack(tmp_path / "build" / "model" / "surrogate.json")
    assert pack is not None
    noisy = np.full((1, 40), 0.7)
    noisy[0, ::3] = np.nextafter(0.7, 1.0)
    inputs = {"depth": noisy, "x": np.linspace(0.0, 1.0, 40)[None, :]}
    monkeypatch.setattr(
        surrogates, "collect_pack", lambda *_: SimpleNamespace(pack=pack, reason="")
    )
    config: Any = SimpleNamespace(case=SimpleNamespace(reference_pack=None))
    directory: Any = SimpleNamespace(path=tmp_path / "none")
    case: Any = SimpleNamespace(fields=("SWAT",), field_times=(VINTAGE,))
    snapshots: Any = SimpleNamespace(inputs=inputs, fields=None, field_times=None)
    found = surrogates._collected_pack(config, directory, case, snapshots)
    assert found is not None
    assert found.inputs == ("depth", "x")
    assert list(found.constant_inputs) == ["depth"]
    np.testing.assert_array_equal(found.constant_inputs["depth"], noisy[:, 0])


def test_a_members_own_porosity_comes_from_its_state(tmp_path: Path) -> None:
    """With the porosity estimated, the pack has none: the run is refused, naming the option,
    until [geophysics] static_from_state says which variable gives it; then each member's
    AVO maps are its deck run's (every check below 1e-4)."""
    path = _case(tmp_path, porosity=True)
    surrogates.build(tmp_path / "build.toml")
    with pytest.raises(ConfigError, match=r'static_from_state, e\.g\. { PORO = "poro" }'):
        composition.build_run(composition.load_config(path))
    text = path.read_text()

    def declare(table: str) -> None:
        path.write_text(text.replace(
            "[geophysics]\n", f"[geophysics]\nstatic_from_state = {table}\n"
        ))  # fmt: skip

    for table, message in (
        ('{ PORO = "porosity" }', r"'porosity', which is not a variable the deck reads"),
        ('{ PORO = "poro", DEPTH = "swat" }', "DEPTH was equal in every deck run"),
        ('{ PORRO = "poro" }', "hold no PORRO that differs between the members .*: PORO"),
    ):
        declare(table)
        with pytest.raises(ConfigError, match=message):
            composition.build_run(composition.load_config(path))
    declare('{ poro = "poro" }')
    composition.start(path)
    run = tmp_path / "runs" / "run"
    events = [json.loads(line) for line in (run / "events.jsonl").read_text().splitlines()]
    checks = [e for e in events if e.get("event") == "surrogate_check"]
    assert checks
    for check in checks:
        assert check["passed"]
        errors = check["errors"]["history_matching"]
        assert max(errors["avo_10"], errors["avo_25"]) < 1e-4


def test_a_build_of_chosen_runs_takes_their_record(tmp_path: Path) -> None:
    """Plan ``snapshots``: the pack comes from the record beside the snapshot file, copied as
    the active cells are; a bank kept elsewhere takes it along (``copy_geometry``)."""
    _case(tmp_path)
    surrogates.build(tmp_path / "build.toml")
    bank = tmp_path / "bank"
    surrogates.copy_geometry(tmp_path / "build", bank)
    (bank / "snapshots.npz").write_bytes((tmp_path / "build" / "snapshots.npz").read_bytes())
    (tmp_path / "runs.json").write_text(
        json.dumps({"training": list(range(5, 45)), "held_out": [0, 1, 2]})
    )
    text = (tmp_path / "build.toml").read_text().replace('"build"', '"chosen"')
    head = text[: text.index("[design]")]
    chosen = tmp_path / "chosen.toml"
    chosen.write_text(
        head + '[design]\nplan = "snapshots"\nsnapshots_file = "bank/snapshots.npz"\n'
        'runs_file = "runs.json"\ntraining = 40\nheld_out = 3\n'
    )
    surrogates.build(chosen)
    files = [
        (tmp_path / name / "model" / "surrogate.reference_pack.npz").read_bytes()
        for name in ("build", "chosen")
    ]
    assert files[0] == files[1]
    # Fewer of the bank's fields: the same runs, told by the fields taken.
    chosen.write_text(
        chosen.read_text().replace('["PRESSURE", "SWAT"]', '["SWAT"]').replace("chosen", "fewer")
        .replace("field_cells", "reference_pack = true\nfield_cells")
    )  # fmt: skip
    surrogates.build(chosen)
    fewer = surrogates.reference_pack(tmp_path / "fewer" / "model" / "surrogate.json")
    assert fewer is not None
    assert set(fewer.statics) == {"DEPTH", "PORO"}


def test_configurations_without_static_from_state_keep_their_identities() -> None:
    """The option is absent from a configuration that does not give it, so run identities and
    stack digests stay; a stack's digest never depends on it (deck runs do not read it)."""
    raw = tomllib.loads(FLOW.replace("#FIELDS", "") + GEOPHYSICS)
    config = HistoryMatchConfig.model_validate(raw)
    assert "static_from_state" not in config.model_dump_json()
    raw["geophysics"]["static_from_state"] = {"PORO": "poro"}
    declared = HistoryMatchConfig.model_validate(raw)
    assert "static_from_state" in declared.model_dump_json()
    assert surrogates.case_digest(declared) == surrogates.case_digest(config)


def test_runs_made_without_a_record_are_never_taken_for_the_others(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A build stopped, resumed with reference_pack = false and built again with true: most
    runs have no record, so there is no pack (nor its fit), not the recorded runs' arrays."""
    _case(tmp_path, porosity=True)
    path = tmp_path / "build.toml"
    text = path.read_text()
    surrogates.build(path, max_runs=10)
    path.write_text(text.replace("field_cells", "reference_pack = false\nfield_cells"))
    surrogates.build(path)
    path.write_text(text.replace("field_cells", "reference_pack = true\nfield_cells"))
    with pytest.raises(ConfigError, match="made without a record for it"):
        surrogates.build(path)
    path.write_text(text)
    caplog.set_level("INFO")
    surrogates.build(path)
    assert "40 of 50 runs were not recorded" in caplog.text
    assert surrogates.reference_pack(tmp_path / "build" / "model" / "surrogate.json") is None


def test_a_required_pack_stops_the_build_at_the_first_run_that_gives_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Not after all of them; and without a fit (--runs-only) it is held to as well."""
    _case(tmp_path)
    path = tmp_path / "build.toml"
    text = path.read_text().replace("field_cells", "reference_pack = true\nfield_cells")
    path.write_text(text)
    surrogates.build(path, runs_only=True)
    path.write_text(text.replace('output_dir = "build"', 'output_dir = "second"'))
    runs = []
    simulate = Flow.simulate

    def counted(self: Flow, member: MemberInput) -> Path:
        runs.append(member)
        return simulate(self, member)

    def unreadable(self: EclipseFiles, region: str | None = None) -> frozenset[str]:
        raise ConfigError("these arrays are not read")

    monkeypatch.setattr(Flow, "simulate", counted)
    monkeypatch.setattr(EclipseFiles, "static_names", unreadable)
    with pytest.raises(ConfigError, match="cannot be kept: MODEL: these arrays are not read"):
        surrogates.build(path, runs_only=True)
    assert len(runs) == 1


def _geophysics_errors(run: Path) -> list[float]:
    """Return the errors of the run's checks on the AVO maps, every check passed."""
    events = [json.loads(line) for line in (run / "events.jsonl").read_text().splitlines()]
    checks = [e for e in events if e.get("event") == "surrogate_check"]
    assert checks
    assert all(c["passed"] for c in checks)
    errors = [c["errors"]["history_matching"] for c in checks]
    return [e[name] for e in errors for name in ("avo_10", "avo_25")]


@pytest.mark.parametrize("outside", ["stop", "surrogate"])
def test_a_variable_the_build_did_not_vary_is_refused(tmp_path: Path, outside: str) -> None:
    """The porosity is uncertain in the run and was not in the build: the pack's would stand
    for every member's, and nothing else would tell. With and without static_from_state."""
    _case(tmp_path)
    surrogates.build(tmp_path / "build.toml")
    built = (tmp_path / "build").rename(tmp_path / "kept")
    path = _case(tmp_path, porosity=True)
    built.rename(tmp_path / "build")
    text = path.read_text().replace('outside = "surrogate"', f'outside = "{outside}"')
    for table in ("", 'static_from_state = { PORO = "poro" }\n'):
        path.write_text(text.replace("[geophysics]\n", f"[geophysics]\n{table}"))
        with pytest.raises(
            ConfigError, match="was not trained on poro, which this run's state gives"
        ):
            composition.build_run(composition.load_config(path))


def test_an_input_the_build_held_constant_is_held_to_its_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same value again is right (the pack has the array it gives), so the run agrees with
    the deck; an uncertain one is refused by validate and the start, and by the member's own
    check should one come through."""
    path = _case(tmp_path, porosity=True)
    varied = path.read_text()
    flow = tmp_path / "flow.toml"
    # Clipped to its lower bound in every member.
    change = ("mean = 0.25, std = 0.01", "mean = 0.1, std = 0.001")
    assert change[0] in varied
    flow.write_text(flow.read_text().replace(*change))
    surrogates.build(tmp_path / "build.toml")
    pack = surrogates.reference_pack(tmp_path / "build" / "model" / "surrogate.json")
    assert pack is not None
    assert set(pack.inputs) == {"swat", "poro"}
    assert set(pack.constant_inputs) == {"poro"}
    np.testing.assert_array_equal(pack.constant_inputs["poro"], np.full(N_CELLS, 0.2))
    # An earlier layout lacks those values, so it is refused rather than left unchecked.
    arrays = reference_pack_arrays(pack)
    with pytest.raises(ValueError, match=r"layout 1, not 2: delete the file and build"):
        reference_pack_from_arrays({**arrays, "format": np.array(1)})
    path.write_text(varied.replace(*change))
    config = composition.load_config(path)
    plan = validation.plan(config, composition.build_run(config), None)
    assert "every run of the surrogate's build had one value of poro" in "\n".join(plan.warnings)
    composition.start(path)
    assert max(_geophysics_errors(tmp_path / "runs" / "run")) < 1e-4
    path.write_text(varied.replace('name = "run"', 'name = "varied"'))
    found = validation.validate_history_match(path)
    assert not found.valid
    assert "had one value of poro, which this run estimates" in found.errors[0]
    assert "give every member the build's value (poro: 0.2;" in found.errors[0]
    with pytest.raises(ConfigError, match="had one value of poro"):
        composition.start(path)
    monkeypatch.setattr(surrogates, "_held_inputs", lambda *args, **kwargs: None)
    with pytest.raises(SurrogateFieldError, match="its poro is not the one value every deck run"):
        composition.start(path)


def test_an_input_the_run_does_not_give_is_refused(tmp_path: Path) -> None:
    """The build had one poro in every run; the run's deck has its own, not told: refused
    by validate and at the start, with the value to give, and by the member's own check."""
    path = _case(tmp_path, porosity=True)
    flow = tmp_path / "flow.toml"
    flow.write_text(flow.read_text().replace("mean = 0.25, std = 0.01", "mean = 0.1, std = 0.001"))
    # More digits than a short print has: the value stated is the one the run accepts.
    flow.write_text(flow.read_text().replace("lower = 0.2", "lower = 0.21376543"))
    surrogates.build(tmp_path / "build.toml")
    without = _case(tmp_path / "other")
    config = without.read_text().replace(
        "build/model/surrogate.json", str(tmp_path / "build" / "model" / "surrogate.json")
    )
    without.write_text(config)
    said = r"trained with poro as inputs.*held these at one value.*poro: 0\.21376543\. A .*'file'"
    with pytest.raises(ConfigError, match=said):
        composition.build_run(composition.load_config(without))
    with pytest.raises(ConfigError, match=said):
        composition.start(without)
    pack = surrogates.reference_pack(tmp_path / "build" / "model" / "surrogate.json")
    model = composition.build_geophysics(composition.load_config(path))
    assert pack is not None
    assert model is not None
    with pytest.raises(SurrogateFieldError, match="it is given no poro"):
        PredictedGeophysics(model, pack)._hold_constant(3, {"swat": TRUTH})


def test_a_build_recorded_with_an_earlier_layout_gives_its_pack_again(tmp_path: Path) -> None:
    """The layout refusal's advice, on what the earlier version wrote: its pack and its runs'
    record of layout 1. Delete the pack, build again (no run is made), run."""
    path = _case(tmp_path)
    surrogates.build(tmp_path / "build.toml")
    record, model = tmp_path / "build" / "reference_pack", tmp_path / "build" / "model"
    pack = model / "surrogate.reference_pack.npz"
    old = {"format": np.array(1), "inputs": np.array((), dtype=np.str_),
           "constant_inputs": np.array((), dtype=np.str_)}  # fmt: skip
    with np.load(record / "reference.npz") as data:
        arrays = {n: data[n] for n in data.files} | old
    np.savez(record / "reference.npz", **arrays)
    digests = {n: _digest(v) for n, v in old.items()}
    # All but one: a build resumed by this version has records of both.
    for file in sorted(record.glob("run_*.json"))[1:]:
        document = json.loads(file.read_text())
        document["arrays"] |= digests
        file.write_text(json.dumps(document))
    with np.load(pack) as data:
        kept = {str(n): data[f"a{i}"] for i, n in enumerate(data["names"])} | old
    names = sorted(kept)
    np.savez(pack, names=np.array(names), **{f"a{i}": kept[n] for i, n in enumerate(names)})
    manifest = model / "surrogate.json"
    text = json.loads(manifest.read_text())
    text["reference_pack"]["sha256"] = hashlib.sha256(pack.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(text))
    with pytest.raises(ConfigError, match="layout 1, not 2: delete the file"):
        composition.start(path)
    pack.unlink()
    runs = sorted(record.glob("run_*.json"))
    surrogates.build(tmp_path / "build.toml")
    assert sorted(record.glob("run_*.json")) == runs  # none made
    composition.start(path)
    assert max(_geophysics_errors(tmp_path / "runs" / "run")) < 1e-4


def test_each_constant_value_is_held_whatever_the_others_size(tmp_path: Path) -> None:
    """A small value beside a large one is held too; single precision's rounding passes."""
    path = _case(tmp_path)
    surrogates.build(tmp_path / "build.toml")
    pack = surrogates.reference_pack(tmp_path / "build" / "model" / "surrogate.json")
    model = composition.build_geophysics(composition.load_config(path))
    assert pack is not None
    assert model is not None
    known = np.array([1000.0, 1e-4, 0.0])
    held = PredictedGeophysics(model, dataclasses.replace(pack, constant_inputs={"k": known}))
    held._hold_constant(3, {"k": known.astype(np.float32), "swat": TRUTH})
    for other in ([1000.0, 9e-4, 0.0], [1000.0, 1e-4, 1e-3], [1001.0, 1e-4, 0.0], [1000.0]):
        with pytest.raises(SurrogateFieldError, match="its k is not the one value"):
            held._hold_constant(3, {"k": np.array(other)})


class _Offset:
    """``r = theta`` on SWMEAN, from the member's own parameter; none on the maps."""

    state_variable = "nn_params"
    n_params = 1

    def fit(self, observations: object) -> None:
        pass

    def residual_keys(self, keys: Sequence[DataKey]) -> list[DataKey]:
        return []

    def fit_prior(self, prior: Mapping[str, Any]) -> dict[str, NDArray[np.float64]]:
        return {"none": np.zeros(1)}

    def use_prior_fit(self, arrays: Mapping[str, NDArray[np.float64]]) -> None:
        pass

    def input_residuals(
        self, state: Mapping[str, Any], theta: NDArray[np.float64], keys: Sequence[DataKey]
    ) -> NDArray[np.float64]:
        assert "nn_params" not in state
        return np.array([float(theta[0]) if k.datatype == "SWMEAN" else 0.0 for k in keys])


def test_model_error_with_maps_from_predicted_fields(tmp_path: Path) -> None:
    """The model error's parameter is no input the surrogate lacks: the run goes through, its
    well datum is g + theta by the closed form, and its maps are the deck stack's."""
    path = _case(tmp_path)
    surrogates.build(tmp_path / "build.toml")
    path.write_text(
        path.read_text().replace(
            "\n[prior]\n",
            '\n[[state.variables]]\nname = "nn_params"\nsize = 1\n\n[prior.variables.nn_params]\n'
            'name = "gaussian"\noptions = { mean = 0.0, std = 0.01 }\n\n[prior]\n',
        )
        + '\n[model_error]\nname = "test_offset"\n'
    )
    model_error_models.register("test_offset")(_Offset)
    try:
        composition.start(path)
    finally:
        model_error_models.remove("test_offset")
    run = tmp_path / "runs" / "run"
    assert max(_geophysics_errors(run)) < 1e-4
    with np.load(run / "checkpoints" / "iter_0.npz") as saved:
        state, predicted = saved["state"], saved["predicted"]
    assert state.shape[0] == N_CELLS + 1
    assert np.ptp(state[-1]) > 0
    np.testing.assert_allclose(predicted[0], state[:N_CELLS].mean(axis=0) + state[-1], rtol=1e-6)


def test_a_pack_lost_in_mending_is_warned_of(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Its file changed and the runs' record gone: the rebuilt model has none, said aloud."""
    _case(tmp_path)
    surrogates.build(tmp_path / "build.toml")
    pack = tmp_path / "build" / "model" / "surrogate.reference_pack.npz"
    pack.write_bytes(pack.read_bytes() + b"0")
    shutil.rmtree(tmp_path / "build" / "reference_pack")
    caplog.clear()
    surrogates.build(tmp_path / "build.toml")
    said = [r for r in caplog.records if "which the earlier model had" in r.getMessage()]
    assert [r.levelname for r in said] == ["WARNING"]


class _Halved:
    """``poro``, half of the state's ``latent``."""

    variables = ("latent",)
    outputs = ("poro",)

    def properties(self, state: Mapping[str, NDArray[np.float64]]) -> dict[str, Any]:
        return {"poro": 0.5 * np.asarray(state["latent"])}


def test_a_porosity_from_a_parameterization_reaches_the_maps(tmp_path: Path) -> None:
    """static_from_state names the property the deck reads, not the state's variable."""
    path = _case(tmp_path, porosity=True)
    np.savez(tmp_path / "truth.npz", swat=TRUTH, latent=2.0 * PORO)
    for name in ("config.toml", "flow.toml"):
        file = tmp_path / name
        file.write_text(
            file.read_text()
            .replace('name = "poro"', 'name = "latent"')
            .replace("prior.variables.poro", "prior.variables.latent")
            .replace("lower = 0.2\nupper = 0.3", "lower = 0.4\nupper = 0.6")
            .replace("mean = 0.25, std = 0.01", "mean = 0.5, std = 0.02")
            .replace("[observations]\n", '[[parameterizations]]\nname = "test_halved"\n\n'
                     "[observations]\n", 1)
        )  # fmt: skip
    parameterizations.register("test_halved")(_Halved)
    try:
        surrogates.build(tmp_path / "build.toml")
        text = path.read_text()
        declared = "[geophysics]\nstatic_from_state = {{ PORO = {!r} }}\n"
        path.write_text(text.replace("[geophysics]\n", declared.format("latent")))
        with pytest.raises(ConfigError, match="'latent', which is not a variable the deck reads"):
            composition.build_run(composition.load_config(path))
        path.write_text(text.replace("[geophysics]\n", declared.format("poro")))
        composition.start(path)
    finally:
        parameterizations.remove("test_halved")
    assert max(_geophysics_errors(tmp_path / "runs" / "run")) < 1e-4


def test_a_grid_with_inactive_cells_and_the_members_own_porosity(tmp_path: Path) -> None:
    """The state covers the grid, the deck's files its active cells: the whole run agrees."""
    _cases.actnum = np.ones(N_CELLS, dtype=bool)
    _cases.actnum[[1, 17, 30]] = False
    path = _case(tmp_path, porosity=True)
    surrogates.build(tmp_path / "build.toml")
    pack = surrogates.reference_pack(tmp_path / "build" / "model" / "surrogate.json")
    assert pack is not None
    assert (pack.n_cells, pack.n_active) == (N_CELLS, N_CELLS - 3)
    text = path.read_text()
    path.write_text(
        text.replace("[geophysics]\n", '[geophysics]\nstatic_from_state = { PORO = "poro" }\n')
    )
    composition.start(path)
    assert max(_geophysics_errors(tmp_path / "runs" / "run")) < 1e-4


def test_the_pack_of_a_build_by_folds_stopped_and_resumed_and_of_a_registered_copy(
    tmp_path: Path,
) -> None:
    """Every run trains and is recorded; a build stopped and resumed gives the same bytes; a
    registered version carries its pack, which serves a run."""
    path = _case(tmp_path)
    build = tmp_path / "build.toml"
    text = build.read_text().replace(
        "training = 45\nheld_out = 5", 'training = 45\nvalidation = "folds"\nfolds = 9'
    )
    build.write_text(text)
    surrogates.build(build)
    build.write_text(text.replace('"build"', '"stopped"'))
    surrogates.build(build, max_runs=10)
    surrogates.build(build)
    names = ("surrogate.json", "surrogate.npz", "surrogate.reference_pack.npz")
    for name in names:
        whole, stopped = (tmp_path / d / "model" / name for d in ("build", "stopped"))
        assert whole.read_bytes() == stopped.read_bytes(), name
    version = surrogate_registry.register(tmp_path / "build", tmp_path / "registry", "m")
    (copied,) = (tmp_path / "registry").rglob("surrogate.json")
    assert version is not None
    path.write_text(
        path.read_text().replace('"build/model/surrogate.json"', json.dumps(str(copied)))
    )
    shutil.rmtree(tmp_path / "build")
    composition.build_run(composition.load_config(path))


@pytest.mark.parametrize("ended", ["removed", "kept", "switched"])
def test_a_run_is_not_refused_for_a_refit_it_will_not_make(tmp_path: Path, ended: str) -> None:
    """A complete run (its resume state removed, or kept as older runs keep it) returns its
    result, and one the simulator took over goes on; a run still to forecast is refused,
    saying where to change the option."""
    _case(tmp_path)
    surrogates.build(tmp_path / "build.toml")
    path = tmp_path / "wells.toml"
    path.write_text(
        (tmp_path / "flow.toml").read_text() + '\n[surrogate]\n'
        'model_file = "build/model/surrogate.json"\noutside = "surrogate"\n'
    )  # fmt: skip
    if ended == "kept":
        path.write_text(path.read_text() + "\n[output]\nkeep_resume_state = true\n")
    result = composition.start(path, max_steps=1 if ended == "switched" else None)
    if ended == "switched":
        state = tmp_path / "runs" / "run" / "state.json"
        saved = json.loads(state.read_text())
        saved["surrogate"]["switched_at"] = 1
        state.write_text(json.dumps(saved))
    config = tmp_path / "runs" / "run" / "config.json"
    document = json.loads(config.read_text())
    where = document.get("config", document)
    where["surrogate"]["on_check_failure"] = "refit"
    config.write_text(json.dumps(document))
    again = composition.resume(tmp_path / "runs" / "run")
    assert again.complete
    before = [h.data_mismatch_mean for h in result.history]
    assert [h.data_mismatch_mean for h in again.history][: len(before)] == before
    text = path.read_text().replace("\n[output]\nkeep_resume_state = true\n", "")
    path.write_text(text + 'on_check_failure = "refit"\n')
    with pytest.raises(ConfigError, match=r"fitted again without them; .* in its config\.json"):
        composition.build_run(composition.load_config(path))


class Lacking(Affine):
    """Has not every field for updated members (``core.surrogates.WorkflowRefuser``)."""

    lacks: ClassVar[set[str]] = set()
    asked: ClassVar[list[tuple[str, ...]]] = []

    def refuses_workflow(self, workflow: str, fields: tuple[str, ...]) -> str | None:
        assert workflow == "history_matching"
        self.asked.append(fields)
        none = sorted(self.lacks & set(fields))
        return f"it has no {none[0]} for updated members" if none else None


def test_a_model_that_refuses_the_fields_the_survey_reads_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Asked for what the survey reads of the model; other fields are no reason to refuse."""
    monkeypatch.setattr(Lacking, "asked", [])
    monkeypatch.setattr(Lacking, "lacks", {"TRACER"})  # predicted, and read by no survey
    monkeypatch.setattr(Flow, "extra", {"TRACER": 0.1})
    surrogate_models.register("test_predicted_lacking")(Lacking)
    try:
        path = _case(tmp_path)
        build = tmp_path / "build.toml"
        build.write_text(
            build.read_text()
            .replace("test_predicted_affine", "test_predicted_lacking")
            .replace('"SWAT"]', '"SWAT", "TRACER"]')
        )
        surrogates.build(build)
        config = composition.load_config(path)
        composition.build_run(config)
        assert Lacking.asked[0] == ()
        assert set(Lacking.asked[-1]) == {"PRESSURE", "SWAT"}
        monkeypatch.setattr(Lacking, "lacks", {"SWAT"})
        with pytest.raises(ConfigError, match="history matching: it has no SWAT for updated"):
            composition.build_run(config)
    finally:
        surrogate_models.remove("test_predicted_lacking")


def test_the_plan_says_when_nothing_compares_the_maps(tmp_path: Path) -> None:
    """Two updates and check_every = 3: only the posterior's forecast shows their error."""
    path = _case(tmp_path)
    surrogates.build(tmp_path / "build.toml")
    text = path.read_text()

    def warnings() -> str:
        config = composition.load_config(path)
        return "\n".join(validation.plan(config, composition.build_run(config), None).warnings)

    assert "no check of this run will" not in warnings()
    path.write_text(text.replace("check_every = 1", "check_every = 3"))
    assert "no check of this run will (check_every = 3, and the run has at most 2" in warnings()
    path.write_text(text.replace("check_every = 1", "check_every = 0"))
    assert "no check of this run will (check_every = 0)" in warnings()


def test_the_plan_says_when_static_from_state_is_not_used() -> None:
    """The surrogate answers the maps itself: the option has no effect there."""
    raw = tomllib.loads(FLOW.replace("#FIELDS", "") + GEOPHYSICS)
    raw["geophysics"]["static_from_state"] = {"PORO": "poro"}
    raw["surrogate"] = {"model_file": "m.json"}
    config = HistoryMatchConfig.model_validate(raw)
    own = cast(Any, SimpleNamespace(simulator=SimpleNamespace(geophysics=None)))
    (note,) = surrogates.geophysics_notes(config, own, 3)
    assert "static_from_state is not used" in note


def test_an_unset_reference_pack_is_not_written_to_a_configuration() -> None:
    """An earlier version of APEX, which does not know the option, can then read it."""
    section = SurrogateCaseSection(config_file=Path("case.toml"), outputs="observations")
    assert "reference_pack" not in section.model_dump_json()
