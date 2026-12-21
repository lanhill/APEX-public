"""``kernel_rbf``'s control-aware correction.

Planted block states with summary vectors, so nothing is simulated: the options refused,
the corrected outputs within their bounds whatever the parameters, the start that
reproduces each member's anchor observation from its own ``g`` (and its clip record), the
in-memory iteration 0 equal to the workers' residuals, the same correction as ``pg_lstm``'s
for the same shifts, and the parameter mask checked by finite differences.
"""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from apex.core.errors import SimulationError
from apex.domain.observations import DataKey, ObservationSet
from apex.simulation.model_error import ONE_ATMOSPHERE
from apex.workflows.kernel_model_error import KernelRBFModel, _Context
from apex.workflows.model_error import PGLSTMModel

# pg_lstm's control-aware schedule: P1's liquid target 100, shut at step 2, then 80.
SCHEDULE = """\
COMPDAT
'P1' 1 1 1 1 OPEN /
'P1' 2 1 1 1 OPEN /
'I1' 3 1 1 1 OPEN /
/
WCONHIST
'P1' 'OPEN' 'ORAT' 60 40 0 3* 2000 /
/
WCONINJH
'I1' 'WATER' 'OPEN' 100 /
/
TSTEP
1 /
WCONHIST
'P1' 'STOP' 'ORAT' 0 0 /
/
TSTEP
10 /
WCONHIST
'P1' 'OPEN' 'ORAT' 50 30 /
/
DATES
1 'FEB' 2000 /
/
DATES
1 'MAR' 2000 /
/
"""
DATES = ("2000-01-02", "2000-01-12", "2000-02-01", "2000-03-01")
STEPS = [1, 2, 3, 4]
OUTPUTS = {"P1": ("WOPR", "WBHP", "WWCT"), "I1": ("WBHP",)}
FLOOR = ONE_ATMOSPHERE["field"]
TARGET = (100.0, 0.0, 80.0, 80.0)
N_CP = 12
OPTIONS: dict[str, object] = {
    "correction": "control_aware",
    "output_scale": "none",
    "inputs": "well_block_means",
    "block_weights": "equal",
    "init_layout": "consistent",
    "n_centres": N_CP,
    "locality_threshold": 0.0,
}


def _keys() -> list[DataKey]:
    return [DataKey(d, f"{o}:{w}") for d in DATES for w, outs in OUTPUTS.items() for o in outs]


def _observations(floor_opr: float = 20.0) -> ObservationSet:
    values = {"WOPR": 40.0, "WBHP": 1500.0, "WWCT": 0.5}
    # P1 is shut at the second report time; at the floor (the third) its oil rate is below
    # T (1 - y_wct) = 40, so a shift of the liquid rate's share reaches it.
    shut = {
        f"WOPR:P1@{DATES[1]}": 0.0,
        f"WWCT:P1@{DATES[1]}": 0.0,
        f"WOPR:P1@{DATES[2]}": floor_opr,
    }
    keys = _keys()
    data = [
        shut.get(f"{k.datatype}@{k.time}", values[k.datatype.split(":")[0]]) for k in keys
    ]  # fmt: skip
    return ObservationSet(keys, np.array(data), np.ones(len(keys)))


def _model(tmp_path: Path, *, fit: bool = True, **options: object) -> KernelRBFModel:
    path = tmp_path / "Hist"
    path.write_text(SCHEDULE)
    model = KernelRBFModel(schedule_file=path, report_steps=STEPS, producers=["P1"],
                           injectors=["I1"], report_dates=DATES,
                           **{**OPTIONS, **options})  # type: ignore[arg-type]  # fmt: skip
    if model.control_aware:
        model.use_history_settings("field", ["LRAT"])
    if fit:
        model.fit(_observations())
    return model


class _States:
    """Planted block states and summary vectors: P1 on its target, shut, at the floor."""

    label = "planted case"

    def __init__(self, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.statics = {n: rng.uniform(1, 2, 3) for n in
                        ("DX", "DY", "DZ", "PERMX", "PERMY", "PERMZ", "PORO")}  # fmt: skip
        self.dynamics = [{n: rng.uniform(0.1, 1, 3) for n in
                          ("PRESSURE", "SOIL", "SWAT", "OIL_DEN", "WAT_DEN")}
                         for _ in STEPS]  # fmt: skip
        wct = rng.uniform(0.2, 0.8, 4)
        wct[1] = 0.0
        # Step 1 on its target 100, 2 shut, 3 at the floor (it cannot make 80), 4 on 80
        # within target_tolerance but not exactly (as a simulator's rates may be).
        opr = [TARGET[0] * (1 - wct[0]), 0.0, rng.uniform(5, 15),
               TARGET[3] * (1 - wct[3]) * (1 - 5e-4)]  # fmt: skip
        self.vectors = {
            ("WOPR", "P1"): opr,
            ("WWCT", "P1"): list(wct),
            ("WBHP", "P1"): [rng.uniform(1800, 2200), 2300.0, FLOOR, rng.uniform(1600, 2000)],
            ("WBHP", "I1"): list(rng.uniform(2500, 2800, 4)),
        }

    def active(self, block: tuple[int, int, int]) -> int:
        return block[0] - 1

    def static(self, name: str) -> NDArray[np.float64]:
        return self.statics[name]

    def restart(self, step: int) -> dict[str, NDArray[np.float64]]:
        return self.dynamics[step - 1]

    def wbhp(self, well: str, step: int) -> float:
        return self.well_vector("WBHP", well, step) / 2000.0  # small inputs

    def well_vector(self, keyword: str, well: str, step: int) -> float:
        return float(self.vectors[(keyword, well)][step - 1])

    def report_dates(self, steps: Sequence[int]) -> list[str]:
        return [DATES[s - 1] for s in steps]


def _initialized(
    model: KernelRBFModel, members: int = 10, observations: ObservationSet | None = None
) -> tuple[list[_States], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], dict]:  # type: ignore[type-arg]
    """Initialize from planted iteration-0 forecasts, read through the worker path."""
    observations = _observations() if observations is None else observations
    states = [_States(seed) for seed in range(members)]
    init_keys = model.initialization_keys(observations.keys)
    zero = np.zeros(model.n_params)
    inputs = np.column_stack([model.state_residuals(s, zero, init_keys) for s in states])
    simulated = np.array(
        [
            [
                s.well_vector(k.datatype.split(":")[0], k.datatype.split(":")[1],
                              DATES.index(k.time) + 1)
                for s in states
            ]
            for k in observations.keys
        ]
    )  # fmt: skip
    prior = np.zeros((model.n_params, members))
    result = model.initialize(
        observations, observations.keys, simulated, inputs, prior, np.random.default_rng(5)
    )
    return states, simulated, inputs, np.asarray(result.parameters), dict(result.record)


def _corrected(
    model: KernelRBFModel, states: _States, theta: NDArray[np.float64]
) -> dict[str, NDArray[np.float64]]:
    keys = _keys()
    r = model.state_residuals(states, theta, keys)
    y: dict[str, list[float]] = {}
    for key, value in zip(keys, r, strict=True):
        output, _, well = key.datatype.partition(":")
        step = DATES.index(key.time) + 1
        y.setdefault(key.datatype, []).append(states.well_vector(output, well, step) + value)
    return {k: np.array(v) for k, v in y.items()}


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"inputs": "state", "datatypes": ["WOPR"], "input_size": 2}, "well data"),
        ({"output_scale": "observed"}, "output_scale = 'none'"),
        ({"observed": True}, "observed = true is refused"),
        ({"start_clip": 1.0}, "start_clip"),
        ({"bound_scale_wbhp": 0.0}, "bound_scale_wbhp"),
        ({"bound_scale_wbhp_injector": 25.0}, "bound_scale_wbhp_injector"),
        ({"producer_data": ["WWCT", "WBHP"]}, "WOPR with its WWCT"),
        ({"injector_data": ["WWIR"]}, "corrects a injector's"),
        ({"correction": "additive", "bound_scale_wbhp_injector": 0.1}, "no effect"),
    ],
)
def test_unsupported_options_are_refused(
    tmp_path: Path, options: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _model(tmp_path, fit=False, **options)


def test_the_deck_must_be_a_deck_simulators(tmp_path: Path) -> None:
    model = _model(tmp_path, fit=False)
    assert model.needs_case_summary
    with pytest.raises(ValueError, match="not one of opm_flow, eclipse"):
        model.check_simulator("geos", {})
    assert {("WOPR", "P1"), ("WWCT", "P1"), ("WBHP", "I1")} <= set(model.summary_vectors)
    additive = _model(tmp_path, fit=False, correction="additive", output_scale="observed")
    additive.check_simulator("geos", {})  # reads nothing
    assert not additive.needs_case_summary


def test_unreachable_observations_are_refused(tmp_path: Path) -> None:
    model = _model(tmp_path, fit=False)
    observations = _observations()
    values = observations.values.copy()
    values[_keys().index(DataKey(DATES[0], "WWCT:P1"))] = 7.0
    with pytest.raises(ValueError, match="no corrected value can reach it"):
        model.fit(ObservationSet(observations.keys, values, observations.variances))


@pytest.mark.parametrize("scale", [1.0, 30.0])
def test_the_corrected_outputs_keep_the_bounds_and_the_target(tmp_path: Path, scale: float) -> None:
    """Whatever the parameters: water cut in [0, 1], the liquid rate on its target (or
    below it at the floor), BHP at or above the floor, the injector's BHP above 0, a shut
    producer's rates as simulated."""
    model = _model(tmp_path)
    states, _, _, parameters, _ = _initialized(model)
    rng = np.random.default_rng(3)
    for j, s in enumerate(states):
        theta = parameters[:, j] + rng.normal(0, scale, model.n_params) * (parameters[:, j] != 0)
        y = _corrected(model, s, theta)
        wct, opr, bhp = y["WWCT:P1"], y["WOPR:P1"], y["WBHP:P1"]
        assert np.all((wct >= 0) & (wct <= 1))
        np.testing.assert_allclose(opr[[0, 3]], np.array(TARGET)[[0, 3]] * (1 - wct[[0, 3]]))
        assert opr[2] <= TARGET[2] * (1 - wct[2]) + 1e-9
        assert opr[1] == 0  # shut: as simulated
        assert wct[1] == 0
        assert bhp[2] == pytest.approx(FLOOR)  # at the floor: as simulated
        assert np.all(bhp >= FLOOR - 1e-9)
        assert np.all(y["WBHP:I1"] > 0)


def test_the_start_reproduces_each_members_anchor(tmp_path: Path) -> None:
    """With a negligible anchor_b and bounds no target reaches, each member's k at its
    anchor is the target, so its corrected value there is the observation. At the floor the
    oil rate's target is its share of the liquid room ``T (1 - y_wct)``, taken at the
    observed water cut: the share is reproduced, the rate itself where the water cut is."""
    model = _model(
        tmp_path,
        anchor_b=1e-12,
        bound_scale_wopr=5.0,
        bound_scale_wwct=5.0,
        bound_scale_wbhp=5.0,
        bound_scale_wbhp_injector=5.0,
    )
    states, _, _, parameters, record = _initialized(model)
    observed = dict(zip(_observations().keys, _observations().values, strict=True))
    clip = record["start_clip"]
    assert set(clip) == {"WOPR", "WWCT", "WBHP"}
    assert all(e["anchors_clipped"] == 0 for e in clip.values())
    assert all(e["anchors"] > 0 for e in clip.values())
    assert not record["unanchored"]  # every output has a reachable observation
    assert model._init is not None
    reproduced = 0
    for g, (group, init) in enumerate(zip(model.groups, model._init, strict=True)):
        datums = [k for k in observed if (f := model._group_of(k)) and f[0] == g]
        for k_out, output in enumerate(group.outputs):
            for j, (datum, source) in enumerate(init.anchors[k_out]):
                assert datum >= 0
                assert source == j  # anchor = "member": its own datum
                key = datums[datum]
                y = _corrected(model, states[j], parameters[:, j])
                t = DATES.index(key.time)
                if output == "WOPR":
                    assert t == 2  # the only oil rate a shift acts on: at the floor
                    wct_obs = observed[DataKey(key.time, "WWCT:P1")]
                    share = y["WOPR:P1"][t] / (TARGET[t] * (1 - y["WWCT:P1"][t]))
                    assert share == pytest.approx(observed[key] / (TARGET[t] * (1 - wct_obs)))
                else:
                    assert y[key.datatype][t] == pytest.approx(observed[key], rel=1e-6)
                reproduced += 1
    assert reproduced == sum(len(g.outputs) for g in model.groups) * len(states)


def test_the_start_counts_the_anchors_it_clips(tmp_path: Path) -> None:
    """The default WBHP bound (0.05) is far below the planted ln(1500 / ~2000): every
    producer BHP target is clipped to start_clip, and counted."""
    model = _model(tmp_path)
    _, _, _, _, record = _initialized(model)
    bhp = record["start_clip"]["WBHP"]
    assert bhp["anchors"] > 0
    assert bhp["anchors_clipped"] == bhp["anchors"]
    assert bhp["targets_clipped"] <= bhp["targets"]


def test_an_output_with_no_target_has_no_anchor_in_the_clip_record(tmp_path: Path) -> None:
    """The oil rate at the floor observed at the whole liquid room (a share of 1, no logit
    shift reaches it): WOPR has no target for any member, so it is unanchored and counts
    no anchors (each member's anchor is (-1, -1), not a datum of another output). The
    water cut's bound is wide, so its target is reached and not clipped."""
    model = _model(tmp_path, fit=False, bound_scale_wwct=5.0)
    observations = _observations(floor_opr=40.0)
    model.fit(observations)
    _, _, _, _, record = _initialized(model, observations=observations)
    assert record["unanchored"] == {"P1": ["WOPR"]}
    assert record["start_clip"]["WOPR"]["anchors"] == 0
    assert record["start_clip"]["WOPR"]["anchors_clipped"] == 0
    assert model._init is not None
    group = next(i for i, g in enumerate(model.groups) if "WOPR" in g.outputs)
    k_out = model.groups[group].outputs.index("WOPR")
    np.testing.assert_array_equal(model._init[group].anchors[k_out], -1)


def test_the_oil_rates_target_at_the_floor_takes_the_water_cut_reached(tmp_path: Path) -> None:
    """Where the water cut's target is clipped, the member's water cut does not reach the
    observed one; the oil rate's target at the floor is its share of the liquid room at
    the water cut reached, so the two starts together give the observed oil rate."""
    model = _model(tmp_path, bound_scale_wwct=0.01, bound_scale_wopr=5.0)
    states, simulated, inputs, _, _ = _initialized(model)
    observations = _observations()
    context = _Context(model, observations, simulated, inputs)
    values, clipped = model._start_targets(context, observations.keys)
    transform = model._deck().transform
    wct, opr = DataKey(DATES[2], "WWCT:P1"), DataKey(DATES[2], "WOPR:P1")
    observed = dict(zip(observations.keys, observations.values, strict=True))
    assert np.count_nonzero(clipped[wct]) >= 5  # the narrow bound: most members' clipped
    for j in range(len(states)):
        shifts = {
            "WWCT:P1": np.where(np.arange(4) == 2, 0.01 * np.tanh(values[wct][j]), 0.0),
            "WOPR:P1": np.where(np.arange(4) == 2, 5.0 * np.tanh(values[opr][j]), 0.0),
        }
        g = context.base(j)
        y = g["WOPR:P1"] + transform.residuals(g, shifts, "test")["WOPR:P1"]
        assert y[2] == pytest.approx(observed[opr], rel=1e-9)


def test_in_memory_iteration_0_equals_the_workers_residuals(tmp_path: Path) -> None:
    model = _model(tmp_path)
    states, simulated, inputs, parameters, _ = _initialized(model)
    keys = [*_keys(), *model.residual_keys(_keys())]
    memory = model.initialized_residuals(_observations(), simulated, inputs, parameters, keys)
    for j, s in enumerate(states):
        np.testing.assert_allclose(model.state_residuals(s, parameters[:, j], keys), memory[:, j])


def test_before_its_initialization_the_model_corrects_nothing(tmp_path: Path) -> None:
    """Iteration 0 is forecast before the initialization: r = 0 at every key, also for an
    oil rate on its target whose liquid rate is within target_tolerance of the target but
    not on it, where the transform at zero shifts would give T (1 - g_wct) instead of g.
    The in-memory re-evaluation adds the initialized r to that forecast (the defect of
    48b31f23: its stored y was g + r0 + r)."""
    model = _model(tmp_path)
    keys = [*_keys(), *model.residual_keys(_keys())]
    inputs = model.initialization_keys(_keys())
    for seed in range(5):
        values = model.state_residuals(_States(seed), np.zeros(model.n_params), keys)
        np.testing.assert_array_equal(values, 0.0)
        # The iteration-0 inputs are still read: g at the MEC:G rows, as simulated.
        rows = model.state_residuals(_States(seed), np.zeros(model.n_params), inputs)
        for key, value in zip(inputs, rows, strict=True):
            if ":G:" in key.datatype:
                output, _, well = key.datatype.rpartition(":G:")[2].partition(":")
                step = DATES.index(key.time) + 1
                assert value == _States(seed).well_vector(output, well, step)
    with pytest.raises(SimulationError, match="not initialized"):
        model.state_residuals(_States(0), np.ones(model.n_params), keys)


def test_iteration_0s_corrected_forecast_is_g_plus_r(tmp_path: Path) -> None:
    """The workflow's in-memory iteration 0: y = (the workers' forecast) + r, so y - r = g."""
    model = _model(tmp_path)
    observations = _observations()
    states = [_States(seed) for seed in range(10)]
    zero = np.zeros(model.n_params)
    forecast = np.column_stack(
        [
            np.array([s.well_vector(k.datatype.split(":")[0], k.datatype.split(":")[1],
                                    DATES.index(k.time) + 1) for k in observations.keys])
            + model.state_residuals(s, zero, observations.keys)
            for s in states
        ]
    )  # fmt: skip
    _, simulated, inputs, parameters, _ = _initialized(model)
    np.testing.assert_array_equal(forecast, simulated)  # iteration 0 forecast = g
    r = model.initialized_residuals(observations, simulated, inputs, parameters,
                                    observations.keys)  # fmt: skip
    for j, s in enumerate(states):
        y = _corrected(model, s, parameters[:, j])
        for i, key in enumerate(observations.keys):
            t = DATES.index(key.time)
            assert forecast[i, j] + r[i, j] == pytest.approx(y[key.datatype][t], rel=1e-12)


def test_the_correction_is_pg_lstms_for_the_same_shifts(tmp_path: Path) -> None:
    """The kernel and the network differ only in what computes the shift: pg_lstm's own
    control-aware residuals of the kernel's shifts are the kernel model's."""
    model = _model(tmp_path)
    states, _, _, parameters, _ = _initialized(model)
    path = tmp_path / "Hist"
    network = PGLSTMModel(schedule_file=path, report_steps=STEPS, producers=["P1"],
                          injectors=["I1"], hidden_size=2, correction="control_aware",
                          report_dates=DATES)  # fmt: skip
    network.use_history_settings("field", ["LRAT"])
    from apex.algorithms.model_error.control_aware import bounded_shift

    transform = model._deck().transform
    for j, s in enumerate(states[:3]):
        shifts = {}
        for g, group in enumerate(model.groups):
            assert group.well is not None
            grid = model._grid(g)
            base = model._block_inputs(group.well, _features(model, s)[g], model.mode)
            times = [model._time(k) for k in grid]
            x = model._datum_inputs(g, grid, base[times], [])
            k = model._group_kernel(g, grid, x, parameters[:, j]).reshape(len(DATES), -1)
            for i, output in enumerate(group.outputs):
                shifts[f"{output}:{group.name}"] = bounded_shift(
                    k[:, i], transform.bound_scale(group.well, output)
                )
        expected = network.control_aware_residuals(s, shifts)
        r = model.state_residuals(s, parameters[:, j], _keys())
        for key, value in zip(_keys(), r, strict=True):
            assert value == expected[key.datatype][DATES.index(key.time)]


def _features(model: KernelRBFModel, states: _States) -> list[NDArray[np.float64]]:
    from apex.simulation.model_error import well_features

    return well_features(states, model.wells, model.report_steps, model.phases)


def test_the_mask_covers_the_water_cuts_weights_for_the_oil_rate(tmp_path: Path) -> None:
    """Every parameter that changes a datum (by finite differences) is in the mask, and a
    WOPR datum's mask holds the WWCT weights."""
    model = _model(tmp_path)
    states, _, _, parameters, _ = _initialized(model)
    keys = _keys()
    mask = model.parameter_mask(keys)
    theta = parameters[:, 0]
    base = model.state_residuals(states[0], theta, keys)
    for p in np.flatnonzero(theta != 0):
        step = np.zeros_like(theta)
        step[p] = 1e-4 * max(1.0, abs(theta[p]))
        changed = model.state_residuals(states[0], theta + step, keys) != base
        assert not np.any(changed & ~mask[p]), f"parameter {p} acts outside its mask"
    group = model.groups[0]  # P1
    wopr = keys.index(DataKey(DATES[0], "WOPR:P1"))
    wct = group.outputs.index("WWCT")
    rows = slice(group.start + wct * N_CP, group.start + (wct + 1) * N_CP)
    assert mask[rows, wopr].all()
