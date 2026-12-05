"""``kernel_rbf``'s well inputs on planted block states.

The features are ``pg_lstm``'s (the same reader): every feature at every block a well
perforates at any report time, 0 where not perforated then; the report time as one more
input; one kernel per well with a weight vector per output type; shut wells as
``pg_lstm``'s. The in-memory evaluation of iteration 0 (from the inputs the forecast saved)
must equal what a worker computes from the case's states.
"""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from apex.core.simulation import InitializedModel, MaskingModel
from apex.domain.observations import DataKey, ObservationSet
from apex.simulation.model_error import RESIDUAL_PREFIX, well_features
from apex.workflows.kernel_model_error import KernelRBFModel

# Report steps 1..4; P1 perforates blocks 1 and 2, block 2 only from step 3; P1 shut at 2.
SCHEDULE = """\
COMPDAT
'P1' 1 1 1 1 OPEN /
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
COMPDAT
'P1' 2 1 1 1 OPEN /
/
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
STEPS = [1, 2, 3, 4]
OUTPUTS = {"P1": ("WOPR", "WBHP", "WWCT"), "I1": ("WBHP",)}
N_CP = 15


def _keys() -> list[DataKey]:
    return [DataKey(d, f"{o}:{w}") for d in DATES for w, outs in OUTPUTS.items() for o in outs]


def _observations() -> ObservationSet:
    keys = _keys()
    return ObservationSet(keys, np.linspace(1.0, 2.0, len(keys)), np.ones(len(keys)))


def _model(tmp_path: Path, **options: object) -> KernelRBFModel:
    path = tmp_path / "Hist"
    path.write_text(SCHEDULE)
    model = KernelRBFModel(schedule_file=path, report_steps=STEPS, producers=["P1"],
                           injectors=["I1"], report_dates=DATES, n_centres=N_CP,
                           **options)  # type: ignore[arg-type]  # fmt: skip
    model.fit(_observations())
    return model


class _States:
    """Planted block states at three cells (i = 1, 2, 3), as ``CaseFiles`` reads them."""

    label = "planted case"

    def __init__(self, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.statics = {n: rng.uniform(1, 2, 3) for n in
                        ("DX", "DY", "DZ", "PERMX", "PERMY", "PERMZ", "PORO")}  # fmt: skip
        self.statics["DX"] = np.full(3, 50.0)  # a uniform grid: no spread (dropped)
        self.dynamics = [{n: rng.uniform(0.1, 1, 3) for n in
                          ("PRESSURE", "SOIL", "SWAT", "OIL_DEN", "WAT_DEN")}
                         for _ in STEPS]  # fmt: skip
        self.bhp = rng.uniform(0.5, 1.5, len(STEPS))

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


def _initialized(
    model: KernelRBFModel, members: int = 12
) -> tuple[list[_States], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Initialize from planted iteration-0 'forecasts': the inputs read through the worker path."""
    observations = _observations()
    states = [_States(seed) for seed in range(members)]
    init_keys = model.initialization_keys(observations.keys)
    zero = np.zeros(model.n_params)
    inputs = np.column_stack([model.state_residuals(s, zero, init_keys) for s in states])
    simulated = np.random.default_rng(99).uniform(0.5, 2.5, (observations.n_data, members))
    prior = np.zeros((model.n_params, members))
    result = model.initialize(
        observations, observations.keys, simulated, inputs, prior, np.random.default_rng(5)
    )
    return states, simulated, inputs, np.asarray(result.parameters)


def test_the_layout_follows_the_wells_blocks(tmp_path: Path) -> None:
    model = _model(tmp_path)
    assert isinstance(model, InitializedModel)
    assert isinstance(model, MaskingModel)
    # P1: 12 features x 2 blocks + the time input, 3 outputs; I1: 12 x 1 + 1, 1 output.
    assert model.n_params == N_CP * (3 + 25) + N_CP * (1 + 13)
    keys = model.initialization_keys(_keys())
    assert len(keys) == len(DATES) * (24 + 12)
    assert keys[0] == DataKey(DATES[0], f"{RESIDUAL_PREFIX}X0:P1")
    assert model.residual_keys(_keys())[0] == DataKey(DATES[0], f"{RESIDUAL_PREFIX}WOPR:P1")


def test_block_inputs_time_and_lags(tmp_path: Path) -> None:
    model = _model(tmp_path, lags=1)
    well = model.wells[0]
    features = well_features(_States(), model.wells, STEPS)[0]
    # Block 2 is perforated only from step 3: its features are 0 before.
    blocks = features.reshape(4, 12, 2)
    assert np.all(blocks[:2, :, 1] == 0)
    assert np.all(blocks[2:, 3, 1] != 0)
    x = model._block_inputs(well, features, "well_blocks")
    assert x.shape == (4, 24 * 2 + 1)
    np.testing.assert_array_equal(x[:, :24], features)
    np.testing.assert_array_equal(x[1:, 24:48], features[:-1])  # one lag
    np.testing.assert_array_equal(x[0, 24:48], 0)
    np.testing.assert_allclose(x[:, -1], [0.25, 0.5, 0.75, 1.0])


def test_block_means_are_kh_weighted_over_the_open_blocks(tmp_path: Path) -> None:
    model = _model(tmp_path, inputs="well_block_means")
    well = model.wells[0]
    states = _States()
    features = well_features(states, model.wells, STEPS)[0]
    x = model._block_inputs(well, features, "well_block_means")
    assert x.shape == (4, 13)
    kh = np.sqrt(states.statics["PERMX"] * states.statics["PERMY"]) * states.statics["DZ"]
    blocks = features.reshape(4, 12, 2)
    np.testing.assert_allclose(x[0, :12], blocks[0, :, 0])  # one open block
    w = kh[:2] / kh[:2].sum()
    np.testing.assert_allclose(x[3, :12], blocks[3] @ w)
    # The means fit the allocation of well_block_means.
    assert model.n_params == N_CP * (3 + 13) + N_CP * (1 + 13)


def test_the_mask_is_per_well_and_per_output(tmp_path: Path) -> None:
    model = _model(tmp_path)
    keys = _keys()
    mask = model.parameter_mask(keys)
    p1 = slice(0, N_CP * 28)
    wopr = [i for i, k in enumerate(keys) if k.datatype == "WOPR:P1"]
    i1 = [i for i, k in enumerate(keys) if k.datatype == "WBHP:I1"]
    assert not mask[p1][:, i1].any()  # P1's parameters never reach I1's data
    assert mask[:N_CP, wopr].all()  # c of WOPR
    assert not mask[N_CP : 3 * N_CP, wopr].any()  # c of WBHP, WWCT
    assert mask[3 * N_CP : 28 * N_CP, wopr].all()  # P1's scales
    assert mask[28 * N_CP :, i1].all()


@pytest.mark.parametrize("inputs", ["well_blocks", "well_block_means"])
def test_in_memory_iteration_0_equals_the_workers_residuals(tmp_path: Path, inputs: str) -> None:
    """The workflow's re-evaluation and a worker's reading of the states agree exactly."""
    model = _model(tmp_path, inputs=inputs, locality_threshold=0.0)
    states, simulated, inputs_rows, parameters = _initialized(model)
    keys = [*_keys(), *model.residual_keys(_keys())]
    memory = model.initialized_residuals(_observations(), simulated, inputs_rows, parameters, keys)
    for j, s in enumerate(states):
        np.testing.assert_allclose(model.state_residuals(s, parameters[:, j], keys), memory[:, j])
    # Shut wells: P1's rates are 0 at its shut step 2, its WBHP is not.
    for i, key in enumerate(keys):
        if key.time == DATES[1] and key.datatype in ("WOPR:P1", "WWCT:P1"):
            assert np.all(memory[i] == 0)
        if key.time == DATES[1] and key.datatype == "WBHP:P1":
            assert np.all(memory[i] != 0)


def test_constant_axes_are_dropped_and_their_rows_stay_zero(tmp_path: Path) -> None:
    model = _model(tmp_path, locality_threshold=0.0)
    _, _, _, parameters = _initialized(model)
    record_axes = model._init[0].axes  # type: ignore[index]
    # DX (feature 0) is uniform: slot 0 (block 1, always open) is dropped; slot 1 (block 2,
    # 0 until it opens) is not.
    assert 0 not in record_axes
    assert 1 in record_axes
    beta = model.groups[0].layout.scale_rows(parameters[model.groups[0].rows])
    assert np.all(beta[0] == 0)
    assert np.all(beta[1] != 0)


def test_a_failing_locality_check_falls_back_to_block_means(tmp_path: Path) -> None:
    model = _model(tmp_path, locality_threshold=1e9)
    states, simulated, inputs_rows, parameters = _initialized(model)
    assert model.mode == "well_block_means"
    keys = _keys()
    memory = model.initialized_residuals(_observations(), simulated, inputs_rows, parameters, keys)
    np.testing.assert_allclose(
        model.state_residuals(states[3], parameters[:, 3], keys), memory[:, 3]
    )
    # The allocation keeps its size; the scale rows past the means' 13 axes stay 0.
    beta = model.groups[0].layout.scale_rows(parameters[model.groups[0].rows])
    assert np.all(beta[13:] == 0)
    # A model rebuilt from the arrays evaluates the same.
    again = _model(tmp_path, locality_threshold=1e9)
    again.use_initialization(model._arrays())
    assert again.mode == "well_block_means"
    np.testing.assert_allclose(
        again.state_residuals(states[3], parameters[:, 3], keys), memory[:, 3]
    )


def test_observed_and_simulated_inputs_get_data_coordinates(tmp_path: Path) -> None:
    """Decision 3's options: d_obs (and the summary's g) as inputs, kNN data coordinates."""
    model = _model(tmp_path, observed=True, locality_threshold=0.0)
    assert model.n_data_coordinates == 1
    states, simulated, inputs_rows, parameters = _initialized(model)
    assert model._init[0].centres.shape[-1] == model._init[0].axes.size  # type: ignore[index]
    keys = _keys()
    memory = model.initialized_residuals(_observations(), simulated, inputs_rows, parameters, keys)
    np.testing.assert_allclose(
        model.state_residuals(states[1], parameters[:, 1], keys), memory[:, 1]
    )


def test_uninitialized_residuals_are_zero_only_at_zero_parameters(tmp_path: Path) -> None:
    from apex.core.errors import SimulationError

    model = _model(tmp_path)
    zero = np.zeros(model.n_params)
    np.testing.assert_array_equal(model.state_residuals(_States(), zero, _keys()), 0.0)
    with pytest.raises(SimulationError, match="not initialized"):
        model.state_residuals(_States(), zero + 1.0, _keys())
