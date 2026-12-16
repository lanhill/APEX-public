"""``pg_lstm``'s causal mask, saved inputs and report dates.

The mask is checked against finite differences through the model's own forward pass
(``well_residuals``): a parameter moves a datum exactly where the mask says, with every
residual kept (``shut_wells = "ignore"``) and a superset of the moved data with shut wells
zeroed. Inputs are planted block states, so nothing is simulated.
"""

import dataclasses
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from apex.core.errors import ConfigError, SimulationError
from apex.core.simulation import MaskingModel
from apex.domain.observations import DataKey, ObservationSet
from apex.simulation.model_error import INPUT_PREFIX, RESIDUAL_PREFIX
from apex.workflows.model_error import PGLSTMModel, physics_input_statistics

# Report steps 1..4: TSTEP 1 10 (steps 1, 2), then two DATES (steps 3, 4); P1 shut at step 2.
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
STEPS = [1, 2, 3, 4]
OUTPUTS = {"P1": ("WOPR", "WBHP", "WWCT"), "I1": ("WBHP",)}


def _model(tmp_path: Path, **options: object) -> PGLSTMModel:
    path = tmp_path / "Hist"
    path.write_text(SCHEDULE)
    model = PGLSTMModel(schedule_file=path, report_steps=STEPS, producers=["P1"],
                        injectors=["I1"], hidden_size=3, **options)  # type: ignore[arg-type]  # fmt: skip
    keys = _keys()
    model.fit(ObservationSet(keys, np.linspace(1.0, 2.0, len(keys)), np.ones(len(keys))))
    return model


def _keys(dates: Sequence[str] = DATES) -> list[DataKey]:
    return [DataKey(d, f"{o}:{w}") for d in dates for w, outs in OUTPUTS.items() for o in outs]


class _States:
    """Planted block states at three cells (i = 1, 2, 3), as ``CaseFiles`` reads them."""

    label = "planted case"

    def __init__(self, seed: int = 0, dates: Sequence[str] = DATES) -> None:
        rng = np.random.default_rng(seed)
        self.dates = list(dates)
        self.statics = {n: rng.uniform(1, 2, 3) for n in
                        ("DX", "DY", "DZ", "PERMX", "PERMY", "PERMZ", "PORO")}  # fmt: skip
        self.dynamics = [{n: rng.uniform(0.1, 1, 3) for n in
                          ("PRESSURE", "SOIL", "SWAT", "OIL_DEN", "WAT_DEN")}
                         for _ in STEPS]  # fmt: skip
        self.bhp = rng.uniform(0.5, 1.5, len(STEPS))  # small inputs: no saturated gate

    def active(self, block: tuple[int, int, int]) -> int:
        return block[0] - 1

    def static(self, name: str) -> NDArray[np.float64]:
        return self.statics[name]

    def restart(self, step: int) -> dict[str, NDArray[np.float64]]:
        return self.dynamics[step - 1]

    def wbhp(self, well: str, step: int) -> float:
        return float(self.bhp[step - 1])

    def report_dates(self, steps: Sequence[int]) -> list[str]:
        return [self.dates[s - 1] for s in steps]


@pytest.mark.parametrize("cell", ["lstm", "gru"])
@pytest.mark.parametrize("shut_wells", ["ignore", "zero"])
def test_the_mask_is_where_each_parameter_moves_the_data(
    tmp_path: Path, shut_wells: str, cell: str
) -> None:
    """Finite differences through the forward pass: nothing moves outside the mask.

    The mask is the structure, a superset of the moved data where the sensitivity is zero
    for other reasons (exact in the sense: false only where it is
    zero). Every output layer's pairs are moved exactly. Of the LSTM's, at the first report
    time ``h_0 = c_0 = 0``, so the recurrent weights and the forget gate move nothing; at
    later times all but a rounding coincidence move. With shut wells zeroed a shut step's
    rates do not move at all, while the mask keeps them.
    """
    model = _model(tmp_path, report_dates=DATES, causal_mask=True, shut_wells=shut_wells, cell=cell)
    assert isinstance(model, MaskingModel)
    assert model.masks_parameters
    keys = _keys()
    mask = model.parameter_mask(keys)
    assert mask.shape == (model.n_params, len(keys))
    states = _States()
    # Small weights and a large bump: no gate saturates, so a float32 change is visible.
    theta = np.random.default_rng(3).normal(0.0, 0.1, model.n_params)
    base = model.state_residuals(states, theta, keys)
    moved = np.zeros_like(mask)
    for p in range(model.n_params):
        bumped = theta.copy()
        bumped[p] += 0.5
        moved[p] = model.state_residuals(states, bumped, keys) != base
    assert not np.any(moved & ~mask)
    lstm = np.zeros(model.n_params, dtype=bool)
    for network, part in zip(model.networks, model.network_slices, strict=True):
        h = network.hidden_size
        gates = 4 if cell == "lstm" else 3  # a GRU has three (the MEC revision's baseline)
        assert network.recurrent_params == gates * h * (network.input_size + h) + 2 * gates * h
        lstm[part.start : part.start + network.recurrent_params] = True
    shut = np.array([k.time == DATES[1] and k.datatype in ("WOPR:P1", "WWCT:P1") for k in keys])
    later = np.array([k.time != DATES[0] for k in keys]) & ~(shut & (shut_wells == "zero"))
    np.testing.assert_array_equal(mask[~lstm], moved[~lstm] | (mask[~lstm] & ~later & shut))
    unmoved_later = (mask & ~moved)[np.ix_(lstm, later)]
    assert unmoved_later.sum() <= 0.002 * mask[np.ix_(lstm, later)].sum()
    if shut_wells == "zero":
        assert mask[:, shut].any()
        assert not moved[:, shut].any()


def test_the_mask_takes_any_subset_and_names_a_key_off_the_dates(tmp_path: Path) -> None:
    model = _model(tmp_path, report_dates=DATES, causal_mask=True)
    keys = [*_keys(), DataKey(DATES[0], "FOPR"), DataKey(DATES[0], "WOPR:P9")]
    full = model.parameter_mask(keys)
    assert not full[:, -2:].any()  # a field datum and another well's: no parameter's
    chosen = list(range(len(keys) - 1, -1, -2))
    np.testing.assert_array_equal(model.parameter_mask([keys[i] for i in chosen]),
                                  full[:, chosen])  # fmt: skip
    with pytest.raises(ValueError, match="not at one of the report dates"):
        model.parameter_mask([DataKey("2000-01-05", "WOPR:P1")])


def test_the_options_default_to_the_published_model(tmp_path: Path) -> None:
    """Without them the model declares no mask and answers only the residual keys."""
    model = _model(tmp_path)
    assert not model.masks_parameters
    keys = _keys()
    assert model.residual_keys(keys) == [DataKey(k.time, RESIDUAL_PREFIX + k.datatype)
                                         for k in keys]  # fmt: skip
    states, theta = _States(), np.random.default_rng(0).normal(0, 0.1, model.n_params)
    dated = _model(tmp_path, report_dates=DATES)
    np.testing.assert_array_equal(model.state_residuals(states, theta, keys),
                                  dated.state_residuals(states, theta, keys))  # fmt: skip


@pytest.mark.parametrize(
    ("options", "match"),
    [({"causal_mask": True}, "causal_mask needs report_dates"),
     ({"save_inputs": True}, "save_inputs needs report_dates"),
     ({"report_dates": DATES[:3]}, "4 increasing dates"),
     ({"report_dates": (DATES[1], DATES[0], *DATES[2:])}, "4 increasing dates"),
     ({"report_dates": ("2000-01-02", "x", "y", "z")}, "must be ISO dates")],
)  # fmt: skip
def test_bad_report_dates_are_refused(
    tmp_path: Path, options: dict[str, object], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        _model(tmp_path, **options)


def test_the_saved_inputs_are_the_networks_inputs(tmp_path: Path) -> None:
    model = _model(tmp_path, report_dates=DATES, save_inputs=True)
    keys = _keys()
    answered = model.residual_keys(keys)
    inputs = [k for k in answered if k.datatype.startswith(RESIDUAL_PREFIX + INPUT_PREFIX)]
    sizes = [n.input_size for n in model.networks]
    assert len(inputs) == len(DATES) * sum(sizes)
    states = _States()
    theta = np.random.default_rng(0).normal(0, 0.1, model.n_params)
    values = model.state_residuals(states, theta, answered)
    features = dict(zip(["P1", "I1"], model.features(states), strict=True))
    for key, value in zip(answered, values, strict=True):
        if key in inputs:
            j, _, well = key.datatype.removeprefix(RESIDUAL_PREFIX + INPUT_PREFIX).partition(":")
            assert value == features[well][DATES.index(key.time), int(j)]
    # The residuals themselves are those of the model without the option.
    plain = _model(tmp_path, report_dates=DATES)
    n = len(keys)
    np.testing.assert_array_equal(values[:n], plain.state_residuals(states, theta, answered[:n]))


def test_a_case_reporting_other_dates_is_refused(tmp_path: Path) -> None:
    model = _model(tmp_path, report_dates=DATES, causal_mask=True)
    shifted = _States(dates=(*DATES[:3], "2000-03-02"))
    with pytest.raises(SimulationError, match="not report_dates"):
        model.state_residuals(shifted, np.zeros(model.n_params), _keys())


# ---------------------------------------------------------------- inputs


class _OwnStates(_States):
    def well_vector(self, keyword: str, well: str, step: int) -> float:
        return float(len(keyword) * step + len(well))


def _statistics(tmp_path: Path, model: PGLSTMModel) -> Path:
    path = tmp_path / "stats.npz"
    arrays = {}
    for w in model.wells:
        n = w.n_features(model.phases)
        arrays[f"{w.name}:mean"] = np.arange(n, dtype=float)
        arrays[f"{w.name}:std"] = np.linspace(0.5, 2.0, n)
        arrays[f"{w.name}:own_mean"] = np.full(len(w.outputs), 3.0)
        arrays[f"{w.name}:own_std"] = np.full(len(w.outputs), 2.0)
    np.savez(path, **arrays)  # type: ignore[arg-type]
    return path


def test_noise_and_time_keep_the_physics_size_and_ignore_the_member(tmp_path: Path) -> None:
    physics = _model(tmp_path)
    stats = _statistics(tmp_path, physics)
    noise = _model(tmp_path, inputs="noise", inputs_statistics_file=stats, inputs_seed=4)
    time = _model(tmp_path, inputs="time", inputs_statistics_file=stats)
    assert noise.n_params == physics.n_params == time.n_params
    one, other = _States(seed=1), _States(seed=2)
    for model in (noise, time):
        first, second = model.features(one), model.features(other)
        for a, b in zip(first, second, strict=True):
            np.testing.assert_array_equal(a, b)  # the same for every member
    # Time: a ramp in every slot whose mean and std over the report times are the slot's
    # physics ones, exactly (the review: sqrt(3) would give 5 % too much).
    stored = np.load(stats)
    x = time.features(one)[0]
    np.testing.assert_allclose(x.mean(axis=0), stored["P1:mean"], atol=1e-12)
    np.testing.assert_allclose(x.std(axis=0), stored["P1:std"], rtol=1e-12)
    ramp = (x - stored["P1:mean"]) / stored["P1:std"]
    assert np.all(np.diff(ramp, axis=0) > 0)  # increasing in time
    np.testing.assert_allclose(ramp, ramp[:, :1] * np.ones_like(ramp), atol=1e-12)  # one shape
    # Noise: static slots constant in time, dynamic slots not; seeded.
    well = noise.wells[0]
    blocks = len(well.blocks)
    xn = noise.features(one)[0]
    static = np.arange(xn.shape[1]) // blocks < 7
    assert np.all(xn[:, static] == xn[:1, static])
    assert not np.all(xn[:, ~static] == xn[:1, ~static])
    again = _model(tmp_path, inputs="noise", inputs_statistics_file=stats, inputs_seed=4)
    np.testing.assert_array_equal(again.features(one)[0], xn)
    reseeded = _model(tmp_path, inputs="noise", inputs_statistics_file=stats, inputs_seed=5)
    assert not np.array_equal(reseeded.features(one)[0], xn)


def test_shuffled_permutes_the_physics_inputs_report_times(tmp_path: Path) -> None:
    physics, shuffled = _model(tmp_path), _model(tmp_path, inputs="shuffled", inputs_seed=7)
    states = _States(seed=3)
    for x, y in zip(physics.features(states), shuffled.features(states), strict=True):
        assert sorted(map(tuple, x)) == sorted(map(tuple, y))  # the same rows, reordered
    rows = physics.features(states)[1]
    import zlib

    perm = np.random.default_rng([7, zlib.crc32(b"I1")]).permutation(len(STEPS))
    np.testing.assert_array_equal(shuffled.features(states)[1], rows[perm])


def test_standardized_is_the_physics_inputs_per_slot_z_score(tmp_path: Path) -> None:
    physics = _model(tmp_path)
    stats = _statistics(tmp_path, physics)
    standardized = _model(tmp_path, inputs="standardized", inputs_statistics_file=stats)
    assert standardized.n_params == physics.n_params  # the same network sizes
    states = _States(seed=5)
    stored = np.load(stats)
    for w, x, z in zip(
        physics.wells, physics.features(states), standardized.features(states), strict=True
    ):
        mean, std = stored[f"{w.name}:mean"], stored[f"{w.name}:std"]
        np.testing.assert_allclose(z, (x - mean) / std, rtol=1e-14, atol=0.0)
    # Padding (well_features' zeros for a block not perforated at a time, or inactive: every
    # feature of the block 0) stays 0, not -mean / std; a lone 0 of a perforated block (a
    # true value, e.g. SGAS) is standardized like any other.
    well = standardized.wells[0]
    blocks = len(well.blocks)
    x = physics.features(states)[0].copy()
    x[1, 0::blocks] = 0.0  # block 0 at step 2: padding
    x[3, 1] = 0.0  # block 1's first feature at step 4: a true 0
    z = standardized._standardized(well, x)
    mean, std = stored["P1:mean"], stored["P1:std"]
    np.testing.assert_array_equal(z[1, 0::blocks], 0.0)
    assert np.all(mean[blocks::blocks] != 0.0)  # where -mean / std would not be 0
    assert z[3, 1] == pytest.approx(-mean[1] / std[1], rel=1e-14)
    padded = np.zeros_like(x, dtype=bool)
    padded[1, 0::blocks] = True
    np.testing.assert_allclose(z[~padded], ((x - mean) / std)[~padded], rtol=1e-14, atol=0.0)
    # A block the layout marks unperforated is padding whatever its values.
    unperforated = dataclasses.replace(well, perforated=well.perforated.copy())
    unperforated.perforated[2, 1] = False
    np.testing.assert_array_equal(
        standardized._standardized(unperforated, physics.features(states)[0])[2, 1::blocks], 0.0
    )
    # The member's states matter (unlike noise and time).
    other = standardized.features(_States(seed=6))
    assert not np.array_equal(other[0], standardized.features(states)[0])


def test_standardized_zeroes_a_slot_constant_over_the_prior(tmp_path: Path) -> None:
    physics = _model(tmp_path)
    arrays = dict(np.load(_statistics(tmp_path, physics)))
    arrays["P1:std"] = arrays["P1:std"].copy()
    arrays["P1:std"][:3] = 0.0
    flat = tmp_path / "flat.npz"
    np.savez(flat, **arrays)
    z = _model(tmp_path, inputs="standardized", inputs_statistics_file=flat)
    x = z.features(_States(seed=5))[0]
    assert np.all(np.isfinite(x))
    np.testing.assert_array_equal(x[:, :3], 0.0)
    assert np.any(x[:, 3:] != 0.0)


def test_own_reads_the_wells_outputs_and_refuses_states_without_them(tmp_path: Path) -> None:
    stats = _statistics(tmp_path, _model(tmp_path))
    own = _model(tmp_path, inputs="own", inputs_statistics_file=stats)
    assert [n.input_size for n in own.networks] == [3, 1]  # P1: WOPR WBHP WWCT; I1: WBHP
    states = _OwnStates()
    x = own.features(states)[0]
    assert x.shape == (len(STEPS), 3)
    # Standardized by the prior's outputs (mean 3, std 2) and scaled to the well's median
    # physics-slot std.
    raw = np.array([[states.well_vector(o, "P1", s) for o in ("WOPR", "WBHP", "WWCT")]
                    for s in STEPS])  # fmt: skip
    median = float(np.median(np.load(stats)["P1:std"]))
    np.testing.assert_allclose(x, (raw - 3.0) / 2.0 * median)
    # An output constant over the prior (std 0) gives 0; a well without a live physics slot
    # scales by 1.
    arrays = dict(np.load(stats))
    arrays["P1:own_std"] = np.array([2.0, 0.0, 2.0])
    arrays["P1:std"] = np.zeros_like(arrays["P1:std"])
    flat = tmp_path / "flat.npz"
    np.savez(flat, **arrays)
    y = _model(tmp_path, inputs="own", inputs_statistics_file=flat).features(states)[0]
    np.testing.assert_array_equal(y[:, 1], 0.0)
    np.testing.assert_allclose(y[:, 0], (raw[:, 0] - 3.0) / 2.0)
    with pytest.raises(SimulationError, match="no summary vectors"):
        own.features(_States())


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"inputs": "noise"}, "need inputs_statistics_file"),
        ({"inputs": "standardized"}, "need inputs_statistics_file"),
        (
            {"inputs": "standardized", "inputs_statistics_file": "x.npz", "phases": ["oil", "gas"]},
            "phases with gas",
        ),
        ({"inputs": "time"}, "need inputs_statistics_file"),
        ({"inputs": "shuffled", "inputs_statistics_file": "x.npz"}, "need inputs_statistics_file"),
        ({"inputs": "random"}, "inputs must be"),
    ],
)
def test_invalid_inputs_are_refused(
    tmp_path: Path, options: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _model(tmp_path, **options)


def test_statistics_of_the_wrong_size_are_refused(tmp_path: Path) -> None:
    path = tmp_path / "bad.npz"
    np.savez(path, **{"P1:mean": np.zeros(2), "P1:std": np.ones(2)})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="P1:mean"):
        _model(tmp_path, inputs="noise", inputs_statistics_file=path)


def test_physics_input_statistics_come_from_a_runs_saved_inputs(tmp_path: Path) -> None:
    run = tmp_path / "run"
    (run / "checkpoints").mkdir(parents=True)
    keys = [f"MEC:X{j}:P1@{d}" for d in DATES[:2] for j in range(2)] + ["MEC:WOPR:P1@2000-01-02"]
    values = np.array([[1.0, 3.0], [10.0, 10.0], [3.0, 5.0], [10.0, 10.0], [0.0, 0.0]])
    np.savez(run / "checkpoints" / "iter_0.npz", auxiliary_keys=np.array(keys),
             auxiliary_predicted=values)  # fmt: skip
    stored = physics_input_statistics(run)
    assert sorted(stored) == ["P1:mean", "P1:std"]
    np.testing.assert_allclose(stored["P1:mean"], [3.0, 10.0])
    np.testing.assert_allclose(stored["P1:std"], [np.std([1, 3, 3, 5]), 0.0])
    # Unperforated (zero) entries are left out of a slot's statistics.
    values[0, 0] = 0.0
    np.savez(run / "checkpoints" / "iter_0.npz", auxiliary_keys=np.array(keys),
             auxiliary_predicted=values)  # fmt: skip
    np.testing.assert_allclose(physics_input_statistics(run)["P1:mean"], [11 / 3, 10.0])
    empty = tmp_path / "empty"
    (empty / "checkpoints").mkdir(parents=True)
    np.savez(empty / "checkpoints" / "iter_0.npz", auxiliary_keys=np.array(["MEC:WOPR:P1@d"]),
             auxiliary_predicted=np.zeros((1, 2)))  # fmt: skip
    with pytest.raises(ConfigError, match="save_inputs"):
        physics_input_statistics(empty)


def test_standardized_inputs_of_the_prior_have_unit_statistics(tmp_path: Path) -> None:
    """Statistics from saved physics inputs, then standardized: each live slot over the prior
    has mean 0 and std 1; a slot constant over the prior (the grid's DX, whose ``np.std`` is
    the mean's rounding error rather than 0) is 0, not a constant +-1."""
    physics = _model(tmp_path)
    members = [_States(seed=s) for s in range(6)]
    for m in members:
        m.statics["DX"] = np.full(3, 56.3)  # the grid: the same in every member
    features = [physics.features(m) for m in members]  # member -> well -> (steps, slots)
    keys, rows = [], []
    for w, well in enumerate(physics.wells):
        for t, date in enumerate(DATES):
            for j in range(features[0][w].shape[1]):
                keys.append(f"MEC:X{j}:{well.name}@{date}")
                rows.append([f[w][t, j] for f in features])
    run = tmp_path / "run"
    (run / "checkpoints").mkdir(parents=True)
    np.savez(run / "checkpoints" / "iter_0.npz", auxiliary_keys=np.array(keys),
             auxiliary_predicted=np.array(rows))  # fmt: skip
    stats = tmp_path / "prior.npz"
    np.savez(stats, **physics_input_statistics(run))  # type: ignore[arg-type]
    model = _model(tmp_path, inputs="standardized", inputs_statistics_file=stats)
    for w, well in enumerate(model.wells):
        z = np.stack([model.features(m)[w] for m in members])  # (members, steps, slots)
        blocks = len(well.blocks)
        dx = np.arange(z.shape[2]) // blocks == 0  # DX is the first static feature
        np.testing.assert_array_equal(z[:, :, dx], 0.0)
        live = z[:, :, ~dx].reshape(-1, int((~dx).sum()))
        np.testing.assert_allclose(live.mean(axis=0), 0.0, atol=1e-12)
        np.testing.assert_allclose(live.std(axis=0), 1.0, rtol=1e-12)


def test_additive_residuals_are_unchanged(tmp_path: Path) -> None:
    """The additive correction (commit c9d3b1dc's values).

    ``tests/data/reference/mec_pg_lstm_additive.npz`` (README there): reproduced byte for
    byte on the workstation. Other CPUs, BLAS builds and thread counts round the networks'
    float32 arithmetic differently, and the rounding grows through the recurrent steps (CI's
    runner differed by up to 3.8e-5 relative, 2.9e-6 absolute); the tolerance is about ten
    times that, far below the residuals' size (about 1) and any change of behaviour expected.
    """
    stored = np.load(Path(__file__).parents[1] / "data/reference/mec_pg_lstm_additive.npz")
    path = tmp_path / "Hist"
    path.write_text(SCHEDULE)
    keys = _keys()
    every = keys + [DataKey(k.time, RESIDUAL_PREFIX + k.datatype) for k in keys]
    for shut in ("zero", "ignore"):
        for cell in ("lstm", "gru"):
            for inputs in ("physics", "shuffled"):
                model = PGLSTMModel(schedule_file=path, report_steps=STEPS, producers=["P1"],
                                    injectors=["I1"], hidden_size=5, shut_wells=shut, cell=cell,
                                    inputs=inputs, report_dates=DATES)  # fmt: skip
                model.fit(
                    ObservationSet(keys, np.linspace(1.0, 2.0, len(keys)), np.ones(len(keys)))
                )
                theta = np.random.default_rng(7).normal(0, 2, (model.n_params, 6))
                found = np.stack([model.state_residuals(_States(seed=j), theta[:, j], every)
                                  for j in range(6)])  # fmt: skip
                np.testing.assert_allclose(
                    found, stored[f"{shut}-{cell}-{inputs}"], rtol=5e-4, atol=5e-5
                )
