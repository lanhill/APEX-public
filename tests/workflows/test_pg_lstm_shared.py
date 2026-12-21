"""``pg_lstm``'s shared networks, latents and injector bound.

Planted block states with summary vectors (as ``test_pg_lstm_control_aware``), so nothing is
simulated: the sizes, the aggregate inputs and their controls, the exact parameter masks
(finite differences), the injector WBHP bound, the control-aware bounds for every
architecture, the refusals, and the statistics writer on a planted ``save_inputs`` run.
"""

import math
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.typing import NDArray

from apex.algorithms.model_error.aggregate import aggregate_features, time_features
from apex.algorithms.model_error.control_aware import MAX_BOUND_SCALE
from apex.core.errors import ConfigError
from apex.domain.observations import DataKey, ObservationSet
from apex.domain.wells import WellSchedule, feature_names
from apex.services.composition import _check_frozen_parameters
from apex.simulation.model_error import ONE_ATMOSPHERE, well_features
from apex.workflows.model_error import PGLSTMModel, aggregate_input_statistics

# Report steps 1..4; P1 (two blocks): target 100, shut at step 2, then 80; P2 (one block)
# always open; I1 one block. WHISTCTL LRAT overrides the records' ORAT mode, as on Brugge.
SCHEDULE = """\
COMPDAT
'P1' 1 1 1 1 OPEN /
'P1' 2 1 1 1 OPEN /
'P2' 4 1 1 1 OPEN /
'I1' 3 1 1 1 OPEN /
/
WCONHIST
'P1' 'OPEN' 'ORAT' 60 40 0 3* 2000 /
'P2' 'OPEN' 'ORAT' 50 50 0 3* 2000 /
/
WCONINJH
'I1' 'WATER' 'OPEN' 100 /
/
TSTEP
1 /
WCONHIST
'P1' 'STOP' 'ORAT' 0 0 /
'P2' 'OPEN' 'ORAT' 50 50 0 3* 2000 /
/
TSTEP
10 /
WCONHIST
'P1' 'OPEN' 'ORAT' 50 30 /
'P2' 'OPEN' 'ORAT' 50 50 0 3* 2000 /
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
OUTPUTS = {"P1": ("WOPR", "WBHP", "WWCT"), "P2": ("WOPR", "WBHP", "WWCT"), "I1": ("WBHP",)}
FLOOR = ONE_ATMOSPHERE["field"]
NAMES = feature_names(("oil", "water"))
SHARED = {"architecture": "shared", "inputs": "aggregate", "time_origin": "2000-01-01"}


def _keys() -> list[DataKey]:
    return [DataKey(d, f"{o}:{w}") for d in DATES for w, outs in OUTPUTS.items() for o in outs]


def _observations() -> ObservationSet:
    values = {"WOPR": 40.0, "WBHP": 1500.0, "WWCT": 0.5}
    shut = {f"WOPR:P1@{DATES[1]}": 0.0, f"WWCT:P1@{DATES[1]}": 0.0}
    keys = _keys()
    data = [shut.get(f"{k.datatype}@{k.time}", values[k.datatype.split(":")[0]]) for k in keys]
    return ObservationSet(keys, np.array(data), np.ones(len(keys)))


def _statistics(tmp_path: Path, scale: float = 1.0) -> Path:
    path = tmp_path / "statistics.npz"
    arrays = {
        f"aggregate:{kind}:{part}": np.full(7, 0.5 if part == "mean" else scale)
        for kind in ("producer", "injector")
        for part in ("mean", "std")
    }
    np.savez(path, **arrays)  # type: ignore[arg-type]
    return path


def _model(tmp_path: Path, **options: object) -> PGLSTMModel:
    """The model on the planted schedule, its controls read and fitted (``fit = False``: not)."""
    fit = bool(options.pop("fit", True))
    path = tmp_path / "Hist"
    path.write_text(SCHEDULE)
    options = {"correction": "control_aware", "report_dates": DATES, **options}
    aggregate = str(options.get("inputs", "")).startswith("aggregate")
    if aggregate and "inputs_statistics_file" not in options:
        options["inputs_statistics_file"] = _statistics(tmp_path)
    model = PGLSTMModel(schedule_file=path, report_steps=STEPS, producers=["P1", "P2"],
                        injectors=["I1"], hidden_size=3, **options)  # type: ignore[arg-type]  # fmt: skip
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
        self.statics = {n: rng.uniform(1, 2, 4) for n in
                        ("DX", "DY", "DZ", "PERMX", "PERMY", "PERMZ", "PORO")}  # fmt: skip
        self.dynamics = [{n: rng.uniform(0.1, 1, 4) for n in
                          ("PRESSURE", "SOIL", "SWAT", "OIL_DEN", "WAT_DEN")}
                         for _ in STEPS]  # fmt: skip
        self.vectors = {
            ("WOPR", "P1"): [60.0, 0.0, 10.0, 20.0],
            ("WWCT", "P1"): [0.4, 0.0, 0.6, 0.75],
            ("WBHP", "P1"): [2000.0, 2300.0, FLOOR, 1800.0],
            ("WOPR", "P2"): [50.0, 45.0, 40.0, 30.0],
            ("WWCT", "P2"): [0.5, 0.55, 0.6, 0.7],
            ("WBHP", "P2"): [1900.0, 1850.0, 1800.0, 1750.0],
            ("WBHP", "I1"): [2600.0, 2650.0, 2700.0, 2750.0],
        }

    def active(self, block: tuple[int, int, int]) -> int:
        return block[0] - 1

    def static(self, name: str) -> NDArray[np.float64]:
        return self.statics[name]

    def restart(self, step: int) -> dict[str, NDArray[np.float64]]:
        return self.dynamics[step - 1]

    def wbhp(self, well: str, step: int) -> float:
        return self.well_vector("WBHP", well, step) / 2000.0

    def well_vector(self, keyword: str, well: str, step: int) -> float:
        return float(self.vectors[(keyword, well)][step - 1])

    def report_dates(self, steps: Sequence[int]) -> list[str]:
        return [DATES[s - 1] for s in steps]


def _theta(model: PGLSTMModel, scale: float = 3.0, seed: int = 1) -> NDArray[np.float64]:
    return np.random.default_rng(seed).normal(0, scale, model.n_params)


def _brugge(tmp_path: Path, **options: object) -> PGLSTMModel:
    """Brugge's shape: 20 producers, 10 injectors, 20 report times, one block each."""
    dates = [f"20{10 + t // 12:02d}-{t % 12 + 1:02d}-01" for t in range(20)]
    producers = [f"P{i}" for i in range(20)]
    injectors = [f"I{i}" for i in range(10)]
    if str(options.get("inputs", "")).startswith("aggregate"):
        options |= {"inputs_statistics_file": _statistics(tmp_path), "time_origin": "2008-01-01"}
    model = PGLSTMModel(report_steps=list(range(1, 21)), producers=producers,
                        injectors=injectors, report_dates=dates, **options)  # type: ignore[arg-type]  # fmt: skip
    layout = [
        WellSchedule(name, kind, outputs, ((1, 1, 1),), np.ones((20, 1), bool), np.ones(20, bool))
        for name, kind, outputs in [(p, "producer", ("WOPR", "WBHP", "WWCT")) for p in producers]
        + [(i, "injector", ("WBHP",)) for i in injectors]
    ]
    model.use_well_layout(layout)
    return model


@pytest.mark.parametrize(
    ("options", "size"),
    [
        ({**SHARED, "time_origin": None}, 892),  # H = 6 by default
        ({**SHARED, "hidden_size": 4}, 532),
        ({**SHARED, "hidden_size": 8}, 1316),
        ({"architecture": "independent"}, 1400),
        ({"architecture": "constant"}, 70),
        # per_well with one block per well: 4H(12 + H) + 8H + 20 (OH + O) per well, H = 20.
        ({"hidden_size": 20}, 20 * (2720 + 20 * 63) + 10 * (2720 + 20 * 21)),
    ],
)
def test_the_sizes_on_brugges_shape(tmp_path: Path, options: dict[str, object], size: int) -> None:
    options = {k: v for k, v in options.items() if v is not None}
    assert _brugge(tmp_path, **options).n_params == size


def test_a_kind_without_wells_has_no_network(tmp_path: Path) -> None:
    path = tmp_path / "Hist"
    path.write_text(SCHEDULE)
    model = PGLSTMModel(schedule_file=path, report_steps=STEPS, producers=["P1", "P2"],
                        report_dates=DATES, inputs_statistics_file=_statistics(tmp_path),
                        hidden_size=6, **SHARED)  # type: ignore[arg-type]  # fmt: skip
    assert model.n_params == 453


def test_the_aggregate_inputs_are_the_standardized_aggregates_time_and_flag(
    tmp_path: Path,
) -> None:
    # Each kind standardized by its own statistics, never the other's.
    stats = tmp_path / "per_kind.npz"
    means = {"producer": np.linspace(0.1, 0.7, 7), "injector": np.linspace(-0.5, 0.3, 7)}
    stds = {"producer": np.full(7, 2.0), "injector": np.linspace(0.5, 3.5, 7)}
    arrays = {f"aggregate:{k}:mean": means[k] for k in means}
    arrays.update({f"aggregate:{k}:std": stds[k] for k in stds})
    np.savez(stats, **arrays)  # type: ignore[arg-type]
    model = _model(tmp_path, inputs_statistics_file=stats, **SHARED)
    states = _States()
    x = model.features(states)
    physics = well_features(states, model.wells, STEPS, ("oil", "water"))
    time = time_features(DATES, "2000-01-01")
    for well, got, raw_x in zip(model.wells, x, physics, strict=True):
        raw, live = aggregate_features(raw_x, well.perforated, NAMES)
        assert live.all()
        assert got.shape == (4, 10)
        expected = (raw - means[well.kind]) / stds[well.kind]
        np.testing.assert_allclose(got[:, :7], expected, rtol=1e-14, atol=1e-15)
        np.testing.assert_array_equal(got[:, 7:9], time)
        np.testing.assert_array_equal(got[:, 9], well.open.astype(float))
    # P1 is shut at step 2: its flag is 0 there, its aggregates are not (B is perforated).
    assert x[0][1, 9] == 0.0
    assert np.all(x[0][1, :7] != 0.0)
    # P1's kh-weighted water saturation, by hand at step 1 (blocks 0 and 1).
    kh = states.statics["PERMX"][:2] * states.statics["DZ"][:2]
    swat = states.dynamics[0]["SWAT"][:2]
    weighted = (kh * swat).sum() / kh.sum()
    assert x[0][0, 1] == pytest.approx((weighted - means["producer"][1]) / 2.0, rel=1e-14)


def test_a_slot_without_spread_is_zero_and_an_empty_b_zeroes_the_aggregates(
    tmp_path: Path,
) -> None:
    path = tmp_path / "stats.npz"
    arrays = {f"aggregate:{k}:{p}": np.full(7, 0.5 if p == "mean" else 1.0)
              for k in ("producer", "injector") for p in ("mean", "std")}  # fmt: skip
    arrays["aggregate:producer:std"][5] = 0.0
    np.savez(path, **arrays)  # type: ignore[arg-type]
    model = _model(tmp_path, inputs_statistics_file=path, **SHARED)
    states = _States()
    states.statics["DX"][3] = 0.0  # P2's block: every feature 0 at a step where ...
    for step in states.dynamics:
        for name in step:
            step[name][3] = 0.0
    states.wbhp = lambda well, step: 0.0  # type: ignore[method-assign]  # ... PRESS_DIFF too
    states.statics = {n: np.where(np.arange(4) == 3, 0.0, v) for n, v in states.statics.items()}
    x = model.features(states)
    assert np.all(x[0][:, 5] == 0.0)  # a slot constant over the statistics
    assert np.all(x[1][:, :7] == 0.0)  # P2's B is empty
    assert np.all(x[1][:, 9] == 0.0)
    np.testing.assert_array_equal(x[1][:, 7:9], time_features(DATES, "2000-01-01"))


def test_the_noise_aggregates(tmp_path: Path) -> None:
    model = _model(tmp_path, **(SHARED | {"inputs": "aggregate_noise"}))
    physics = _model(tmp_path, **SHARED)
    first, second = model.features(_States(0)), model.features(_States(5))
    for a, b in zip(first, second, strict=True):
        np.testing.assert_array_equal(a, b)  # every member and call
    for a, b in zip(first, physics.features(_States(0)), strict=True):
        np.testing.assert_array_equal(a[:, 7:], b[:, 7:])  # time and the flag kept
        assert np.all(a[:, 5:7] == a[0, 5:7])  # static slots constant in time
        assert len(set(a[:, 0])) == 4  # a dynamic slot drawn per time
    assert not np.array_equal(first[0][:, :7], first[1][:, :7])  # wells differ
    rng = np.random.default_rng([0, _crc("P2")])
    once, every = rng.standard_normal(7), rng.standard_normal((4, 7))
    np.testing.assert_array_equal(first[1][:, :5], every[:, :5])
    np.testing.assert_array_equal(first[1][:, 5:7], np.broadcast_to(once[5:7], (4, 2)))
    seeded = _model(tmp_path, **(SHARED | {"inputs": "aggregate_noise", "inputs_seed": 3}))
    assert not np.array_equal(seeded.features(_States())[0], first[0])


def _crc(name: str) -> int:
    import zlib

    return zlib.crc32(name.encode())


def test_the_noise_aggregates_are_zero_where_b_is_empty(tmp_path: Path) -> None:
    model = _model(tmp_path, **(SHARED | {"inputs": "aggregate_noise"}))
    states = _States()
    states.statics = {n: np.where(np.arange(4) == 3, 0.0, v) for n, v in states.statics.items()}
    for step in states.dynamics:
        for name in step:
            step[name][3] = 0.0
    states.wbhp = lambda well, step: 0.0  # type: ignore[method-assign]
    x = model.features(states)
    assert np.all(x[1][:, :7] == 0.0)
    assert np.all(x[1][:, 9] == 0.0)


def _producers_only(tmp_path: Path, **options: object) -> PGLSTMModel:
    """P1 and P2 without the injector: a kind of one well has no derangement."""
    path = tmp_path / "Hist"
    path.write_text(SCHEDULE)
    return PGLSTMModel(schedule_file=path, report_steps=STEPS, producers=["P1", "P2"],
                       report_dates=DATES, inputs_statistics_file=_statistics(tmp_path),
                       hidden_size=3, **(SHARED | options))  # type: ignore[arg-type]  # fmt: skip


def test_the_shuffled_aggregates_are_the_donors(tmp_path: Path) -> None:
    physics = _producers_only(tmp_path)
    model = _producers_only(tmp_path, inputs="aggregate_shuffled", aggregate_donors=["P2", "P1"])
    for seed in (0, 1):
        own, shuffled = physics.features(_States(seed)), model.features(_States(seed))
        np.testing.assert_array_equal(shuffled[0][:, :7], own[1][:, :7])
        np.testing.assert_array_equal(shuffled[1][:, :7], own[0][:, :7])
        for a, b in zip(shuffled, own, strict=True):
            np.testing.assert_array_equal(a[:, 7:], b[:, 7:])  # own time and flag
    # Where the own well's B is empty its aggregates are 0, whatever the donor's.
    states = _States()
    states.statics = {n: np.where(np.arange(4) == 3, 0.0, v) for n, v in states.statics.items()}
    for step in states.dynamics:
        for name in step:
            step[name][3] = 0.0
    states.wbhp = lambda well, step: 0.0  # type: ignore[method-assign]
    x = model.features(states)
    assert np.all(x[1][:, :7] == 0.0)  # P2 has no open block
    assert np.all(x[0][:, :7] == 0.0)  # P1's donor P2 has none either: its 0s


@pytest.mark.parametrize(
    ("donors", "match"),
    [
        (["P2", "P1"], "one donor per well"),
        (["P1", "P2", "I1"], "itself"),
        (["I1", "P1", "P2"], "not a producer"),
        (["P2", "P2", "I1"], "itself|more than once"),
    ],
)
def test_bad_donor_lists_are_refused(tmp_path: Path, donors: list[str], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _model(tmp_path, fit=False, **(SHARED | {"inputs": "aggregate_shuffled",
                                                 "aggregate_donors": donors}))  # fmt: skip


def test_a_repeated_donor_is_refused(tmp_path: Path) -> None:
    from apex.workflows.model_error import _check_donors

    with pytest.raises(ValueError, match="more than once"):
        _check_donors(["P2", "P3", "P2"], ["P1", "P2", "P3"], [])


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"architecture": "shared", "inputs": "physics"}, "takes inputs = 'aggregate'"),
        ({"architecture": "shared", "inputs": "noise"}, "takes inputs = 'aggregate'"),
        ({"inputs": "aggregate", "time_origin": "2000-01-01"}, "needs architecture = 'shared'"),
        ({"architecture": "shared", "inputs": "aggregate"}, "needs time_origin"),
        ({**SHARED, "inputs_statistics_file": None}, "need inputs_statistics_file"),
        ({**SHARED, "phases": ["oil", "water", "gas"]}, "phases must be oil and water"),
        ({**SHARED, "report_dates": ()}, "needs report_dates"),
        ({"time_origin": "2000-01-01"}, "only with the aggregate inputs"),
        ({"aggregate_donors": ["P2", "P1", "I1"]}, "aggregate_donors is needed by"),
        ({**SHARED, "aggregate_donors": ["P2", "P1", "I1"]}, "aggregate_donors is needed by"),
        ({"architecture": "independent", "inputs": "noise"}, "takes no inputs"),
        ({"architecture": "constant", "save_inputs": True}, "takes no inputs"),
        ({"architecture": "constant", "inputs_statistics_file": "x.npz"}, "takes no inputs"),
        ({"architecture": "recurrent"}, "architecture must be"),
        ({"bound_scale_wbhp_injector": 0.0}, "bound_scale_wbhp_injector must be in"),
        ({"bound_scale_wbhp_injector": MAX_BOUND_SCALE * 2}, "bound_scale_wbhp_injector"),
        ({**SHARED, "time_origin": "2000-01-05"}, "after time_origin"),
    ],
)
def test_unsupported_combinations_are_refused(
    tmp_path: Path, options: dict[str, object], match: str
) -> None:
    if options.get("inputs_statistics_file", "") is None:
        options = {k: v for k, v in options.items() if k != "inputs_statistics_file"}
        path = tmp_path / "Hist"
        path.write_text(SCHEDULE)
        with pytest.raises(ValueError, match=match):
            PGLSTMModel(schedule_file=path, report_steps=STEPS, producers=["P1"],
                        report_dates=DATES, **options)  # type: ignore[arg-type]  # fmt: skip
        return
    with pytest.raises(ValueError, match=match):
        _model(tmp_path, fit=False, **options)


@pytest.mark.parametrize("correction", ["control_aware", "additive"])
@pytest.mark.parametrize(
    "options",
    [SHARED, {"architecture": "independent"}, {"architecture": "constant"}],
    ids=["shared", "independent", "constant"],
)
def test_the_mask_is_exact(tmp_path: Path, correction: str, options: dict[str, object]) -> None:
    """Finite differences: nothing moves a datum outside the mask, and every masked
    parameter of a network or latent can move it (the mask is not wider than needed, up to
    the shut rows a shift leaves as simulated)."""
    model = _model(tmp_path, causal_mask=True, correction=correction, **options)
    keys = _keys()
    mask = model.parameter_mask(keys)
    theta = _theta(model, scale=1.0)
    base = model.state_residuals(_States(), theta, keys)
    moved = np.zeros_like(mask)
    for j in range(model.n_params):
        step = theta.copy()
        step[j] += 1e-3
        moved[j] = model.state_residuals(_States(), step, keys) != base
    assert not np.any(moved & ~mask)
    columns = {k: i for i, k in enumerate(keys)}
    if options["architecture"] == "shared":
        producers = slice(0, model.network_slices[0].stop)
        injector = slice(model.network_slices[2].start, model.n_params)
        # P1 and P2 share the producers' network.
        assert model.network_slices[0] == model.network_slices[1]
        for i, key in enumerate(keys):
            on_injector = key.datatype.endswith(":I1")
            assert mask[injector, i].all() == on_injector
            assert not mask[injector, i].any() or on_injector
            assert mask[producers, i].any() != on_injector
        # Head row k only for output k (WWCT's also for WOPR under control_aware).
        recurrent = model.networks[0].recurrent_params
        h = model.hidden_size
        wbhp = columns[DataKey(DATES[0], "WBHP:P2")]
        rows = np.flatnonzero(mask[recurrent : producers.stop, wbhp]) + recurrent
        assert rows.tolist() == [*range(recurrent + h, recurrent + 2 * h), recurrent + 3 * h + 1]
    else:
        # The latents: one per datum, or one per well and output.
        assert mask.sum(axis=0).max() <= (2 if correction == "control_aware" else 1)
        i1 = columns[DataKey(DATES[2], "WBHP:I1")]
        assert mask[:, i1].sum() == 1


def test_the_injector_bound_changes_the_injectors_wbhp_only(tmp_path: Path) -> None:
    keys = _keys()
    default = _model(tmp_path)
    same = _model(tmp_path, bound_scale_wbhp_injector=0.05)
    wider = _model(tmp_path, bound_scale_wbhp=0.3, bound_scale_wbhp_injector=0.05)
    theta = _theta(default, scale=5.0)
    r0 = default.state_residuals(_States(), theta, keys)
    np.testing.assert_array_equal(same.state_residuals(_States(), theta, keys), r0)
    r1 = wider.state_residuals(_States(), theta, keys)
    injector = np.array([k.datatype == "WBHP:I1" for k in keys])
    producer_bhp = np.array([k.datatype.startswith("WBHP:P") for k in keys])
    np.testing.assert_array_equal(r1[injector], r0[injector])
    np.testing.assert_array_equal(r1[~injector & ~producer_bhp], r0[~injector & ~producer_bhp])
    moved = r1[producer_bhp] != r0[producer_bhp]
    assert moved.sum() >= 6  # at the floor (P1, step 3) a BHP stays as simulated
    # Unset, bound_scale_wbhp bounds the injectors too.
    both = _model(tmp_path, bound_scale_wbhp=0.3).state_residuals(_States(), theta, keys)
    assert np.any(both[injector] != r0[injector])


@pytest.mark.parametrize(
    "scales",
    [
        {"bound_scale_wbhp": 0.3, "bound_scale_wwct": math.log(10.0)},
        {"bound_scale_wbhp": MAX_BOUND_SCALE, "bound_scale_wwct": MAX_BOUND_SCALE,
         "bound_scale_wopr": MAX_BOUND_SCALE, "bound_scale_wbhp_injector": MAX_BOUND_SCALE},
    ],
)  # fmt: skip
@pytest.mark.parametrize(
    "options",
    [SHARED, {"architecture": "independent"}, {"architecture": "constant"}, {}],
    ids=["shared", "independent", "constant", "per_well"],
)
def test_every_architecture_keeps_the_control_aware_bounds(
    tmp_path: Path, scales: dict[str, float], options: dict[str, object]
) -> None:
    """C7 (revision 12) for any z in [-1, 1]: z at +-1 (saturated latents or weights) and
    random."""
    model = _model(tmp_path, **options, **scales)
    keys = _keys()
    states = _States()
    for theta in (
        _theta(model, 1.0, 1),
        _theta(model, 50.0, 2),
        np.full(model.n_params, 60.0),
        np.full(model.n_params, -60.0),
    ):
        r = model.state_residuals(states, theta, keys)
        assert np.all(np.isfinite(r))
        y: dict[str, list[float]] = {}
        for key, value in zip(keys, r, strict=True):
            output, _, well = key.datatype.partition(":")
            g = states.well_vector(output, well, DATES.index(key.time) + 1)
            y.setdefault(key.datatype, []).append(g + value)
        for well in ("P1", "P2"):
            wct, opr, bhp = (np.array(y[f"{o}:{well}"]) for o in ("WWCT", "WOPR", "WBHP"))
            assert np.all((wct >= 0) & (wct <= 1))
            assert np.all(opr >= 0)
            assert np.all(opr <= 100.0 + 1e-9)
            assert np.all(bhp >= FLOOR - 1e-9)
        assert (y["WOPR:P1"][1], y["WWCT:P1"][1]) == (0.0, 0.0)  # shut: as simulated
        assert np.all(np.array(y["WBHP:I1"]) >= 0)


def test_per_well_runs_are_unchanged_by_the_new_options(tmp_path: Path) -> None:
    """Explicit defaults of the new options give the per-well model bit for bit.

    This compares the new code with itself; the per-well model's agreement with the code
    before revision 13 rests on the stored references and tests, which pass unchanged."""
    plain = _model(tmp_path)
    explicit = _model(tmp_path, architecture="per_well", bound_scale_wbhp_injector=None)
    theta = _theta(plain)
    keys = _keys()
    np.testing.assert_array_equal(
        plain.state_residuals(_States(), theta, keys),
        explicit.state_residuals(_States(), theta, keys),
    )
    assert plain.n_params == explicit.n_params


def test_independent_needs_its_parameters_frozen() -> None:
    model = SimpleNamespace(requires_frozen_parameters=True, state_variable="nn_params")

    def config(localization: object) -> SimpleNamespace:
        return SimpleNamespace(
            method=SimpleNamespace(localization=localization),
            model_error=SimpleNamespace(name="pg_lstm"),
        )

    for localization in (
        None,
        SimpleNamespace(options={}),
        SimpleNamespace(options={"unlocalized": ["nn_params"]}),
        SimpleNamespace(options={"frozen": ["x"]}),
    ):
        with pytest.raises(ConfigError, match="must stay fixed"):
            _check_frozen_parameters(config(localization), model)  # type: ignore[arg-type]
    frozen = config(SimpleNamespace(options={"frozen": ["NN_params"]}))
    _check_frozen_parameters(frozen, model)  # type: ignore[arg-type]
    shared = SimpleNamespace(requires_frozen_parameters=False, state_variable="nn_params")
    _check_frozen_parameters(config(None), shared)  # type: ignore[arg-type]


def _saved_run(
    tmp_path: Path,
    model: PGLSTMModel,
    members: int = 3,
    blank: tuple[str, int, int, float] | None = None,
) -> Path:
    """A planted run of the prior with save_inputs: every member's raw per-block inputs.

    ``blank = (well, step, member, value)`` sets that well's inputs there to ``value``
    (0: its B is empty there)."""
    run = tmp_path / "run"
    (run / "checkpoints").mkdir(parents=True, exist_ok=True)
    keys, rows = [], []
    for well in model.wells:
        per_member = [
            well_features(_States(seed), [well], STEPS, ("oil", "water"))[0]
            for seed in range(members)
        ]
        stacked = np.stack(per_member, axis=-1)  # (L, F B, n)
        if blank is not None and blank[0] == well.name:
            stacked[blank[1], :, blank[2]] = blank[3]
        for t, date in enumerate(DATES):
            for j in range(stacked.shape[1]):
                keys.append(f"MEC:X{j}:{well.name}@{date}")
                rows.append(stacked[t, j])
    np.savez(
        run / "checkpoints" / "iter_0.npz",
        auxiliary_keys=np.array(keys),
        auxiliary_predicted=np.array(rows),
    )
    return run


def test_the_statistics_pool_each_kind_over_wells_dates_and_members(tmp_path: Path) -> None:
    model = _model(tmp_path, fit=False, correction="additive")
    run = _saved_run(tmp_path, model)
    for until, dates in ((None, 4), ("2000-01-12", 2)):
        stats = aggregate_input_statistics(run, model.wells, DATES, until=until)
        assert sorted(stats) == [f"aggregate:{k}:{p}" for k in ("injector", "producer")
                                 for p in ("mean", "std")]  # fmt: skip
        for kind, wells in (("producer", model.wells[:2]), ("injector", model.wells[2:])):
            entries = []
            for well in wells:
                for seed in range(3):
                    x = well_features(_States(seed), [well], STEPS, ("oil", "water"))[0]
                    raw, live = aggregate_features(x, well.perforated, NAMES)
                    entries += [raw[t] for t in range(dates) if live[t]]
            pooled = np.array(entries)
            np.testing.assert_allclose(stats[f"aggregate:{kind}:mean"], pooled.mean(0), rtol=1e-13)
            np.testing.assert_allclose(stats[f"aggregate:{kind}:std"], pooled.std(0), rtol=1e-12)
    with pytest.raises(ConfigError, match="no checkpoint"):
        aggregate_input_statistics(tmp_path / "none", model.wells, DATES)
    nan = _saved_run(tmp_path / "nan", model, blank=("P2", 1, 0, np.nan))
    with pytest.raises(ConfigError, match="not all finite"):
        aggregate_input_statistics(nan, model.wells, DATES)
    with pytest.raises(ConfigError, match="has no saved input"):
        aggregate_input_statistics(run, model.wells, ("2000-01-02", "2000-01-13", *DATES[2:]))


def test_the_statistics_leave_out_entries_whose_b_is_empty(tmp_path: Path) -> None:
    """P2's inputs blank at step 2 for member 1 (its B empty there): that entry is not
    pooled, and the producers' statistics are those of the other entries."""
    model = _model(tmp_path, fit=False, correction="additive")
    run = _saved_run(tmp_path, model, blank=("P2", 1, 1, 0.0))
    stats = aggregate_input_statistics(run, model.wells, DATES)
    entries = []
    for well in model.wells[:2]:
        for seed in range(3):
            x = well_features(_States(seed), [well], STEPS, ("oil", "water"))[0]
            if well.name == "P2" and seed == 1:
                x[1] = 0.0
            raw, live = aggregate_features(x, well.perforated, NAMES)
            entries += [raw[t] for t in range(4) if live[t]]
    assert len(entries) == 2 * 3 * 4 - 1
    pooled = np.array(entries)
    np.testing.assert_allclose(stats["aggregate:producer:mean"], pooled.mean(0), rtol=1e-13)
    np.testing.assert_allclose(stats["aggregate:producer:std"], pooled.std(0), rtol=1e-12)


def test_the_shared_inputs_can_be_saved(tmp_path: Path) -> None:
    model = _model(tmp_path, save_inputs=True, **SHARED)
    keys = _keys()
    saved = model.residual_keys(keys)
    inputs = [k for k in saved if k.datatype.startswith("MEC:X")]
    assert len(inputs) == 3 * 4 * 10
    values = model.state_residuals(_States(), _theta(model), inputs)
    x = model.features(_States())
    for value, key in zip(values, inputs, strict=True):
        j, well = key.datatype.removeprefix("MEC:X").split(":")
        w = ["P1", "P2", "I1"].index(well)
        assert value == x[w][DATES.index(key.time), int(j)]


def test_the_injector_bound_is_refused_with_the_additive_correction(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no effect with correction = 'additive'"):
        _model(tmp_path, fit=False, correction="additive", bound_scale_wbhp_injector=0.1)
