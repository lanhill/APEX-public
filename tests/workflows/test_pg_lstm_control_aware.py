"""``pg_lstm``'s control-aware correction.

Planted block states with summary vectors, so nothing is simulated: the history controls
read from the schedule and the deck, the corrected outputs through the model's own forward
pass (bounds, the liquid target, the floor), the stored residual ``y - g``, refusals, and
the parameter mask, checked by finite differences.
"""

import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from apex.core.errors import SimulationError
from apex.domain.observations import DataKey, ObservationSet
from apex.simulation.deck import history_settings
from apex.simulation.model_error import ONE_ATMOSPHERE, producer_controls
from apex.workflows.model_error import PGLSTMModel

# Report steps 1..4; P1: target 100 (60 oil + 40 water), shut at step 2, then 80; WHISTCTL
# LRAT overrides the records' ORAT mode, as on Brugge.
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


def _keys() -> list[DataKey]:
    return [DataKey(d, f"{o}:{w}") for d in DATES for w, outs in OUTPUTS.items() for o in outs]


def _observations(**changed: float) -> ObservationSet:
    values = {"WOPR": 40.0, "WBHP": 1500.0, "WWCT": 0.5}
    keys = _keys()
    # P1 is shut at the second report time: no oil there (a shut row's corrected rate is g).
    shut = {f"WOPR:P1@{DATES[1]}": 0.0, f"WWCT:P1@{DATES[1]}": 0.0}
    data = [
        {**shut, **changed}.get(f"{k.datatype}@{k.time}", values[k.datatype.split(":")[0]])
        for k in keys
    ]
    return ObservationSet(keys, np.array(data), np.ones(len(keys)))


def _model(tmp_path: Path, fit: bool = True, **options: object) -> PGLSTMModel:
    path = tmp_path / "Hist"
    path.write_text(SCHEDULE)
    options = {"correction": "control_aware", "report_dates": DATES, **options}
    model = PGLSTMModel(schedule_file=path, report_steps=STEPS, producers=["P1"],
                        injectors=["I1"], hidden_size=3, **options)  # type: ignore[arg-type]  # fmt: skip
    if model.control_aware:
        model.use_history_settings("field", ["LRAT"])
    if fit:
        model.fit(_observations())
    return model


class _States:
    """Planted block states and summary vectors: P1 on its target, at the floor, shut."""

    label = "planted case"

    def __init__(self, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.statics = {n: rng.uniform(1, 2, 3) for n in
                        ("DX", "DY", "DZ", "PERMX", "PERMY", "PERMZ", "PORO")}  # fmt: skip
        self.dynamics = [{n: rng.uniform(0.1, 1, 3) for n in
                          ("PRESSURE", "SOIL", "SWAT", "OIL_DEN", "WAT_DEN")}
                         for _ in STEPS]  # fmt: skip
        # Step 1 on its target (60 + 40), 2 shut, 3 at the floor (it cannot make 80), 4 on
        # its target 80 at a water cut of 0.75.
        self.vectors = {
            ("WOPR", "P1"): [60.0, 0.0, 10.0, 20.0],
            ("WWCT", "P1"): [0.4, 0.0, 0.6, 0.75],
            ("WBHP", "P1"): [2000.0, 2300.0, FLOOR, 1800.0],
            ("WBHP", "I1"): [2600.0, 2650.0, 2700.0, 2750.0],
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


def _theta(model: PGLSTMModel, scale: float = 3.0, seed: int = 1) -> NDArray[np.float64]:
    return np.random.default_rng(seed).normal(0, scale, model.n_params)


def _corrected(model: PGLSTMModel, theta: NDArray[np.float64]) -> dict[str, NDArray[np.float64]]:
    states = _States()
    keys = _keys()
    r = model.state_residuals(states, theta, keys)
    y: dict[str, list[float]] = {}
    for key, value in zip(keys, r, strict=True):
        output, _, well = key.datatype.partition(":")
        step = DATES.index(key.time) + 1
        y.setdefault(key.datatype, []).append(states.well_vector(output, well, step) + value)
    return {k: np.array(v) for k, v in y.items()}


def test_the_schedule_gives_each_producers_liquid_target_and_floor(tmp_path: Path) -> None:
    path = tmp_path / "Hist"
    path.write_text(SCHEDULE)
    (control,) = producer_controls(path, STEPS, ["P1"], unit_system="metric",
                                   history_control=["LRAT"])  # fmt: skip
    assert control.liquid_target.tolist() == [100.0, 0.0, 80.0, 80.0]
    assert control.bhp_floor.tolist() == [1.01325] * 4


def test_the_history_control_mode_must_be_lrat(tmp_path: Path) -> None:
    path = tmp_path / "Hist"
    path.write_text(SCHEDULE)
    with pytest.raises(ValueError, match="history-controlled by ORAT"):
        producer_controls(path, STEPS, ["P1"], unit_system="field")
    path.write_text("WHISTCTL\nRESV /\n" + SCHEDULE)
    with pytest.raises(ValueError, match="history-controlled by RESV"):
        producer_controls(path, STEPS, ["P1"], unit_system="field")
    path.write_text("WHISTCTL\nLRAT /\n" + SCHEDULE)
    (control,) = producer_controls(path, STEPS, ["P1"], unit_system="field")
    assert control.bhp_floor[0] == FLOOR


@pytest.mark.parametrize(
    ("extra", "match"),
    [
        ("WCONPROD\n'P1' 'OPEN' 'BHP' 5* 100 /\n/\n", "WCONPROD"),
        ("WELTARG\n'P1' 'BHP' 50 /\n/\n", "WELTARG"),
        ("WELTARG\n'P*' 'LRAT' 50 /\n/\n", "WELTARG"),
        ("WCONHIST\n'P1' 'OPEN' 'LRAT' ${rate} 0 /\n/\n", "not a number"),
        ("WCONHIST\n'P*' 'OPEN' 'LRAT' 10 0 /\n/\n", "pattern"),
        ("WELTARG\n'*PRODS' 'LRAT' 50 /\n/\n", "well list"),
    ],
)
def test_what_could_change_a_target_or_floor_is_refused(
    tmp_path: Path, extra: str, match: str
) -> None:
    path = tmp_path / "Hist"
    path.write_text(SCHEDULE + extra + "TSTEP\n1 /\n")
    with pytest.raises(ValueError, match=match):
        producer_controls(path, STEPS, ["P1"], unit_system="field", history_control=["LRAT"])


def test_whistctl_in_the_schedule_ends_after_its_record(tmp_path: Path) -> None:
    """One record, no closing slash: the next keyword (a WCONHIST, a DATES) is read."""
    path = tmp_path / "Hist"
    path.write_text(
        "WHISTCTL\nLRAT /\nCOMPDAT\n'P1' 1 1 1 1 OPEN /\n/\n" + SCHEDULE.split("/\n/\n", 1)[1]
    )
    (control,) = producer_controls(path, STEPS, ["P1"], unit_system="field")
    assert control.liquid_target.tolist() == [100.0, 0.0, 80.0, 80.0]
    path.write_text(SCHEDULE.replace("TSTEP\n10 /", "WHISTCTL\nLRAT /\nDATES\n11 'JAN' 2000 /\n/"))
    (control,) = producer_controls(
        path, STEPS, ["P1"], unit_system="field", history_control=["LRAT"]
    )
    assert control.liquid_target.tolist() == [100.0, 0.0, 80.0, 80.0]


def test_repeated_rates_are_expanded(tmp_path: Path) -> None:
    path = tmp_path / "Hist"
    path.write_text(
        SCHEDULE.replace("'P1' 'OPEN' 'ORAT' 60 40 0 3* 2000 /", "'P1' 'OPEN' 'ORAT' 2*50 /")
    )
    (control,) = producer_controls(
        path, STEPS, ["P1"], unit_system="field", history_control=["LRAT"]
    )
    assert control.liquid_target[0] == 100.0


def test_controls_anywhere_in_the_deck_are_refused(tmp_path: Path) -> None:
    """A WELTARG of a producer in the deck's own text, outside the schedule files."""
    model = _model(tmp_path, fit=False)
    deck = tmp_path / "deck.mako"
    for record, match in (("'P1' 'BHP' 50", "'P1' \\(P1\\)"), ("'P*' 'BHP' 50", "'P\\*'"),
                          ("'*PRODS' 'BHP' 50", "a well list"),
                          ("'${w}' 'BHP' 50", "templated")):  # fmt: skip
        deck.write_text(
            f"RUNSPEC\nSCHEDULE\nWHISTCTL\nLRAT /\nWELTARG\n{record} /\n/\nTSTEP\n1 /\n"
        )
        with pytest.raises(ValueError, match=match):
            model.check_simulator("opm_flow", {"deck_template_file": str(deck)})
    deck.write_text(
        "RUNSPEC\nSCHEDULE\nWHISTCTL\nLRAT /\nWELTARG\n'I1' 'BHP' 50 /\n/\nTSTEP\n1 /\n"
    )
    model.check_simulator("opm_flow", {"deck_template_file": str(deck)})  # an injector's


def test_the_deck_gives_its_unit_system_and_whistctl(tmp_path: Path) -> None:
    deck = tmp_path / "deck.mako"
    deck.write_text("RUNSPEC\nFIELD\nOIL\nWATER\nSCHEDULE\nWHISTCTL\nLRAT  /\nTSTEP\n1 /\n")
    settings = history_settings(deck)
    assert (settings.unit_system, settings.history_control) == ("field", ("LRAT",))
    assert not settings.templated
    deck.write_text(
        "RUNSPEC\nOIL\nWATER\nSCHEDULE\n% if x:\nWHISTCTL\nLRAT /\n% endif\nTSTEP\n1 /\n"
    )
    settings = history_settings(deck)
    assert settings.unit_system == "metric"
    assert settings.templated


def test_check_simulator_reads_the_deck_and_refuses_other_simulators(tmp_path: Path) -> None:
    model = _model(tmp_path, fit=False)
    deck = tmp_path / "deck.mako"
    deck.write_text("RUNSPEC\nMETRIC\nSCHEDULE\nWHISTCTL\nLRAT /\nTSTEP\n1 /\n")
    model.check_simulator("opm_flow", {"deck_template_file": str(deck)})
    assert model.unit_system == "metric"
    assert model.controls is not None
    assert model.controls["P1"].bhp_floor[0] == 1.01325
    with pytest.raises(ValueError, match="not one of opm_flow, eclipse"):
        model.check_simulator("geos", {})
    deck.write_text("RUNSPEC\nSCHEDULE\nWHISTCTL\nLRAT /\nWHISTCTL\nORAT /\nTSTEP\n1 /\n")
    with pytest.raises(ValueError, match="different modes"):
        model.check_simulator("eclipse", {"deck_template_file": str(deck)})
    deck.write_text(
        "RUNSPEC\nSCHEDULE\nWCONHIST\n'P1' 'OPEN' 'ORAT' 60 40 /\n/\nTSTEP\n1 /\n"
        "WHISTCTL\nLRAT /\nTSTEP\n1 /\n"
    )
    with pytest.raises(ValueError, match="WHISTCTL after a WCONHIST"):
        model.check_simulator("opm_flow", {"deck_template_file": str(deck)})


def test_the_additive_correction_reads_no_deck(tmp_path: Path) -> None:
    model = _model(tmp_path, correction="additive")
    model.check_simulator("geos", {})  # nothing to read, nothing refused
    assert model.summary_vectors == [("WBHP", "P1"), ("WBHP", "I1")]


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"producer_data": ["WOPR", "WGPR"]}, "not P1's"),
        ({"injector_data": ["WBHP", "WWIR"]}, "not I1's"),
        ({"bound_scale_wbhp": 0.0}, "bound_scale_wbhp"),
        ({"floor_tolerance": 1.0}, "floor_tolerance"),
        ({"correction": "logit"}, "correction must be"),
        ({"producer_data": ["WWCT", "WBHP"]}, "WOPR with its WWCT"),
        ({"bound_scale_wwct": 25.0}, r"bound_scale_wwct must be in \(0, 20\]"),
    ],
)
def test_unsupported_options_are_refused(
    tmp_path: Path, options: dict[str, object], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        _model(tmp_path, fit=False, **options)


def test_the_corrected_outputs_keep_the_bounds_and_the_target(tmp_path: Path) -> None:
    """Large weights (shifts near their bounds): every row in its bounds."""
    model = _model(tmp_path)
    for seed in range(5):
        y = _corrected(model, _theta(model, scale=5.0, seed=seed))
        opr, wct, bhp = y["WOPR:P1"], y["WWCT:P1"], y["WBHP:P1"]
        assert np.all((wct >= 0) & (wct <= 1))
        # Steps 1 and 4 on the target (100, 80): the liquid rate is it.
        np.testing.assert_allclose(opr[[0, 3]] / (1 - wct[[0, 3]]), [100.0, 80.0], rtol=1e-12)
        # Step 3 at the floor: the BHP as simulated, the oil rate within [0, T (1 - y_wct)].
        assert bhp[2] == FLOOR
        assert 0 <= opr[2] <= 80.0 * (1 - wct[2])
        # Step 2 shut: rates as simulated; the BHP (measured) corrected within +-5 %.
        assert (opr[1], wct[1]) == (0.0, 0.0)
        ratio = (bhp[[0, 1, 3]] - FLOOR) / (np.array([2000.0, 2300.0, 1800.0]) - FLOOR)
        assert np.all((ratio >= math.exp(-0.05) - 1e-12) & (ratio <= math.exp(0.05) + 1e-12))
        injector = y["WBHP:I1"] / np.array([2600.0, 2650.0, 2700.0, 2750.0])
        assert np.all((injector >= math.exp(-0.05) - 1e-12) & (injector <= math.exp(0.05) + 1e-12))


@pytest.mark.parametrize("shut_wells", ["zero", "ignore"])
def test_a_shut_producers_rates_are_inert_whatever_shut_wells_says(
    tmp_path: Path, shut_wells: str
) -> None:
    model = _model(tmp_path, shut_wells=shut_wells)
    y = _corrected(model, _theta(model, scale=5.0))
    assert (y["WOPR:P1"][1], y["WWCT:P1"][1]) == (0.0, 0.0)
    assert y["WBHP:P1"][1] != 2300.0  # measured while shut: corrected


def test_the_stored_residual_is_y_minus_g(tmp_path: Path) -> None:
    """``MEC:<type>`` keys give ``y - g`` with ``g`` the planted summary; the data keys too."""
    model = _model(tmp_path)
    theta = _theta(model)
    keys = _keys()
    mec = [DataKey(k.time, "MEC:" + k.datatype) for k in keys]
    values = model.state_residuals(_States(), theta, keys + mec)
    y = _corrected(model, theta)
    states = _States()
    for i, key in enumerate(keys):
        output, _, well = key.datatype.partition(":")
        g = states.well_vector(output, well, DATES.index(key.time) + 1)
        expected = y[key.datatype][DATES.index(key.time)] - g
        assert values[i] == values[len(keys) + i] == pytest.approx(expected, abs=1e-12)


def test_the_residuals_are_the_kernels_outputs_minus_g(tmp_path: Path) -> None:
    """An expectation built outside ``control_aware_residuals``: z from the network, the
    kernels on the planted summary and the schedule's controls, minus ``g``."""
    from apex.algorithms.model_error.bounded import (
        classify_producer,
        injector_bhp,
        producer_outputs,
    )

    model = _model(tmp_path)
    theta = _theta(model, scale=4.0)
    states = _States()
    shifts = model.well_residuals(model.features(states), theta)
    v = {k: np.array(x) for k, x in states.vectors.items()}
    assert model.controls is not None
    control = model.controls["P1"]
    open_ = np.array([True, False, True, True])
    state = classify_producer(v["WOPR", "P1"], v["WWCT", "P1"], v["WBHP", "P1"],
                              control.liquid_target, control.bhp_floor, open_,
                              floor_tolerance=1e-3, target_tolerance=1e-3)  # fmt: skip
    assert state.tolist() == [1, 0, 2, 1]  # rate, shut, floor, rate
    y = producer_outputs(state, v["WOPR", "P1"], v["WWCT", "P1"], v["WBHP", "P1"],
                         control.liquid_target, control.bhp_floor, shifts["WOPR:P1"],
                         shifts["WWCT:P1"], shifts["WBHP:P1"])  # fmt: skip
    expected = {
        "WOPR:P1": y[0] - v["WOPR", "P1"],
        "WWCT:P1": y[1] - v["WWCT", "P1"],
        "WBHP:P1": y[2] - v["WBHP", "P1"],
        "WBHP:I1": injector_bhp(v["WBHP", "I1"], shifts["WBHP:I1"]) - v["WBHP", "I1"],
    }
    keys = _keys()
    found = model.state_residuals(states, theta, keys)
    for i, key in enumerate(keys):
        assert found[i] == expected[key.datatype][DATES.index(key.time)]


def test_the_effective_simulator_gives_the_corrected_outputs(tmp_path: Path) -> None:
    """Through ``ModelErrorSimulator.run``: the deck's ``g`` plus the residual is ``y``."""
    from apex.core.simulation import MemberInput
    from apex.simulation.model_error import ModelErrorSimulator

    class _Deck:
        needs_work_dir = True

        def simulate(self, member: MemberInput) -> Path:
            assert set(member.state) == {"x"}
            return tmp_path / "CASE"

        def read(self, case: Path, keys: Sequence[DataKey]) -> NDArray[np.float64]:
            states = _States()
            found = []
            for key in keys:
                output, _, well = key.datatype.partition(":")
                found.append(states.well_vector(output, well, DATES.index(key.time) + 1))
            return np.array(found)

        def clean(self, case: Path) -> None:
            pass

        def run(self, member: MemberInput, keys: Sequence[DataKey]) -> NDArray[np.float64]:
            return self.read(self.simulate(member), keys)

    model = _model(tmp_path)
    model.case_states = lambda case: _States()  # type: ignore[method-assign]
    theta = _theta(model, scale=5.0)
    member = MemberInput(member_id=0, state={"x": np.zeros(1), "nn_params": theta},
                         work_dir=tmp_path)  # fmt: skip
    found = ModelErrorSimulator(_Deck(), model).run(member, _keys())
    y = _corrected(model, theta)
    expected = [y[k.datatype][DATES.index(k.time)] for k in _keys()]
    np.testing.assert_allclose(found, expected, rtol=1e-13)
    wct = [i for i, k in enumerate(_keys()) if k.datatype == "WWCT:P1"]
    opr = [i for i, k in enumerate(_keys()) if k.datatype == "WOPR:P1"]
    # On the target at steps 1 and 4 (100 and 80): the forecast's liquid rate is it.
    liquid = found[opr] / (1 - found[wct])
    np.testing.assert_allclose(liquid[[0, 3]], [100.0, 80.0], rtol=1e-12)


class _NoSummary:
    """Block states without summary vectors, as a surrogate's."""

    label = "surrogate states"

    def __init__(self) -> None:
        self._states = _States()
        self.active, self.static = self._states.active, self._states.static
        self.restart, self.wbhp = self._states.restart, self._states.wbhp
        self.report_dates = self._states.report_dates


def test_states_without_summary_vectors_are_refused(tmp_path: Path) -> None:
    model = _model(tmp_path)
    with pytest.raises(SimulationError, match="no summary vectors"):
        model.state_residuals(_NoSummary(), _theta(model), _keys())


def test_unreachable_observations_are_refused(tmp_path: Path) -> None:
    """Outside the bounds by more than three standard deviations (1 here): refused."""
    model = _model(tmp_path, fit=False)
    for changed, match in (
        ({"WWCT:P1@2000-01-02": 4.2}, "WWCT:P1"),
        ({"WOPR:P1@2000-02-01": 85.0}, r"WOPR:P1 at 2000-02-01 is 85, outside \[0, 80\]"),
        ({"WBHP:P1@2000-01-02": 10.0}, "WBHP:P1"),
        ({"WBHP:I1@2000-01-02": -4.0}, "WBHP:I1"),
    ):
        with pytest.raises(ValueError, match=match):
            model.fit(_observations(**changed))
    model.fit(_observations(**{"WOPR:P1@2000-01-02": 100.0}))  # on its bound: reachable


def test_noisy_observations_just_outside_the_bounds_are_counted(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    model = _model(tmp_path, fit=False)
    model.fit(_observations(**{"WWCT:P1@2000-01-02": 1.5, "WBHP:P1@2000-01-02": FLOOR - 2.9}))
    assert "2 observation(s) lie outside their bounds" in caplog.text
    with pytest.raises(ValueError, match="reach_sigmas = 0"):
        _model(tmp_path, fit=False, reach_sigmas=0.0).fit(
            _observations(**{"WWCT:P1@2000-01-02": 1.5})
        )


def test_fit_needs_the_history_controls(tmp_path: Path) -> None:
    path = tmp_path / "Hist"
    path.write_text(SCHEDULE)
    model = PGLSTMModel(schedule_file=path, report_steps=STEPS, producers=["P1"],
                        injectors=["I1"], hidden_size=3, correction="control_aware")  # fmt: skip
    with pytest.raises(ValueError, match="history controls before the observations"):
        model.fit(_observations())


def test_the_summary_must_hold_every_producers_rates_and_water_cut(tmp_path: Path) -> None:
    assert set(_model(tmp_path, fit=False).summary_vectors) == {
        ("WBHP", "P1"), ("WBHP", "I1"), ("WOPR", "P1"), ("WWCT", "P1")}  # fmt: skip


def test_the_mask_covers_the_water_cuts_head_for_the_oil_rate(tmp_path: Path) -> None:
    """Finite differences: nothing moves a datum outside the mask; WOPR follows WWCT's head."""
    model = _model(tmp_path, causal_mask=True)
    keys = _keys()
    mask = model.parameter_mask(keys)
    additive = _model(tmp_path, causal_mask=True, correction="additive").parameter_mask(keys)
    theta = _theta(model, scale=1.0)
    base = model.state_residuals(_States(), theta, keys)
    moved = np.zeros_like(mask)
    for j in range(model.n_params):
        step = theta.copy()
        step[j] += 1e-3
        moved[j] = model.state_residuals(_States(), step, keys) != base
    assert not np.any(moved & ~mask)
    # The oil rate on its target (step 1) moves with parameters the additive mask leaves out:
    # the water cut's head at that step.
    wopr = keys.index(DataKey(DATES[0], "WOPR:P1"))
    assert np.any(moved[:, wopr] & ~additive[:, wopr])
    assert np.all(mask[:, wopr] >= additive[:, wopr])
