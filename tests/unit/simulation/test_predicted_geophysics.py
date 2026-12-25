"""Geophysical data from a field surrogate's predicted fields.

A :class:`~apex.simulation.predicted_case.PredictedCase` holding a written deck case's own
arrays forecasts what the case's files do, bit for bit (AVO maps, traces and differences,
gravity, displacement), inactive cells included; static arrays come from the member's state
or the pack's shared ones, or are refused; the pack's exact initial state is the baseline
when it was equal in every run. Saturations off the simplex (above or, every phase
predicted, below 1) are projected and counted, and beyond the round-off allowance stop the
run, as do negative predicted pressures, pore volumes and densities and refusals of
predicted quantities; a porosity beyond the petro-elastic model's range stays the member's
failure. :class:`~apex.simulation.surrogate.SurrogateSimulator` splits a member's keys
between its own, field responses and geophysics, and pickles and copies its forward model;
without one it is unchanged. The case files are written with resdata
(``tests/conftest.py``); no simulator runs.
"""

import dataclasses
import datetime as dt
import json
import pickle
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
from numpy.typing import NDArray

from apex.algorithms.geophysics import Geertsma, GeophysicsModelError, StandardModel, Zoeppritz
from apex.algorithms.geophysics.petro_elastic import (
    FlowState,
    PetroElasticError,
    SoftSandModel,
)
from apex.algorithms.geophysics.reflectivity import EvanescentWaveError
from apex.algorithms.geophysics.registries import avo_attributes
from apex.algorithms.surrogates.domain import refuse_outside
from apex.core.errors import (
    ConfigError,
    DatedRefusal,
    MemberRefusal,
    SimulationError,
    SurrogateDomainError,
    SurrogateFieldError,
    TransientSimulationError,
)
from apex.core.simulation import GeophysicalForwardModel, MemberFailure, MemberInput
from apex.core.surrogates import SurrogateCapabilities, SurrogateModel
from apex.domain.case_state import ReferencePack
from apex.domain.config import GeophysicsSection, HistoryMatchConfig
from apex.domain.observations import DataKey, ObservationSet
from apex.domain.surrogate import SnapshotProvenance, TrainingDomain
from apex.execution.local import SerialExecutor, run_one
from apex.services import composition, surrogates
from apex.simulation.eclipse_files import EclipseFiles
from apex.simulation.geophysics import CaseState
from apex.simulation.predicted_case import ON_SIMPLEX, PredictedCase
from apex.simulation.surrogate import SurrogateSimulator
from apex.workflows.geophysics import (
    AVOSurvey,
    CaseView,
    CellPressure,
    CellTemperature,
    GeophysicsModel,
    PemParameter,
    build_geophysics_model,
)
from apex.workflows.history_matching import check_failure_choices
from apex.workflows.predicted_geophysics import PredictedGeophysics, predicted_quantity
from apex.workflows.surrogate_forecasts import ActiveModel

type Array = NDArray[np.float64]

SHAPE = (3, 2, 2)
N_CELLS = 12
JAN, JUL, OCT = dt.date(2020, 1, 1), dt.date(2020, 7, 1), dt.date(2020, 10, 1)
ACTNUM = [1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1]
ACTIVE = np.asarray(ACTNUM, dtype=bool)
N_ACTIVE = 11
POROSITY = np.linspace(0.2, 0.3, N_ACTIVE)
STATIONS = np.array([[50.0, 50.0, 300.0], [150.0, 100.0, 300.0], [-400.0, 250.0, 280.0]])
FIELDS = ("PRESSURE", "SWAT", "OIL_DEN", "WAT_DEN", "RPORV")


def _restarts() -> dict[dt.date, dict[str, Any]]:
    return {
        JAN: {"PRESSURE": 200.0, "SWAT": 0.3, "OIL_DEN": 800.0, "WAT_DEN": 1000.0,
              "RPORV": 12000.0},
        JUL: {"PRESSURE": np.linspace(170.0, 190.0, N_ACTIVE),
              "SWAT": np.linspace(0.2, 0.8, N_ACTIVE), "OIL_DEN": 790.0, "WAT_DEN": 1010.0,
              "RPORV": np.linspace(11800, 11900, N_ACTIVE)},
        OCT: {"PRESSURE": 165.0, "SWAT": np.linspace(0.3, 0.9, N_ACTIVE), "OIL_DEN": 785.0,
              "WAT_DEN": 1012.0, "RPORV": np.linspace(11700, 11850, N_ACTIVE)},
    }  # fmt: skip


@pytest.fixture
def written(
    tmp_path: Path, write_grid: Callable[..., Path], write_case: Callable[..., Path]
) -> tuple[Path, Path]:
    """The reference grid and a member's written case (oil and water)."""
    grid = write_grid(tmp_path / "REF.EGRID", SHAPE, actnum=ACTNUM)
    case = write_case(tmp_path / "m" / "C", SHAPE, _restarts(), actnum=ACTNUM, porosity=POROSITY)
    return grid, case


def _avo_section(grid: Path, **options: Any) -> GeophysicsSection:  # noqa: ANN401
    avo = {
        "angles": [10, 12.5],
        "wavelet": {"frequency": 45.0, "length": 0.05},
        "overburden": {"vp": 2450.0, "vs": 849.0, "density": 2300.0},
        "times": {"start": 1.62, "end": 1.66, "step": 0.002},
        **options,
    }
    return GeophysicsSection.model_validate(
        {
            "pem": {"name": "standard"},
            "overburden_pressure": {"gradient": 22600.0, "surface": 101325.0},
            "grid_file": grid,
            "data": [{"kind": "avo", "datatype": "avo", "vintages": ["2020-07-01", "2020-10-01"],
                      "options": avo}],
        }
    )  # fmt: skip


def _avo_model(section: GeophysicsSection) -> GeophysicsModel:
    d = section.data[0].avo()
    attribute = avo_attributes.create("trace" if d.form == "traces" else d.attribute)
    return build_geophysics_model(section, StandardModel(), [Zoeppritz()], [attribute])


def _station_model(grid: Path, tmp_path: Path, **displacement: Any) -> GeophysicsModel:  # noqa: ANN401
    np.save(tmp_path / "stations.npy", STATIONS)
    stations = {"file": str(tmp_path / "stations.npy")}
    section = GeophysicsSection.model_validate(
        {
            "grid_file": grid,
            "data": [
                {"kind": "gravity", "datatype": "grav", "vintages": ["2020-07-01", "2020-10-01"],
                 "options": {"baseline": "2020-01-01", "stations": stations}},
                {"kind": "seafloor_displacement", "datatype": "sub",
                 "vintages": ["2020-07-01", "2020-10-01"],
                 "options": {"baseline": "2020-01-01", "stations": stations, **displacement}},
            ],
        }
    )  # fmt: skip
    return build_geophysics_model(
        section, None, [None, None], [None, None], None, [None, Geertsma()]
    )


def _displacement_model(grid: Path, tmp_path: Path, **options: Any) -> GeophysicsModel:  # noqa: ANN401
    """A model of seafloor displacement alone."""
    np.save(tmp_path / "stations.npy", STATIONS)
    section = GeophysicsSection.model_validate(
        {
            "grid_file": grid,
            "data": [
                {"kind": "seafloor_displacement", "datatype": "sub", "vintages": ["2020-07-01"],
                 "options": {"baseline": "2020-01-01",
                             "stations": {"file": str(tmp_path / "stations.npy")}, **options}},
            ],
        }
    )  # fmt: skip
    return build_geophysics_model(section, None, [None], [None], None, [Geertsma()])


def _keys(model: GeophysicsModel) -> list[DataKey]:
    """Every key of every field at every vintage."""
    sizes = model.field_sizes()
    return [
        DataKey(t, name, i)
        for name, times in model.field_vintages().items()
        for t in times
        for i in range(sizes[name])
    ]


def _pack(
    case: Path, *, statics: Sequence[str] | None = None, exact: bool = True,
    initial: Mapping[str, Array] | None = None,
) -> ReferencePack:  # fmt: skip
    """A pack of the written case's own grid, units, INIT arrays and first restart."""
    reader = EclipseFiles(case)
    names = sorted(reader.static_names()) if statics is None else statics
    shared = {n: reader.static(n) for n in names if reader.static(n).size == N_ACTIVE}
    first = reader.times()[0]
    return ReferencePack(
        grid=reader.corner_geometry(),
        unit_system=reader.unit_system,
        phases=reader.phases,
        statics=shared,
        start="2020-01-01",
        initial=reader.state(first, FIELDS) if initial is None else initial,
        initial_equal=exact,
        field_times=("2020-01-01", "2020-07-01", "2020-10-01"),
    )


def _whole(active: Array) -> Array:
    """Lay active cells' values on the whole grid (F order), 0 at the inactive cell."""
    out = np.zeros(N_CELLS)
    out[ACTIVE] = active
    return out


def _fields(case: Path, names: Sequence[str], times: Sequence[str]) -> dict[str, Array]:
    """The written case's arrays as a surrogate's whole-grid fields ``(n_cells, n_times)``."""
    reader = EclipseFiles(case)
    by_date = {t.date: t for t in reader.times()}
    return {
        name: np.column_stack(
            [_whole(reader.state(by_date[dt.date.fromisoformat(t)], [name])[name]) for t in times]
        )
        for name in names
    }


def _forecast(
    forward: PredictedGeophysics, case: Path, keys: Sequence[DataKey],
    state: Mapping[str, Any] | None = None,
) -> Array:  # fmt: skip
    times = forward.field_times(keys)
    names = forward.field_names(keys, FIELDS)
    return forward.forecast(0, state or {}, _fields(case, names, times), times, keys)


def test_a_predicted_case_forecasts_what_the_case_files_do_bit_for_bit(
    tmp_path: Path, written: tuple[Path, Path]
) -> None:
    grid, case = written
    models = [
        _avo_model(_avo_section(grid)),
        _avo_model(_avo_section(grid, form="traces", four_d="differences", baseline="2020-01-01")),
        _avo_model(_avo_section(grid, four_d="differences", baseline="2020-01-01",
                                baseline_mode="rolling")),
        _station_model(grid, tmp_path, compressibility=1e-9),
        _station_model(grid, tmp_path, compressibility=1e-9, volume="pore"),
        _station_model(grid, tmp_path, volume_change="pore_volume"),
    ]  # fmt: skip
    for exact in (True, False):
        pack = _pack(case, exact=exact)
        for model in models:
            keys = _keys(model)
            expected = model.forecast_reader(EclipseFiles(case), keys)
            got = _forecast(PredictedGeophysics(model, pack), case, keys)
            assert got.tobytes() == expected.tobytes()
            assert np.abs(expected).max() > 0


def test_the_predicted_case_reads_active_cells_and_states_the_decks_units(
    written: tuple[Path, Path],
) -> None:
    _, case = written
    pack = _pack(case)
    fields = _fields(case, ["PRESSURE"], ["2020-07-01"])
    fields["PRESSURE"][~ACTIVE] = np.nan  # an inactive cell's value is never read
    predicted = PredictedCase(pack, fields, ["2020-07-01"])
    reader = EclipseFiles(case)
    july = next(t for t in predicted.times() if t.date == JUL)
    deck = next(t for t in reader.times() if t.date == JUL)
    got = predicted.state(july, ["PRESSURE"])["PRESSURE"]
    assert got.tobytes() == reader.state(deck, ["PRESSURE"])["PRESSURE"].tobytes()
    assert predicted.unit("PRESSURE") == reader.unit("PRESSURE") == "bar"
    assert predicted.phases == reader.phases
    assert predicted.mesh().cells == N_ACTIVE
    assert [t.date for t in predicted.times()] == [JAN, JUL]  # the pack's start, exact


def test_static_arrays_from_the_state_from_the_pack_or_refused(
    written: tuple[Path, Path],
) -> None:
    grid, case = written
    model = _avo_model(_avo_section(grid))
    keys = _keys(model)
    expected = model.forecast_reader(EclipseFiles(case), keys)
    # PORO is the member's own: whole-grid state values (what the INIT holds, as float32).
    poro = _whole(EclipseFiles(case).static("PORO"))
    pack = _pack(case, statics=["DEPTH"])
    forward = PredictedGeophysics(model, pack, {"PORO": "poro"})
    got = _forecast(forward, case, keys, {"poro": poro})
    assert got.tobytes() == expected.tobytes()
    # One value per active cell is taken too.
    got = _forecast(forward, case, keys, {"poro": poro[ACTIVE]})
    assert got.tobytes() == expected.tobytes()
    # Neither declared nor shared: refused, naming the array.
    with pytest.raises(ConfigError, match="static array PORO is neither declared"):
        _forecast(PredictedGeophysics(model, pack), case, keys)
    with pytest.raises(ConfigError, match="state variable 'poro', which the member"):
        _forecast(forward, case, keys, {})
    # A float64 state is read as a deck's INIT holds it, rounded to float32.
    fine = np.linspace(0.2, 0.3, N_ACTIVE) + 1e-9
    read = PredictedCase(pack, {}, [], state={"poro": fine}, static_from_state={"P": "poro"})
    got = read.static("P")
    assert got.dtype == np.float64
    assert got.tobytes() == fine.astype(np.float32).astype(np.float64).tobytes()
    assert not np.array_equal(got, fine)


def test_field_times_are_matched_by_their_place_not_their_spelling(
    written: tuple[Path, Path],
) -> None:
    _, case = written
    swat = _whole(np.full(N_ACTIVE, 0.5))[:, None]
    predicted = PredictedCase(_pack(case), {"SWAT": swat}, [" 2020-07-01 "])
    assert [t.date for t in predicted.times()] == [JAN, JUL]
    assert predicted.state(predicted.times()[1], ["SWAT"])["SWAT"].tobytes() == (
        np.full(N_ACTIVE, 0.5).tobytes()
    )
    with pytest.raises(ConfigError, match="2020-07-02 are not field times"):
        PredictedCase(_pack(case), {"SWAT": swat}, ["2020-07-02"])


def test_the_baseline_is_the_packs_exact_state_or_a_predicted_one(
    written: tuple[Path, Path],
) -> None:
    grid, case = written
    model = _avo_model(_avo_section(grid, four_d="differences", baseline="2020-01-01"))
    keys = _keys(model)
    expected = model.forecast_reader(EclipseFiles(case), keys)
    exact = PredictedGeophysics(model, _pack(case, exact=True))
    predicted = PredictedGeophysics(model, _pack(case, exact=False))
    assert exact.field_times(keys) == ("2020-07-01", "2020-10-01")
    assert predicted.field_times(keys) == ("2020-01-01", "2020-07-01", "2020-10-01")
    # A predicted baseline off the deck's moves the differences; the exact one cannot.
    times = predicted.field_times(keys)
    fields = _fields(case, FIELDS, times)
    fields["PRESSURE"][:, 0] += 5.0
    moved = predicted.forecast(0, {}, fields, times, keys)
    assert not np.array_equal(moved, expected)
    kept = exact.forecast(0, {}, fields, times, keys)  # its start is the pack's
    assert kept.tobytes() == expected.tobytes()


def test_a_pack_lacking_what_its_exact_start_must_give_is_refused(
    written: tuple[Path, Path],
) -> None:
    grid, case = written
    model = _avo_model(_avo_section(grid, four_d="differences", baseline="2020-01-01"))
    reader = EclipseFiles(case)
    initial = reader.state(reader.times()[0], ["PRESSURE"])
    forward = PredictedGeophysics(model, _pack(case, initial=initial))
    with pytest.raises(
        ConfigError, match="reads SWAT at 2020-01-01, which the reference pack's initial"
    ):
        forward.field_names(_keys(model), FIELDS)


def test_fields_the_surrogate_does_not_predict_are_refused(written: tuple[Path, Path]) -> None:
    grid, case = written
    model = _avo_model(_avo_section(grid))
    forward = PredictedGeophysics(model, _pack(case))
    with pytest.raises(ConfigError, match="reads PRESSURE, which the surrogate does not"):
        forward.field_names(_keys(model), ["SWAT"])
    with pytest.raises(ConfigError, match="no SOIL, SWAT"):
        forward.field_names(_keys(model), ["PRESSURE"])
    # The oil saturation is 1 minus the water's; the densities are not read (standard).
    assert forward.field_names(_keys(model), [*FIELDS, "SGAS"]) == ("PRESSURE", "SWAT")


def test_a_survey_reading_the_flow_state_needs_the_saturations(
    tmp_path: Path, written: tuple[Path, Path]
) -> None:
    grid, case = written
    # Displacement from the pressure change reads the flow state (pressure and saturations).
    model = _displacement_model(grid, tmp_path, compressibility=1e-9)
    assert getattr(model.surveys_for(_keys(model))[0], "reads_flow_state", True)
    forward = PredictedGeophysics(model, _pack(case))
    with pytest.raises(ConfigError, match="no SOIL, SWAT"):
        forward.field_names(_keys(model), ["PRESSURE"])
    assert forward.field_names(_keys(model), ["PRESSURE", "SWAT"]) == ("PRESSURE", "SWAT")
    # From RPORV alone it reads neither.
    model = _displacement_model(grid, tmp_path, volume_change="pore_volume")
    assert not getattr(model.surveys_for(_keys(model))[0], "reads_flow_state", True)
    forward = PredictedGeophysics(model, _pack(case))
    assert forward.field_names(_keys(model), ["RPORV"]) == ("RPORV",)
    # Predicted but not read: neither asked of the surrogate nor checked. A water
    # saturation 0.5 off the simplex does not stop a run that reads none.
    assert forward.field_names(_keys(model), ["RPORV", "PRESSURE", "SWAT"]) == ("RPORV",)
    simulator, fake = _surrogate(case, forward)
    fake.fields["SWAT"] = fake.fields["SWAT"] + 0.5
    keys = _keys(model)
    got = simulator.run(_member(), keys)
    assert got.tobytes() == model.forecast_reader(EclipseFiles(case), keys).tobytes()
    assert fake.calls == [(("RPORV",), ("2020-07-01",))]


def _projection_case(
    case: Path, swat: Array, sgas: Array | None = None, soil: Array | None = None,
    **more: Array,
) -> PredictedCase:  # fmt: skip
    """A predicted case at JUL with the given arrays over the active cells."""
    pack = _pack(case)
    phases = ("oil", "water", "gas") if sgas is not None else pack.phases
    pack = ReferencePack(pack.grid, pack.unit_system, phases, pack.statics, pack.start,
                         pack.initial, pack.initial_equal, pack.field_times)  # fmt: skip
    given = {"SWAT": swat, "SGAS": sgas, "SOIL": soil, **more}
    fields = {name: _whole(a)[:, None] for name, a in given.items() if a is not None}
    return PredictedCase(pack, fields, ["2020-07-01"], member_id=4)


def _settled(predicted: PredictedCase) -> dict[str, Array]:
    """The saturations the case state reads of a predicted case at JUL (as a deck run's)."""
    _, saturations, _ = CaseState(predicted).flow_state(JUL, densities=False)
    return saturations


def test_saturations_are_measured_and_left_to_the_case_state(written: tuple[Path, Path]) -> None:
    _, case = written
    pressure = np.full(N_ACTIVE, 200.0)
    swat = np.full(N_ACTIVE, 0.5)
    swat[2], swat[5] = 1.02, -0.01
    predicted = _projection_case(case, swat, PRESSURE=pressure)
    got = predicted.state(predicted.times()[1], ["SWAT"])["SWAT"]
    assert got.tobytes() == swat.tobytes()  # not changed: the case state settles them
    assert predicted.projected_cells == 2
    assert predicted.largest_change == pytest.approx(0.02)
    assert predicted.suspect
    settled = _settled(predicted)
    assert (settled["water"][2], settled["oil"][2]) == (1.0, 0.0)
    assert (settled["water"][5], settled["oil"][5]) == (0.0, 1.0)
    # Three phases: the two predicted sum to 1.02, so the derived oil's -0.02 is clipped.
    sgas = np.full(N_ACTIVE, 0.2)
    sgas[3] = 0.42
    swat = np.full(N_ACTIVE, 0.5)
    swat[3] = 0.6
    predicted = _projection_case(case, swat, sgas, PRESSURE=pressure)
    both = predicted.state(predicted.times()[1], ["SWAT", "SGAS"])
    assert both["SWAT"].tobytes() == swat.tobytes()
    assert predicted.projected_cells == 1
    assert predicted.largest_change == pytest.approx(0.02)
    settled = _settled(predicted)
    assert settled["water"][3] + settled["gas"][3] == pytest.approx(1.0)
    assert settled["water"][3] / settled["gas"][3] == pytest.approx(0.6 / 0.42)


def test_a_tiny_overshoot_is_counted_as_round_off_not_suspect(written: tuple[Path, Path]) -> None:
    _, case = written
    swat = np.full(N_ACTIVE, 0.5)
    swat[2] = -1e-12
    predicted = _projection_case(case, swat)
    predicted.state(predicted.times()[1], ["SWAT"])
    assert predicted.projected_cells == 0
    assert 0 < predicted.largest_change <= ON_SIMPLEX
    assert not predicted.suspect


def test_float32_saturations_on_the_simplex_read_as_a_deck_runs(
    tmp_path: Path, write_case: Callable[..., Path]
) -> None:
    """Every phase predicted, float32 values summing to 1 in float32 (not in float64): the
    case state reads the predicted case exactly as the deck run's files, nothing counted."""
    rng = np.random.default_rng(7)
    a = rng.uniform(0.0, 0.6, 400).astype(np.float32)
    b = rng.uniform(0.0, 0.4, 400).astype(np.float32)
    c = np.float32(1.0) - a - b
    exact = np.flatnonzero((a + b) + c == np.float32(1.0))[:N_ACTIVE]
    a, b, c = a[exact], b[exact], c[exact]
    wide = [v.astype(np.float64) for v in (a, b, c)]
    assert (wide[0] + wide[1] + wide[2] != 1.0).any()  # round-off for the case state
    restart = {"PRESSURE": 200.0, "SOIL": a, "SWAT": b, "SGAS": c}
    deck = write_case(tmp_path / "g" / "C", SHAPE, {JAN: restart, JUL: restart},
                      actnum=ACTNUM, porosity=POROSITY, phases=7)  # fmt: skip
    reader = EclipseFiles(deck)
    names = ["PRESSURE", "SOIL", "SWAT", "SGAS"]
    pack = _pack(deck, initial=reader.state(reader.times()[0], names))
    assert pack.phases == ("oil", "water", "gas")
    predicted = PredictedCase(pack, _fields(deck, names, ["2020-07-01"]), ["2020-07-01"])
    deck_p, deck_s, _ = CaseState(reader).flow_state(JUL, densities=False)
    got_p, got_s, _ = CaseState(predicted).flow_state(JUL, densities=False)
    assert got_p.tobytes() == deck_p.tobytes()
    for phase in pack.phases:
        assert got_s[phase].tobytes() == deck_s[phase].tobytes()
    assert predicted.projected_cells == 0
    assert not predicted.suspect


def test_with_every_phase_predicted_a_deficit_is_counted_and_an_empty_cell_refused(
    written: tuple[Path, Path],
) -> None:
    _, case = written
    pressure = np.full(N_ACTIVE, 200.0)
    soil, swat, sgas = np.full(N_ACTIVE, 0.5), np.full(N_ACTIVE, 0.3), np.full(N_ACTIVE, 0.2)
    soil[1], swat[1], sgas[1] = 0.33, 0.33, 0.33  # sums to 0.99: within the slack
    predicted = _projection_case(case, swat, sgas, soil, PRESSURE=pressure)
    got = predicted.state(predicted.times()[1], ["SOIL", "SWAT", "SGAS"])
    assert got["SOIL"].tobytes() == soil.tobytes()
    assert predicted.projected_cells == 1
    assert predicted.largest_change == pytest.approx(0.01)
    settled = _settled(predicted)
    assert settled["oil"][1] == pytest.approx(1 / 3)
    # 0.3 + 0.3 + 0.1 = 0.7: 0.3 of the fluid missing, beyond the slack.
    soil[1], swat[1], sgas[1] = 0.3, 0.3, 0.1
    predicted = _projection_case(case, swat, sgas, soil)
    with pytest.raises(SurrogateFieldError) as error:
        predicted.state(predicted.times()[1], ["SOIL"])
    assert error.value.members == (4,)
    # Plain words (the user, 2026-12-22): which fault, the worst value and its cell, how
    # many active cells are beyond the limit, why the run stops and what can be done.
    message = str(error.value)
    assert message.startswith(
        "member 4 at 2020-07-01: the surrogate's predicted saturations do not add up to 1: "
        "worst sum 0.7 in cell (2, 1, 1) ("
    )
    assert "1 of 11 active cells are off by more than 0.03." in message
    assert "too far off to compute seismic or gravity data from" in message
    assert "apex surrogate check" in message
    assert predicted.projections[JUL].cells == 1
    # No fluid at all (each 0 or below): refused outright.
    for empty in (0.0, -0.01):
        soil[1] = swat[1] = sgas[1] = empty
        predicted = _projection_case(case, swat, sgas, soil)
        with pytest.raises(
            SurrogateFieldError,
            match=r"(?s)all 0 or below in 1 of 11 active cells, so those cells "
            r"hold no fluid \(e\.g\. cell \(2, 1, 1\): .*Why the run stops: a cell must hold"
        ):  # fmt: skip
            predicted.state(predicted.times()[1], ["SOIL"])


def test_the_message_describes_the_cell_that_stopped_the_run(written: tuple[Path, Path]) -> None:
    """Not the largest value outside 0 to 1 elsewhere: cell A's SOIL -0.029 lies within the
    limit; cell B, after the inactive cell, adds up to 1.04 once clipped and stops the run."""
    _, case = written
    soil, swat, sgas = np.full(N_ACTIVE, 0.5), np.full(N_ACTIVE, 0.3), np.full(N_ACTIVE, 0.2)
    soil[1], swat[1], sgas[1] = -0.029, 0.5, 0.529  # cell A: within the limit
    soil[5], swat[5], sgas[5] = -0.02, 0.52, 0.52  # cell B, (1, 1, 2): 1.04 once clipped
    predicted = _projection_case(case, swat, sgas, soil)
    with pytest.raises(SurrogateFieldError) as error:
        predicted.state(predicted.times()[1], ["SOIL"])
    message = str(error.value)
    assert message.startswith(
        "member 4 at 2020-07-01: the surrogate's predicted saturations do not add up to 1: "
        "worst sum 1.04 in cell (1, 1, 2) ("
    ), message
    assert "values below 0 or above 1 counted as 0 or 1)" in message
    assert "1 of 11 active cells are off by more than 0.03." in message
    assert "-0.029" not in message


def test_the_limit_is_a_deck_runs_a_value_or_the_sum_off_by_more_than_it(
    written: tuple[Path, Path],
) -> None:
    """The user's limit, as CaseState.flow_state's (2026-12-22): SOIL 1.02 with SWAT 0.02
    is within it (the value and the clipped sum are off by 0.02), though clipping and
    scaling move SOIL by about 0.04; it is read as a deck run's arrays would be."""
    _, case = written
    soil, swat, sgas = np.full(N_ACTIVE, 0.5), np.full(N_ACTIVE, 0.3), np.full(N_ACTIVE, 0.2)
    soil[1], swat[1], sgas[1] = 1.02, 0.02, 0.0
    predicted = _projection_case(case, swat, sgas, soil, PRESSURE=np.full(N_ACTIVE, 200.0))
    predicted.state(predicted.times()[1], ["SOIL"])  # no stop
    assert predicted.largest_change > 0.03  # moved more than the limit, yet within it
    settled = _settled(predicted)
    assert settled["oil"][1] == pytest.approx(1.0 / 1.02)


def test_a_sum_off_by_more_than_the_limit_stops_though_every_value_is_in_range(
    written: tuple[Path, Path],
) -> None:
    _, case = written
    soil, swat, sgas = np.full(N_ACTIVE, 0.5), np.full(N_ACTIVE, 0.3), np.full(N_ACTIVE, 0.2)
    soil[1], swat[1], sgas[1] = 0.5, 0.45, 0.0  # sums to 0.95
    predicted = _projection_case(case, swat, sgas, soil, PRESSURE=np.full(N_ACTIVE, 200.0))
    with pytest.raises(SurrogateFieldError, match=r"do not add up to 1: worst sum 0\.95"):
        predicted.state(predicted.times()[1], ["SOIL"])


def test_whose_follows_the_date_refused_and_a_surveys_own_word(
    avo: tuple[Path, GeophysicsModel, PredictedGeophysics],
) -> None:
    """On a real predicted case, by the date the refusal names, not the date read last
    (surveys cache per date): at the pack's initial date a refusal is every member's, at a
    predicted date the surrogate's (a pressure) or unclear (a mixed modulus); a survey's
    MemberRefusal is the member's whatever kernel refusal lies behind it, but not when it
    was suppressed (``raise ... from None``)."""
    case, _, forward = avo
    predicted = _projection_case(case, np.full(N_ACTIVE, 0.3), PRESSURE=np.full(N_ACTIVE, 200.0))
    first, vintage = predicted.times()[0], predicted.times()[1]
    assert first.date is not None
    assert vintage.date is not None
    assert predicted.from_pack(first.date) is True
    assert predicted.from_pack(vintage.date) is False
    assert predicted.from_pack(dt.date(1999, 1, 1)) is None
    pressure = _refusal(lambda: SoftSandModel().elastic(_flow(pressure=[2e8])))
    modulus = PetroElasticError("saturated bulk modulus (MPa)", 0, -1.0, 1, "x")
    # Read the vintage last, refused at the pack's date (a baseline): every member's.
    predicted.state(first, ["PRESSURE"])
    predicted.state(vintage, ["PRESSURE"])
    assert forward._whose(_refused(pressure, first.date), predicted) == "shared"
    assert forward._whose(_refused(modulus, first.date), predicted) == "shared"
    # Read the pack's date last, refused at the vintage (a second survey, the first's
    # vintage cached): the surrogate's, or unclear.
    predicted.state(first, ["PRESSURE"])
    assert forward._whose(_refused(pressure, vintage.date), predicted) == "surrogate"
    assert forward._whose(_refused(modulus, vintage.date), predicted) == "unclear"
    porosity = _refusal(lambda: StandardModel().elastic(_flow(porosity=[-0.1])))
    own = MemberRefusal("member 4: the survey's own check")
    own.__cause__ = porosity
    assert forward._whose(own, predicted) == "member"
    hidden = SimulationError("a survey failed")
    hidden.__context__ = MemberRefusal("member 4: handled")
    hidden.__suppress_context__ = True
    assert forward._whose(hidden, predicted) == "unclear"


def test_a_mixed_refusal_at_the_packs_date_is_the_members_when_it_has_values_of_its_own(
    avo: tuple[Path, GeophysicsModel, PredictedGeophysics],
) -> None:
    """At a date the pack gives, a mixed refusal (an evanescent wave from the elastic
    moduli) involves the member's own petro-elastic parameters when it has them, so it is
    the member's, as a deck run of it would be (dropped); without them, every member's
    (one stop). A predicted quantity at that date stays every member's."""
    case, model, forward = avo
    predicted = _projection_case(case, np.full(N_ACTIVE, 0.3), PRESSURE=np.full(N_ACTIVE, 200.0))
    first = predicted.times()[0].date
    assert first is not None
    wave = _refused(EvanescentWaveError((0,), 40.0, "S", 1), first)
    assert forward._whose(wave, predicted) == "shared"
    own = PredictedGeophysics(
        dataclasses.replace(model, parameters=(PemParameter("patchiness", "patch"),)),
        forward.pack,
    )
    assert own._whose(wave, predicted) == "member"
    pressure = _refusal(lambda: SoftSandModel().elastic(_flow(pressure=[2e8])))
    assert own._whose(_refused(pressure, first), predicted) == "shared"
    from_state = PredictedGeophysics(model, forward.pack, {"PORO": "poro"})
    assert from_state._whose(wave, predicted) == "member"


def test_a_vintages_refusal_dated_again_at_its_baseline_is_not_the_packs(
    avo: tuple[Path, GeophysicsModel, PredictedGeophysics],
) -> None:
    """A refusal is the pack's only when every date named in its causes is: a predicted
    vintage's, raised again dated at the pack's baseline, stops the run, never dropping the
    member; so does a date the case has no state at."""
    case, model, forward = avo
    predicted = _projection_case(case, np.full(N_ACTIVE, 0.3), PRESSURE=np.full(N_ACTIVE, 200.0))
    first, vintage = (t.date for t in predicted.times()[:2])
    assert first is not None
    assert vintage is not None
    own = PredictedGeophysics(
        dataclasses.replace(model, parameters=(PemParameter("patchiness", "patch"),)),
        forward.pack,
    )
    wave = EvanescentWaveError((0,), 40.0, "S", 1)
    for outer, inner in ((first, vintage), (vintage, first), (first, dt.date(1999, 1, 1))):
        assert own._whose(_refused(_refused(wave, inner), outer), predicted) == "unclear"
    assert own._whose(_refused(_refused(wave, first), first), predicted) == "member"
    pressure = _refusal(lambda: SoftSandModel().elastic(_flow(pressure=[2e8])))
    # A predicted quantity: which date's value is refused cannot be told either.
    assert own._whose(_refused(_refused(pressure, vintage), first), predicted) == "unclear"
    assert own._whose(_refused(pressure, vintage), predicted) == "surrogate"


def test_an_oil_gas_pack_and_an_uncovered_overburden_are_refused_up_front(
    avo: tuple[Path, GeophysicsModel, PredictedGeophysics],
) -> None:
    """What the forward model would refuse at every member's forecast is refused before any:
    an oil-gas CO₂ pack whose oil may be brine, and a pack cell the overburden file has no
    pressure for (inactive in grid_file), the latter only when it is read."""
    _, model, forward = avo
    keys = _keys(model)
    pascal = np.full(forward.pack.n_cells, 4e7)
    covered = dataclasses.replace(model, overburden=CellPressure(pascal))
    PredictedGeophysics(covered, forward.pack).check_case(keys)
    pascal = pascal.copy()
    pascal[np.flatnonzero(forward.pack.active)[0]] = np.nan
    uncovered = PredictedGeophysics(
        dataclasses.replace(model, overburden=CellPressure(pascal)), forward.pack
    )
    with pytest.raises(ConfigError, match=r"reference pack: 1 active cell\(s\) are inactive"):
        uncovered.check_case(keys)
    uncovered.check_case([])
    pem = SimpleNamespace(gas="co2", requires_densities=False)
    unknown = dataclasses.replace(model, pem=cast(Any, pem), brine_as_oil=None)
    pack = dataclasses.replace(forward.pack, phases=("oil", "gas"))
    with pytest.raises(ConfigError, match="reference pack is an oil-gas run with a CO₂"):
        PredictedGeophysics(unknown, pack).check_case(keys)
    known = dataclasses.replace(unknown, brine_as_oil=True)
    PredictedGeophysics(known, pack).check_case(keys)


def test_static_arrays_are_read_in_upper_case(
    avo: tuple[Path, GeophysicsModel, PredictedGeophysics],
) -> None:
    """A survey's or a declaration's lower-case INIT name is the array's, as a restart's is
    (``static_names`` upper-cases what surveys declare)."""
    case, model, forward = avo
    view = CaseView(case, CaseState(EclipseFiles(case)), cast(Any, None), None)
    np.testing.assert_array_equal(view.static("poro"), view.static("PORO"))
    lower = PredictedGeophysics(model, forward.pack, {"poro": "phi"})
    assert lower.static_from_state == {"PORO": "phi"}
    assert lower._own("porosity")


def test_a_second_survey_refused_at_a_predicted_vintage_stops_though_the_pack_was_read_last(
    written: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two AVO data share the vintages and a baseline at the pack's date: the first reads
    each vintage, then the baseline (the pack's state, read last); the second's elastic
    properties at the vintage are cached, so its refusal there follows that read. The
    refusal names its date, so it is not taken for the pack's: the run stops (unclear),
    with or without the member's own parameters, never dropping the member."""
    grid, case = written
    avo = {"angles": [10, 12.5], "wavelet": {"frequency": 45.0, "length": 0.05},
           "overburden": {"vp": 2450.0, "vs": 849.0, "density": 2300.0},
           "times": {"start": 1.62, "end": 1.66, "step": 0.002},
           "four_d": "differences", "baseline": "2020-01-01"}  # fmt: skip
    section = GeophysicsSection.model_validate({
        "pem": {"name": "standard"},
        "overburden_pressure": {"gradient": 22600.0, "surface": 101325.0},
        "grid_file": grid,
        "data": [{"kind": "avo", "datatype": name, "vintages": ["2020-07-01"], "options": avo}
                 for name in ("avo", "avo_b")],
    })  # fmt: skip
    attribute = avo_attributes.create("rms")
    model = build_geophysics_model(section, StandardModel(), [Zoeppritz()] * 2, [attribute] * 2)
    second = model.surveys[1]
    compute = AVOSurvey.from_elastic

    def refusing(self: AVOSurvey, grid: Any, vp: Array, vs: Array, rho: Array) -> Array:  # noqa: ANN401
        if self is second:
            raise EvanescentWaveError((0,), 40.0, "S", 1)
        return compute(self, grid, vp, vs, rho)

    monkeypatch.setattr(AVOSurvey, "from_elastic", refusing)
    keys = _keys(model)
    for parameters in ((), (PemParameter("patchiness", "patch", value=0.5),)):
        forward = PredictedGeophysics(
            dataclasses.replace(model, parameters=parameters), _pack(case)
        )
        with pytest.raises(SurrogateFieldError, match="cannot be told whether"):
            _forecast(forward, case, keys)


def test_a_refusal_through_the_forecast_stops_or_drops_by_whose_it_is(
    avo: tuple[Path, GeophysicsModel, PredictedGeophysics], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Through PredictedGeophysics.forecast: a plain refusal is unclear and stops the run, a
    surrogate's stop wrapped by a survey stays that stop, a member's own refusal drops it,
    and the pack's porosity refused stops once (ConfigError); each stop says why and what
    can be done."""
    case, model, forward = avo
    keys = _keys(model)
    raised: list[BaseException] = []

    def failing(self: GeophysicsModel, reader: object, keys: Sequence[DataKey]) -> Array:
        raise raised[0]

    monkeypatch.setattr(GeophysicsModel, "forecast_reader", failing)
    raised[:] = [SimulationError("predicted member 0: SWAT read wrong")]
    with pytest.raises(SurrogateFieldError) as unclear:
        _forecast(forward, case, keys)
    text = str(unclear.value)
    assert "cannot be told whether the member's own inputs" in text
    assert "Why the run stops:" in text
    assert "What you can do:" in text
    stop = SurrogateFieldError("member 0: the surrogate's saturations", (0,))
    wrapped = SimulationError("a survey wrapped it")
    wrapped.__context__ = stop
    raised[:] = [wrapped]
    with pytest.raises(SurrogateFieldError) as found:
        _forecast(forward, case, keys)
    assert found.value is stop
    raised[:] = [MemberRefusal("member 0: its own input")]
    with pytest.raises(MemberRefusal, match=r"^member 0: its own input$"):
        _forecast(forward, case, keys)
    raised[:] = [_refused(_refusal(lambda: StandardModel().elastic(_flow(porosity=[-0.1]))))]
    with pytest.raises(ConfigError, match="what every member reads alike") as shared:
        _forecast(forward, case, keys)
    assert "Why the run stops:" in str(shared.value)


def test_out_of_range_pressures_pore_volumes_and_densities_stop_the_run(
    written: tuple[Path, Path],
) -> None:
    _, case = written
    swat = np.full(N_ACTIVE, 0.5)
    swat[0] = 0.0  # no water in cell 0
    for name in ("PRESSURE", "RPORV", "OIL_DEN"):
        values = np.full(N_ACTIVE, 100.0)
        values[2] = -1.0
        predicted = _projection_case(case, swat, **{name: values})
        with pytest.raises(SurrogateFieldError, match=rf"out of range \({name} -1\)"):
            predicted.state(predicted.times()[1], ["SWAT"])
    # A density of 0 where its phase is present is refused too.
    density = np.full(N_ACTIVE, 1000.0)
    density[3] = 0.0
    predicted = _projection_case(case, swat, WAT_DEN=density)
    with pytest.raises(SurrogateFieldError, match=r"out of range \(WAT_DEN 0\)"):
        predicted.state(predicted.times()[1], ["WAT_DEN"])
    # A density is read only where its phase is: no water, no check.
    density = np.full(N_ACTIVE, 1000.0)
    density[0] = -1.0
    predicted = _projection_case(case, swat, WAT_DEN=density)
    assert predicted.state(predicted.times()[1], ["WAT_DEN"])["WAT_DEN"][0] == -1.0
    # Oil, derived as 1 minus water, is absent where the water fills the cell.
    swat[0] = 1.0
    oil = np.full(N_ACTIVE, 800.0)
    oil[0] = -1.0
    predicted = _projection_case(case, swat, OIL_DEN=oil)
    assert predicted.state(predicted.times()[1], ["OIL_DEN"])["OIL_DEN"][0] == -1.0


def test_a_projection_beyond_the_slack_stops_the_run(written: tuple[Path, Path]) -> None:
    _, case = written
    swat = np.full(N_ACTIVE, 0.5)
    swat[1] = 1.05
    predicted = _projection_case(case, swat)
    with pytest.raises(SurrogateFieldError) as error:
        predicted.state(predicted.times()[1], ["SWAT"])
    assert error.value.members == (4,)
    message = str(error.value)
    assert message.startswith(
        "member 4 at 2020-07-01: the surrogate's predicted saturations are outside 0 to 1: "
        "worst SWAT = 1.05 in cell (2, 1, 1). 1 of 11 active cells are off by more than 0.03."
    )
    assert "clipping it would hide the error" in message
    assert 'outside = "simulator"' in message
    assert not isinstance(error.value, SimulationError)  # never a dropped member
    assert pickle.loads(pickle.dumps(error.value)).members == (4,)


@pytest.mark.parametrize(
    ("swat", "sgas", "soil", "cures"),
    [
        (1.05, None, None, True),
        (0.9, 0.3, None, False),  # each within 0 to 1, the oil 1 minus them: -0.2
        (0.5, 0.53, None, False),  # at the allowance, to round-off
        (1.2, 0.0, None, True),
        (1.2, 0.3, None, False),
        (-0.1, 0.3, None, True),
        (0.5, 0.1, 0.3, False),  # every phase predicted: too low a sum
        (1.05, 0.0, 0.0, True),
    ],
)
def test_the_limits_are_advised_only_where_they_cure(
    written: tuple[Path, Path], swat: float, sgas: float | None, soil: float | None, cures: bool
) -> None:
    _, case = written

    def said(setting: str | None) -> str:
        arrays: list[Array | None] = []
        for value, usual in ((swat, 0.5), (sgas, 0.2), (soil, 0.3)):
            array = np.full(N_ACTIVE, usual)
            array[1] = usual if value is None else value
            arrays.append(None if value is None else array)
        assert arrays[0] is not None
        predicted = _projection_case(case, arrays[0], arrays[1], arrays[2])
        predicted._limits_setting = setting
        names = [n for n, a in zip(("SWAT", "SGAS", "SOIL"), arrays, strict=True) if a is not None]
        with pytest.raises(SurrogateFieldError) as error:
            predicted.state(predicted.times()[1], names)
        return str(error.value)

    off, on = said("x = [0.0, 1.0]"), said("")
    assert ("set x = [0.0, 1.0] in" in off) is cures
    assert ("would not cure this stop" in off) is not cures
    assert ("on already and do not cure this stop" in on) is not cures
    assert ("on already, but were not applied" in on) is cures
    assert "limits of 0 to 1" not in said(None)


def test_a_porosity_beyond_the_models_range_is_the_members_failure_on_both_paths(
    tmp_path: Path, write_case: Callable[..., Path], written: tuple[Path, Path]
) -> None:
    grid, case = written
    model = _avo_model(_avo_section(grid))
    keys = _keys(model)
    porous = POROSITY.copy()
    porous[3] = 0.5  # standard's model holds below 0.443
    # The deck path is unchanged: the member fails, as before.
    deck = write_case(tmp_path / "p" / "C", SHAPE, _restarts(), actnum=ACTNUM, porosity=porous)
    with pytest.raises(SimulationError):
        model.forecast(deck, keys)
    forward = PredictedGeophysics(model, _pack(case, statics=["DEPTH"]), {"PORO": "poro"})
    # The porosity is the member's own (its state), not the surrogate's: as a deck run's.
    with pytest.raises(MemberRefusal, match="porosity") as error:
        _forecast(forward, case, keys, {"poro": porous})
    assert not isinstance(error.value, SurrogateFieldError)
    assert str(error.value).startswith("member 0: ")
    assert not str(error.value).startswith("member 0: member 0:")


def test_the_members_own_parameters_refused_drop_it_a_transient_error_is_retried(
    written: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Step 1's refusal of the member's petro-elastic parameters is a MemberRefusal (the
    member is dropped); a transient read error passes through unchanged (the executor
    retries it), never turned into a refusal."""
    grid, case = written
    model = _avo_model(_avo_section(grid))
    keys = _keys(model)
    forward = PredictedGeophysics(model, _pack(case, statics=["DEPTH", "PORO"]))

    def bad_state(self: GeophysicsModel, state: Mapping[str, Any]) -> GeophysicsModel:
        raise SimulationError("state variable 'k' has 2 values, not 1")

    monkeypatch.setattr(GeophysicsModel, "for_state", bad_state)
    with pytest.raises(MemberRefusal, match="member 0: state variable"):
        _forecast(forward, case, keys)
    monkeypatch.undo()

    def flaky(self: GeophysicsModel, reader: object, keys: Sequence[DataKey]) -> Array:
        raise TransientSimulationError("stale file handle")

    monkeypatch.setattr(GeophysicsModel, "forecast_reader", flaky)
    with pytest.raises(TransientSimulationError) as error:
        _forecast(forward, case, keys)
    assert not isinstance(error.value, MemberRefusal)


def test_a_refused_member_is_marked_by_its_type_by_the_executor() -> None:
    """``run_one`` marks a MemberRefusal on the failure; any other SimulationError, with the
    same message, is not (by type, not by message)."""

    class Refusing:
        def __init__(self, error: SimulationError) -> None:
            self.error = error

        def run(self, member: MemberInput, keys: Sequence[DataKey]) -> Array:
            raise self.error

    member = MemberInput(4, {})
    refused = run_one(Refusing(MemberRefusal("member 4: porosity")), member, [OWN])
    other = run_one(Refusing(SimulationError("member 4: porosity")), member, [OWN])
    assert isinstance(refused, MemberFailure)
    assert refused.member_refused
    assert isinstance(other, MemberFailure)
    assert not other.member_refused


def _refused(cause: Exception, date: dt.date | None = None) -> SimulationError:
    """A forward model's refusal on a case, as ``GeophysicsModel`` raises it (from its cause):
    dated, as the elastic properties' and AVO's are, when ``date`` is given."""
    error = SimulationError("refused") if date is None else DatedRefusal("refused", date)
    error.__cause__ = cause
    return error


def _pack_dates(*dates: dt.date) -> Callable[[dt.date], bool]:
    return lambda date: date in dates


def _refusal(compute: Callable[[], object]) -> Exception:
    """The kernel's own refusal of ``compute``."""
    with pytest.raises(GeophysicsModelError) as error:
        compute()
    return error.value


def _flow(**changes: Any) -> FlowState:  # noqa: ANN401
    base: dict[str, Any] = {
        "porosity": [0.25], "pressure": [2e7], "overburden_pressure": [4e7],
        "saturations": {"oil": [0.5], "water": [0.5]},
        "densities": {"oil": [800.0], "water": [1000.0], "gas": [200.0]},
    }  # fmt: skip
    return FlowState(**(base | changes))


def test_a_refusal_is_the_surrogates_only_when_it_is_of_what_the_surrogate_predicted(
    avo: tuple[Path, GeophysicsModel, PredictedGeophysics],
) -> None:
    _, _, forward = avo
    for quantity in ("pressure", "pressure (MPa)", "water saturation", "saturation sum",
                     "gas density", "gas pseudo-reduced pressure", "oil reference density",
                     "CO₂ density"):  # fmt: skip
        assert predicted_quantity(quantity, thermal=False) is True
    for quantity in ("porosity", "clay volume", "overburden pressure"):
        assert predicted_quantity(quantity, thermal=False) is False
    for quantity in ("temperature (°C)", "CO₂ temperature (°C)"):
        assert predicted_quantity(quantity, thermal=False) is False  # the deck's tables
        assert predicted_quantity(quantity, thermal=True) is True  # a predicted TEMP
    assert predicted_quantity("dry bulk modulus (MPa)", thermal=False) is None  # mixed
    # The gas modulus is a function of T and the predicted P: the surrogate's either way.
    for thermal in (False, True):
        assert predicted_quantity("gas bulk modulus (MPa)", thermal=thermal) is (
            True if thermal else None
        )

    start = dt.date(2020, 1, 1)
    clean = cast(PredictedCase, SimpleNamespace(suspect=False, from_pack=_pack_dates()))
    suspect = cast(PredictedCase, SimpleNamespace(suspect=True, from_pack=_pack_dates()))
    from_pack = cast(PredictedCase, SimpleNamespace(suspect=False, from_pack=_pack_dates(start)))
    # The kernels' own refusals, classified by the quantity they name.
    heavy_oil = _refusal(lambda: SoftSandModel().elastic(_flow(
        densities={"oil": [1100.0], "water": [1000.0], "gas": [200.0]})))  # fmt: skip
    assert getattr(heavy_oil, "quantity", None) == "oil reference density"
    assert forward._whose(_refused(heavy_oil), clean) == "surrogate"  # the predicted OIL_DEN
    porosity = _refusal(lambda: StandardModel().elastic(_flow(porosity=[-0.1])))
    assert getattr(porosity, "quantity", None) == "porosity"
    # The pack's porosity is every member's: refused once, never member by member.
    assert forward._whose(_refused(porosity), suspect) == "shared"
    own = PredictedGeophysics(forward.model, forward.pack, {"PORO": "poro"})
    assert own._whose(_refused(porosity), suspect) == "member"  # the member's own state
    pressure = _refusal(lambda: SoftSandModel().elastic(_flow(pressure=[2e8])))
    assert getattr(pressure, "quantity", None) == "pressure (MPa)"
    assert forward._whose(_refused(pressure), clean) == "surrogate"
    # A pressure the pack's initial restart gave is every member's, not the surrogate's.
    assert forward._whose(_refused(pressure, start), from_pack) == "shared"
    # Mixed causes: the surrogate's when its saturations are suspect, else unclear (whether a
    # value left the training range is not known here); both stop the run, never dropping
    # a member for what may be the surrogate's artefact.
    modulus = PetroElasticError("saturated bulk modulus (MPa)", 0, -1.0, 1, "refused")
    evanescent = EvanescentWaveError((0,), 40.0, "S", 1)
    for mixed in (modulus, evanescent):
        assert forward._whose(_refused(mixed), suspect) == "surrogate"
        assert forward._whose(_refused(mixed), clean) == "unclear"
    # Not a kernel's refusal: unclear by default (a survey plugin's plain SimulationError,
    # even about a saturation, even from a surrogate's stop it wraps), unless a check marks
    # it as the member's own.
    assert forward._whose(SimulationError("SWAT out of range"), clean) == "unclear"
    assert forward._whose(MemberRefusal("member 0: its own"), clean) == "member"
    wrapped = SimulationError("survey failed")
    wrapped.__context__ = MemberRefusal("member 0: its own")
    assert forward._whose(wrapped, clean) == "member"


def test_a_co2_temperature_refusal_is_the_surrogates_only_in_a_thermal_run() -> None:
    pytest.importorskip("CoolProp")
    from apex.algorithms.geophysics.co2 import SpanWagnerCO2Field

    co2 = SpanWagnerCO2Field((40.0, 40.0))
    hot = _refusal(lambda: co2.modulus(np.array([60.0]), np.array([300.0])))
    assert getattr(hot, "quantity", None) == "CO₂ temperature (°C)"
    clean = cast(PredictedCase, SimpleNamespace(suspect=True, from_pack=_pack_dates()))
    for thermal in (False, True):
        forward = SimpleNamespace(
            model=SimpleNamespace(temperature=SimpleNamespace(thermal=thermal), parameters=()),
            static_from_state={},
        )
        forward._own = partial(PredictedGeophysics._own, cast(Any, forward))
        found = PredictedGeophysics._whose(cast(Any, forward), _refused(hot), clean)
        # The deck's tables (with the pack's depths and regions) are every member's.
        assert found == ("surrogate" if thermal else "shared")
    dense = _refusal(lambda: co2.modulus(np.array([40.0]), np.array([5000.0])))
    assert getattr(dense, "quantity", None) == "CO₂ density"


# ------------------------------------------------------------------ the surrogate simulator

#: The model's own key (a scalar) and the field responses' map.
OWN = DataKey("2020-07-01", "FOPT", None)
MAP = [DataKey("2020-07-01", "water_sum", 0)]


class _Fields:
    """A field surrogate giving stored fields; its own keys are ``a`` times their position."""

    version = "1"

    def __init__(self, fields: Mapping[str, Array], times: Sequence[str]) -> None:
        self.fields = dict(fields)
        self.times = tuple(times)
        self.keys = (OWN,)
        self.calls: list[tuple[tuple[str, ...], tuple[str, ...]]] = []

    def coordinates(self, inputs: Mapping[str, Array]) -> tuple[Array, Array]:
        assert set(inputs) == {"a"}  # the guard never sees the forward model's variables
        return np.ascontiguousarray(inputs["a"]), np.zeros(inputs["a"].shape[1])

    def predict(self, inputs: Mapping[str, Array], keys: Sequence[DataKey]) -> Array:
        assert set(inputs) == {"a"}
        scale = 1.0 + np.arange(len(keys), dtype=np.float64)[:, None]
        return np.ascontiguousarray(scale * inputs["a"])

    def predict_fields(
        self, inputs: Mapping[str, Array], names: Sequence[str], times: Sequence[str]
    ) -> dict[str, Array]:
        assert set(inputs) == {"a"}  # the forward model's variables never reach the model
        self.calls.append((tuple(names), tuple(times)))
        at = [self.times.index(t) for t in times]
        n = inputs["a"].shape[1]
        return {m: np.repeat(self.fields[m][:, at, None], n, axis=2) for m in names}


class _Early(_Fields):
    early_until = "2020-03-01"

    def early_keys(self) -> tuple[DataKey, ...]:
        return ()

    def early_coordinates(self, early: Array) -> tuple[Array, Array]:
        return early, np.zeros(early.shape[1])

    def predict_from_early(
        self, inputs: Mapping[str, Array], early: Array, keys: Sequence[DataKey]
    ) -> Array:
        return np.zeros((len(keys), 1))


class _Coarse(_Fields):
    def coarse_coordinates(self, coarse: Array) -> tuple[Array, Array]:
        return coarse, np.zeros(coarse.shape[1])

    def predict_corrected(
        self, inputs: Mapping[str, Array], coarse: Array, keys: Sequence[DataKey]
    ) -> Array:
        return np.zeros((len(keys), 1))


TIMES = ("2020-01-01", "2020-07-01", "2020-10-01")


class _Sum:
    """A field response: the sum of a field over cells (one value)."""

    def __init__(self, field: str, cells: NDArray[np.int64]) -> None:
        self.fields = (field,)
        self.cells = cells
        self.size = 1

    def apply(self, fields: Mapping[str, Array]) -> Array:
        out: Array = fields[self.fields[0]][self.cells].sum(axis=0, keepdims=True)
        return out


def _domain(times: Sequence[str] = TIMES) -> TrainingDomain:
    return TrainingDomain(
        lower=np.array([0.0]), upper=np.array([1.0]), box_tolerance=0.0, residual_bound=0.0,
        residual_tolerance=0.0, keys=(OWN, *MAP), n_points=2, fields=FIELDS,
        field_times=tuple(times),
    )  # fmt: skip


def _unused_loader() -> tuple[Any, TrainingDomain]:
    raise AssertionError("the model is given")


def _surrogate(
    case: Path,
    geophysics: GeophysicalForwardModel | None,
    *,
    kind: type[_Fields] = _Fields,
    times: Sequence[str] = TIMES,
    responses: bool = False,
) -> tuple[SurrogateSimulator, _Fields]:
    model = kind(_fields(case, FIELDS, TIMES), TIMES)
    operators = (
        {"water_sum": _Sum("SWAT", np.flatnonzero(ACTIVE).astype(np.int64))} if responses else None
    )
    simulator = SurrogateSimulator(
        cast(SurrogateModel, model), _domain(times), identity="0" * 64, loader=_unused_loader,
        guard=refuse_outside, responses=operators, geophysics=geophysics,
    )  # fmt: skip
    return simulator, model


def _member(a: float = 0.5, **state: Any) -> MemberInput:  # noqa: ANN401
    return MemberInput(member_id=3, state={"a": np.array([a]), **state})


@pytest.fixture
def avo(written: tuple[Path, Path]) -> tuple[Path, GeophysicsModel, PredictedGeophysics]:
    grid, case = written
    model = _avo_model(_avo_section(grid))
    return case, model, PredictedGeophysics(model, _pack(case))


def test_geophysics_keys_alone_are_forecast_and_the_guard_still_runs(
    avo: tuple[Path, GeophysicsModel, PredictedGeophysics],
) -> None:
    case, model, forward = avo
    keys = _keys(model)
    simulator, fake = _surrogate(case, forward)
    got = simulator.run(_member(), keys)
    assert got.tobytes() == model.forecast_reader(EclipseFiles(case), keys).tobytes()
    assert fake.calls == [(("PRESSURE", "SWAT"), ("2020-07-01", "2020-10-01"))]
    assert simulator.own_keys([OWN, *keys]) == (OWN,)
    with pytest.raises(SurrogateDomainError):  # outside the box: no own key needed
        simulator.run(_member(a=2.0), keys)


def test_geophysics_mixed_with_own_keys_and_field_responses(
    avo: tuple[Path, GeophysicsModel, PredictedGeophysics],
) -> None:
    case, model, forward = avo
    geo = _keys(model)
    keys = [geo[0], OWN, *MAP, *geo[1:]]
    simulator, fake = _surrogate(case, forward, responses=True)
    got = simulator.run(_member(), keys)
    expected_geo = model.forecast_reader(EclipseFiles(case), geo)
    assert got[[0, *range(3, len(keys))]].tobytes() == expected_geo.tobytes()
    assert got[1] == 0.5  # the model's own
    water = EclipseFiles(case)
    july = next(t for t in water.times() if t.date == JUL)
    assert got[2] == pytest.approx(water.state(july, ["SWAT"])["SWAT"].sum())
    # One prediction of the member's fields serves both.
    assert fake.calls == [(("PRESSURE", "SWAT"), ("2020-07-01", "2020-10-01"))]
    # The guard sees the model's own keys only: a geophysics key weakens nothing.
    with pytest.raises(SurrogateDomainError):
        simulator.run(_member(a=-1.0), keys)


def test_the_forward_models_state_variables_never_reach_the_model(
    avo: tuple[Path, GeophysicsModel, PredictedGeophysics],
) -> None:
    case, model, _ = avo

    class Stateful(PredictedGeophysics):
        def state_variables(self) -> tuple[str, ...]:
            return ("pem_k",)

    simulator, _ = _surrogate(case, Stateful(model, _pack(case)))
    pem = np.array([3.0])
    # Own keys and geophysics keys (the fake's predict and predict_fields assert)...
    got = simulator.run(_member(pem_k=pem), [OWN, *_keys(model)])
    assert got[0] == 0.5
    # ...own keys alone, and the guard (coordinates asserts too).
    assert simulator.run(_member(pem_k=pem), [OWN])[0] == 0.5
    with pytest.raises(SurrogateDomainError):
        simulator.run(_member(a=2.0, pem_k=pem), [OWN])
    # The run's own domain check strips them the same way (one helper).
    assert set(simulator.model_inputs({"a": 1, "pem_k": 2})) == {"a"}
    plain, _ = _surrogate(case, None)
    assert set(plain.model_inputs({"a": 1, "pem_k": 2})) == {"a", "pem_k"}


def test_a_copy_and_a_pickle_keep_the_forward_model(
    avo: tuple[Path, GeophysicsModel, PredictedGeophysics],
) -> None:
    case, model, forward = avo
    keys = _keys(model)
    simulator, _ = _surrogate(case, forward)
    assert simulator.with_early({}).geophysics is forward
    assert simulator.with_coarse({}).geophysics is forward
    restored = pickle.loads(pickle.dumps(simulator))
    assert isinstance(restored.geophysics, PredictedGeophysics)
    assert restored.geophysics.owns(keys[0])
    restored._model, restored._domain = simulator.fitted()
    assert restored.run(_member(), keys).tobytes() == simulator.run(_member(), keys).tobytes()


def test_without_a_forward_model_nothing_changes(written: tuple[Path, Path]) -> None:
    """Pinned: results, own keys and the pickled state are as before the forward model."""
    _, case = written
    plain, fake = _surrogate(case, None, responses=True)
    keys = [OWN, *MAP]
    got = plain.run(_member(), keys)
    assert got[0] == 0.5
    assert fake.calls == [(("SWAT",), ("2020-07-01",))]
    assert plain.own_keys(keys) == (OWN,)
    assert set(plain.__getstate__()) == {
        "identity", "loader", "guard", "threads", "coarse", "early", "responses",
    }  # fmt: skip
    old = plain.__getstate__()  # an old pickle: no forward model
    restored = SurrogateSimulator.__new__(SurrogateSimulator)
    restored.__setstate__(old)
    assert restored.geophysics is None
    bare, _ = _surrogate(case, None)
    assert bare.run(_member(), [OWN]).tolist() == [0.5]


def test_a_missing_field_time_is_refused_naming_it(
    avo: tuple[Path, GeophysicsModel, PredictedGeophysics],
) -> None:
    case, model, forward = avo
    simulator, fake = _surrogate(case, forward, times=("2020-01-01", "2020-07-01"))
    with pytest.raises(ConfigError, match="2020-10-01, which are not field times"):
        simulator.run(_member(), _keys(model))
    assert fake.calls == []  # refused before anything is predicted


def test_a_key_owned_twice_is_refused(
    avo: tuple[Path, GeophysicsModel, PredictedGeophysics],
) -> None:
    case, model, forward = avo
    simulator, _ = _surrogate(case, forward)
    key = _keys(model)[0]
    simulator.responses = {key.datatype: _Sum("SWAT", np.array([0]))}
    with pytest.raises(ConfigError, match=r"\[\[field_responses\]\] and by \[geophysics\]"):
        simulator.run(_member(), [key])


@pytest.mark.parametrize("kind", [_Early, _Coarse])
def test_models_predicting_from_companion_runs_are_refused_with_geophysics(
    avo: tuple[Path, GeophysicsModel, PredictedGeophysics], kind: type[_Fields]
) -> None:
    case, model, forward = avo
    simulator, _ = _surrogate(case, forward, kind=kind)
    simulator.early = {3: np.zeros(0)}
    simulator.coarse = {3: np.zeros(1)}
    with pytest.raises(ConfigError, match="predicts from runs of each member"):
        simulator.run(_member(), _keys(model))


def test_a_surrogate_artefact_stops_the_run_through_an_executor(
    avo: tuple[Path, GeophysicsModel, PredictedGeophysics],
) -> None:
    case, model, forward = avo
    simulator, fake = _surrogate(case, forward)
    fake.fields["SWAT"] = fake.fields["SWAT"].copy()
    fake.fields["SWAT"][0, 1] = 1.2
    with pytest.raises(SurrogateFieldError):
        SerialExecutor().run_all(simulator, [_member()], _keys(model))


def test_each_members_projection_is_an_event_of_the_run(
    avo: tuple[Path, GeophysicsModel, PredictedGeophysics], caplog: pytest.LogCaptureFixture
) -> None:
    case, model, forward = avo
    simulator, fake = _surrogate(case, forward)
    fake.fields["SWAT"] = fake.fields["SWAT"].copy()
    fake.fields["SWAT"][0, 1] = 1.01  # within the slack: projected, counted, forecast
    with caplog.at_level("INFO", logger="apex.workflows.predicted_geophysics"):
        (out,) = SerialExecutor().run_all(simulator, [_member()], _keys(model))
    assert isinstance(out, np.ndarray)
    (record,) = [r for r in caplog.records
                 if getattr(r, "event", None) == "surrogate_saturations_projected"]  # fmt: skip
    assert record.levelname == "WARNING"  # suspect: a bias to be seen
    assert vars(record)["member_id"] == 3
    assert vars(record)["cells"] == 1
    assert vars(record)["largest_change"] == pytest.approx(0.01)
    assert vars(record)["dates"] == {"2020-07-01": [1, pytest.approx(0.01)]}


# ------------------------------------------------------------------------- the composition


def _active(
    simulator: SurrogateSimulator, inputs: Sequence[str] | None = ("a",),
    snapshots: str | None = None, path: Path = Path("m.json"),
) -> ActiveModel:  # fmt: skip
    manifest = SimpleNamespace(
        input_sizes=None if inputs is None else dict.fromkeys(inputs, 1),
        records_constants=lambda: False,
        coarse=None,
        snapshots=None if snapshots is None else SimpleNamespace(path=snapshots, digest="d"),
    )
    return ActiveModel(path, "0" * 64, cast(Any, manifest), simulator)


def _trained_on(simulator: SurrogateSimulator, keys: Sequence[DataKey]) -> SurrogateSimulator:
    return SurrogateSimulator(
        simulator._model, dataclasses.replace(_domain(), keys=(OWN, *keys)),
        identity="0" * 64, loader=_unused_loader, guard=refuse_outside,
    )  # fmt: skip


def test_the_composition_decides_when_the_data_come_from_the_fields(
    avo: tuple[Path, GeophysicsModel, PredictedGeophysics], monkeypatch: pytest.MonkeyPatch
) -> None:
    case, model, _ = avo
    keys = _keys(model)
    monkeypatch.setattr(composition, "build_geophysics", lambda config: model)
    config = cast(HistoryMatchConfig, SimpleNamespace(geophysics=object()))
    observations = cast(ObservationSet, SimpleNamespace(keys=[OWN, *keys]))
    simulator, _ = _surrogate(case, None)
    plain = cast(HistoryMatchConfig, SimpleNamespace(geophysics=None))
    none = surrogates.GeophysicsDecision()
    assert surrogates.fields_geophysics(plain, _active(simulator), observations) == none
    # A model trained on the data themselves answers them, as before.
    trained = _active(_trained_on(simulator, keys))
    assert surrogates.fields_geophysics(config, trained, observations) == none
    decided = surrogates.fields_geophysics(config, _active(simulator), observations)
    assert decided == surrogates.GeophysicsDecision(model)
    # Refusals are returned (raised after the model's own), not raised here.
    early, _ = _surrogate(case, None, kind=_Early)
    refusal = surrogates.fields_geophysics(config, _active(early), observations).refusal
    assert refusal is not None
    assert "predicts from runs of each member" in refusal
    scalars = SurrogateSimulator(
        object(), _domain(), identity="0" * 64, loader=_unused_loader,  # type: ignore[arg-type]
        guard=refuse_outside,
    )  # fmt: skip
    refusal = surrogates.fields_geophysics(config, _active(scalars), observations).refusal
    assert refusal is not None
    assert "predicts neither the" in refusal
    some = _active(_trained_on(simulator, keys[:2]))
    refusal = surrogates.fields_geophysics(config, some, observations).refusal
    assert refusal is not None
    assert "trained on 2 of the [geophysics] data" in refusal
    assert f"not on {len(keys) - 2}" in refusal
    # A deck stack's model already built is not built again.
    monkeypatch.setattr(composition, "build_geophysics", _unused_loader)
    found = surrogates.fields_geophysics(config, _active(simulator), observations, model)
    assert found.model is model


def test_a_model_whose_options_leave_the_fields_out_predicts_none(
    avo: tuple[Path, GeophysicsModel, PredictedGeophysics], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Core's ``predicts_fields`` asks the instance, not its class: a model whose own
    capabilities leave the fields out (a model whose options ask for responses only)
    has ``predict_fields`` but predicts none, and is refused at composition and at a run."""
    case, model, forward = avo
    keys = _keys(model)
    monkeypatch.setattr(composition, "build_geophysics", lambda config: model)
    config = cast(HistoryMatchConfig, SimpleNamespace(geophysics=object()))
    observations = cast(ObservationSet, SimpleNamespace(keys=[OWN, *keys]))
    simulator, fake = _surrogate(case, forward)
    fake.capabilities = SurrogateCapabilities(  # type: ignore[attr-defined]
        inputs=frozenset({"state"}), outputs=frozenset({"responses"}), uncertainty=False
    )
    refusal = surrogates.fields_geophysics(config, _active(simulator), observations).refusal
    assert refusal is not None
    assert "predicts neither the" in refusal
    with pytest.raises(ConfigError, match="predicts no state fields"):
        simulator.run(_member(), [OWN, *keys])
    assert fake.calls == []


def test_the_forward_model_refuses_what_every_member_would_lack_up_front(
    avo: tuple[Path, GeophysicsModel, PredictedGeophysics], monkeypatch: pytest.MonkeyPatch
) -> None:
    case, model, _ = avo
    observations = cast(ObservationSet, SimpleNamespace(keys=[OWN, *_keys(model)]))
    simulator, _ = _surrogate(case, None)
    # A field model built without a reference pack.
    monkeypatch.setattr(surrogates, "reference_pack", lambda path: None)
    with pytest.raises(ConfigError, match="need its reference pack"):
        surrogates.predicted_geophysics(_active(simulator), model, observations)
    monkeypatch.setattr(surrogates, "reference_pack", lambda path: _pack(case))
    found = surrogates.predicted_geophysics(_active(simulator), model, observations)
    assert isinstance(found, PredictedGeophysics)
    assert found.model is model
    # A field the data read, or a vintage, the model does not predict.
    simulator._domain = dataclasses.replace(_domain(), fields=("PRESSURE", "RPORV"))
    with pytest.raises(ConfigError, match="predicts no SOIL, SWAT"):
        surrogates.predicted_geophysics(_active(simulator), model, observations)
    simulator._domain = _domain(TIMES[:2])
    with pytest.raises(ConfigError, match="reads the states at 2020-10-01, which are not"):
        surrogates.predicted_geophysics(_active(simulator), model, observations)


def test_a_model_trained_on_the_forward_models_variables_is_refused(
    avo: tuple[Path, GeophysicsModel, PredictedGeophysics],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    case, model, _ = avo
    observations = cast(ObservationSet, SimpleNamespace(keys=_keys(model)))
    monkeypatch.setattr(surrogates, "reference_pack", lambda path: _pack(case))
    monkeypatch.setattr(GeophysicsModel, "state_variables", property(lambda self: ("pem_k",)))
    simulator, _ = _surrogate(case, None)
    with pytest.raises(ConfigError, match="takes pem_k as inputs"):
        surrogates.predicted_geophysics(_active(simulator, ("a", "pem_k")), model, observations)
    assert isinstance(
        surrogates.predicted_geophysics(_active(simulator, ("a",)), model, observations),
        PredictedGeophysics,
    )
    # Without input sizes, the snapshots' layout tells.
    layout = [{"name": n, "size": 1, "lower": 0.0, "upper": 1.0, "grid": None}
              for n in ("a", "pem_k")]  # fmt: skip
    np.savez(tmp_path / "snap.npz", layout=np.array(json.dumps(layout)), digest=np.array("d"))
    from_layout = _active(simulator, None, "snap.npz", tmp_path / "m.json")
    with pytest.raises(ConfigError, match="takes pem_k as inputs"):
        surrogates.predicted_geophysics(from_layout, model, observations)
    # Neither recorded: refused, as whether it was trained on them cannot be told.
    with pytest.raises(ConfigError, match="cannot be told"):
        surrogates.predicted_geophysics(_active(simulator, None), model, observations)
    unreadable = _active(simulator, None, "missing.npz", tmp_path / "m.json")
    with pytest.raises(ConfigError, match="cannot be told"):
        surrogates.predicted_geophysics(unreadable, model, observations)


def test_the_model_checks_only_its_own_keys_against_its_domain(
    avo: tuple[Path, GeophysicsModel, PredictedGeophysics], monkeypatch: pytest.MonkeyPatch
) -> None:
    _, model, _ = avo
    geo = _keys(model)
    asked: list[list[DataKey]] = []

    def check(domain: object, keys: Sequence[DataKey]) -> object:
        asked.append(list(keys))
        return SimpleNamespace(inside=True)

    monkeypatch.setattr(surrogates, "workflow_refusal", lambda *args: None)
    monkeypatch.setattr(surrogates, "_standing_check", lambda *args: None)
    monkeypatch.setattr(
        surrogates, "derived_data", lambda *args: SimpleNamespace(derived=None, keys=[OWN, *geo])
    )
    monkeypatch.setattr(surrogates, "check_request", check)
    provenance = SimpleNamespace(stack_mismatches=lambda stack: [])
    manifest = SimpleNamespace(
        plugin="fields", gate=SimpleNamespace(passed=True), provenance=provenance
    )
    active = SimpleNamespace(model=object(), manifest=manifest, path=Path("m.json"),
                             identity="0" * 64, domain=None)  # fmt: skip
    config = SimpleNamespace(surrogate=SimpleNamespace(on_check_failure="stop",
                                                       variance_in_errors=False))  # fmt: skip
    observations = SimpleNamespace(keys=[OWN, *geo], variances=np.ones(1 + len(geo)))
    args = (cast(Any, config), cast(Any, active), cast(Any, observations), cast(Any, None))
    surrogates.refuse_model(*args, geophysics=model)
    surrogates.refuse_model(*args)
    assert asked == [[OWN], [OWN, *geo]]


class _Stop(Exception):
    """Ends ``surrogate_forecasting`` once the forward model is composed."""


def test_the_forecasting_refuses_in_order_and_reuses_the_stacks_model(
    avo: tuple[Path, GeophysicsModel, PredictedGeophysics], monkeypatch: pytest.MonkeyPatch
) -> None:
    case, model, _ = avo
    keys = _keys(model)
    simulator, _ = _surrogate(case, None)
    loaded: list[ActiveModel] = []
    calls: list[tuple[str, object]] = []
    monkeypatch.setattr(surrogates, "refusals", lambda config: [])
    monkeypatch.setattr(composition, "build_field_responses", lambda config: None)
    monkeypatch.setattr(surrogates, "_input_sizes", lambda config, layout: {"a": 1})
    monkeypatch.setattr(composition, "build_geophysics", _unused_loader)  # reused, not built
    monkeypatch.setattr(surrogates, "active_model", lambda *args, **kwargs: loaded[-1])
    monkeypatch.setattr(surrogates, "reference_pack", lambda path: _pack(case))
    stack_error: list[str] = []

    def refuse(*args: object, geophysics: object = None, may_refit: bool = True) -> None:
        calls.append(("refuse_model", geophysics))
        if stack_error:
            raise ConfigError(stack_error[0])

    def coarse(config: object, original: ActiveModel, *args: object) -> None:
        calls.append(("composed", original))
        raise _Stop

    monkeypatch.setattr(surrogates, "refuse_model", refuse)
    monkeypatch.setattr(surrogates, "run_coarse_stack", coarse)
    section = SimpleNamespace(
        outside="stop", model_file="m.json", on_check_failure="stop", variance_in_errors=False
    )
    config = cast(
        Any, SimpleNamespace(surrogate=section, geophysics=SimpleNamespace(static_from_state={}))
    )
    observations = cast(ObservationSet, SimpleNamespace(keys=[OWN, *keys]))

    def forecast() -> None:
        surrogates.surrogate_forecasting(
            config, observations, SnapshotProvenance(simulator="flow"), geophysics_model=model
        )

    # A model refused for its stack is refused for that, though it also answers some of
    # the [geophysics] data and not others.
    loaded.append(_active(_trained_on(simulator, keys[:2])))
    stack_error.append("the surrogate m.json was built for another simulator stack")
    with pytest.raises(ConfigError, match="another simulator stack"):
        forecast()
    stack_error.clear()
    with pytest.raises(ConfigError, match="trained on 2 of the"):
        forecast()
    # A field model: the stack's [geophysics] model joins the loaded one.
    calls.clear()
    loaded.append(_active(simulator))
    with pytest.raises(_Stop):
        forecast()
    assert [c[0] for c in calls] == ["refuse_model", "composed"]
    assert calls[0][1] is model
    composed = cast(ActiveModel, calls[1][1])
    forward = composed.simulator.geophysics
    assert isinstance(forward, PredictedGeophysics)
    assert forward.model is model
    assert cast(object, composed.simulator.fitted()[0]) is simulator._model
    # As with [[field_responses]]: a refit (the checks save no state fields) and the
    # model's variance (of its own outputs) are refused once the data come from the fields,
    # after the model's own refusals and the decision's, before the pack's.
    for change, message in (
        ({"on_check_failure": "refit"}, r'"refit" with \[geophysics\] data computed'),
        ({"variance_in_errors": True}, r"variance_in_errors with \[geophysics\] data computed"),
    ):
        refused = SimpleNamespace(**{**vars(section), **change})
        config.surrogate = refused
        calls.clear()
        with pytest.raises(ConfigError, match=message):
            forecast()
        assert [c[0] for c in calls] == ["refuse_model"]
        # A model answering the data itself is used as before: neither is refused for them.
        loaded.append(_active(_trained_on(simulator, keys)))
        with pytest.raises(_Stop):
            forecast()
        loaded.append(_active(simulator))
    config.surrogate = section
    # A model refused for its stack and lacking a pack is refused for its stack; lacking
    # only the pack, for the pack.
    monkeypatch.setattr(surrogates, "reference_pack", lambda path: None)
    stack_error.append("the surrogate m.json was built for another simulator stack")
    with pytest.raises(ConfigError, match="another simulator stack"):
        forecast()
    stack_error.clear()
    with pytest.raises(ConfigError, match="need its reference pack"):
        forecast()


def test_what_a_wrapper_reads_is_not_held_to_the_surrogates_inputs(
    avo: tuple[Path, GeophysicsModel, PredictedGeophysics], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The model error's parameters (its network reads them, the deck and the surrogate do
    not) are no reason to refuse; the same variable without a model error is."""
    case, model, _ = avo
    simulator, _ = _surrogate(case, None)
    monkeypatch.setattr(surrogates, "refusals", lambda config: [])
    monkeypatch.setattr(composition, "build_field_responses", lambda config: None)
    monkeypatch.setattr(surrogates, "_input_sizes", lambda config, layout: {"a": 1, "nn_params": 5})
    monkeypatch.setattr(surrogates, "active_model", lambda *args, **kwargs: _active(simulator))
    monkeypatch.setattr(surrogates, "reference_pack", lambda path: _pack(case))
    monkeypatch.setattr(surrogates, "refuse_model", lambda *args, **kwargs: None)
    monkeypatch.setattr(composition, "model_error_step_dates", lambda config: None)
    monkeypatch.setattr(surrogates, "ModelErrorSimulator", lambda *args, **kwargs: None)
    monkeypatch.setattr(surrogates, "run_coarse_stack", lambda *args: (_ for _ in ()).throw(_Stop))
    config = cast(Any, SimpleNamespace(
        surrogate=SimpleNamespace(outside="stop", model_file="m.json", on_check_failure="stop",
                                  variance_in_errors=False),
        geophysics=SimpleNamespace(static_from_state={}),
    ))  # fmt: skip
    observations = cast(ObservationSet, SimpleNamespace(keys=[OWN, *_keys(model)]))
    stack = SnapshotProvenance(simulator="flow")
    network = cast(Any, SimpleNamespace(state_variable="nn_params"))
    with pytest.raises(_Stop):  # past every refusal
        surrogates.surrogate_forecasting(
            config, observations, stack, geophysics_model=model, model_error=network
        )
    with pytest.raises(ConfigError, match="was not trained on nn_params"):
        surrogates.surrogate_forecasting(config, observations, stack, geophysics_model=model)
    # Trained on them, though [model_error] sets them: not told to add them to the state.
    both = _active(simulator, ("a", "nn_params"))
    monkeypatch.setattr(surrogates, "active_model", lambda *args, **kwargs: both)
    with pytest.raises(
        ConfigError, match=r"takes nn_params as an input, which \[model_error\] sets"
    ):
        surrogates.surrogate_forecasting(
            config, observations, stack, geophysics_model=model, model_error=network
        )


def test_a_constant_that_differs_between_cells_says_where_to_read_it() -> None:
    said = surrogates._brief(np.array([0.1, 0.25]), surrogates._in_pack(Path("m.json"), "poro"))
    assert said.startswith("0.1 to 0.25 over its 2 values")
    assert "apex.services.surrogates.reference_pack('m.json').constant_inputs['poro']" in said
    assert surrogates._brief(np.array([0.25, 0.25]), "") == "0.25"


def test_a_field_model_of_the_flow_stack_is_compared_without_geophysics(
    avo: tuple[Path, GeophysicsModel, PredictedGeophysics], monkeypatch: pytest.MonkeyPatch,
    written: tuple[Path, Path],
) -> None:  # fmt: skip
    """Real provenance: a field model built on the flow stack (no [geophysics], as every
    field surrogate is) serves a run with [geophysics], which reaches the pack's refusal;
    a model trained on the geophysics stack's data keeps the whole digest."""
    grid, case = written
    _, model, _ = avo
    keys = _keys(model)
    section = _avo_section(grid)
    run = HistoryMatchConfig.model_construct(
        case=None, geophysics=section, model_error=None,
        surrogate=SimpleNamespace(outside="stop", model_file="m.json",
                                  on_check_failure="stop", variance_in_errors=False),
    )  # fmt: skip
    flow = HistoryMatchConfig.model_construct(case=None, geophysics=None, model_error=None)
    assert surrogates.case_digest(run) != surrogates.case_digest(flow)
    assert surrogates.case_digest(run, geophysics=False) == surrogates.case_digest(flow)
    stack = SnapshotProvenance(simulator="flow", case_digest=surrogates.case_digest(run))
    monkeypatch.setattr(surrogates, "refusals", lambda config: [])
    monkeypatch.setattr(composition, "build_field_responses", lambda config: None)
    monkeypatch.setattr(surrogates, "_input_sizes", lambda config, layout: {"a": 1})
    monkeypatch.setattr(surrogates, "reference_pack", lambda path: None)
    monkeypatch.setattr(surrogates, "workflow_refusal", lambda *args: None)
    monkeypatch.setattr(surrogates, "_standing_check", lambda *args: None)
    monkeypatch.setattr(
        surrogates, "derived_data", lambda *args: SimpleNamespace(derived=None, keys=[OWN, *keys])
    )
    observations = cast(ObservationSet, SimpleNamespace(keys=[OWN, *keys], variances=[1.0]))

    def built_on(config: HistoryMatchConfig, simulator: SurrogateSimulator) -> ActiveModel:
        provenance = SnapshotProvenance(
            simulator="flow", case_digest=surrogates.case_digest(config)
        )
        gate = SimpleNamespace(passed=True)
        manifest = SimpleNamespace(
            plugin="fields",
            gate=gate,
            provenance=provenance,
            input_sizes={"a": 1},
            snapshots=None,
            records_constants=lambda: False,
            coarse=None,
        )
        return ActiveModel(Path("m.json"), "0" * 64, cast(Any, manifest), simulator)

    simulator, _ = _surrogate(case, None)
    field_model = built_on(flow, simulator)
    monkeypatch.setattr(surrogates, "active_model", lambda *args, **kwargs: field_model)
    with pytest.raises(ConfigError, match="need its reference pack"):
        surrogates.surrogate_forecasting(run, observations, stack, geophysics_model=model)
    # Trained on the data themselves: compared with the whole digest, as before.
    trained = built_on(run, _trained_on(simulator, keys))
    monkeypatch.setattr(surrogates, "active_model", lambda *args, **kwargs: trained)
    monkeypatch.setattr(surrogates, "run_coarse_stack", lambda *args: (_ for _ in ()).throw(_Stop))
    with pytest.raises(_Stop):
        surrogates.surrogate_forecasting(run, observations, stack, geophysics_model=model)
    stale = built_on(flow, _trained_on(simulator, keys))
    monkeypatch.setattr(surrogates, "active_model", lambda *args, **kwargs: stale)
    with pytest.raises(ConfigError, match="another simulator stack or case"):
        surrogates.surrogate_forecasting(run, observations, stack, geophysics_model=model)


def test_corrupt_snapshots_leave_the_inputs_unknown(tmp_path: Path) -> None:
    model = tmp_path / "m.json"
    manifest = cast(Any, SimpleNamespace(
        input_sizes=None, reference_pack=None,
        snapshots=SimpleNamespace(path="snap.npz", digest="d"),
    ))  # fmt: skip
    model.write_text("{}")

    def names() -> frozenset[str] | None:
        return surrogates._trained_inputs(model, manifest)

    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(surrogates, "reference_pack", lambda path: None)
        (tmp_path / "snap.npz").write_bytes(b"PK\x03\x04 not a zip")
        assert names() is None
        (tmp_path / "snap.npz").write_bytes(b"")  # an interrupted write: np.load raises EOFError
        assert names() is None
        kept: dict[str, Any] = {"digest": np.array("d"), "input_0": np.ones((1, 2))}
        np.savez(tmp_path / "snap.npz", layout=np.array(json.dumps([3, 4])), **kept)  # malformed
        assert names() is None
        layout = np.array(json.dumps([{"name": "a", "size": 1}]))
        np.savez(tmp_path / "snap.npz", layout=layout, **kept)
        assert names() == frozenset({"a"})
        # Another build's snapshots beside a copied model say nothing of it.
        np.savez(tmp_path / "snap.npz", layout=layout, **{**kept, "digest": np.array("e")})
        assert names() is None


def test_the_forward_model_joins_the_loaded_model_without_a_second_load(
    avo: tuple[Path, GeophysicsModel, PredictedGeophysics],
) -> None:
    case, _, forward = avo
    simulator, fake = _surrogate(case, None)
    original = ActiveModel(Path("m.json"), "1" * 64, cast(Any, None), simulator)
    joined = surrogates.with_geophysics(original, forward)
    assert joined.identity == original.identity
    assert joined.simulator.identity == simulator.identity
    assert joined.simulator.geophysics is forward
    assert cast(object, joined.simulator.fitted()[0]) is fake  # the same model, not loaded again
    assert joined.simulator.guard is simulator.guard
    # A refit is loaded as the original: with the same forward model.
    loader = surrogates.refit_loader(False, None, forward)
    assert loader.keywords["geophysics"] is forward


# ------------------------------------------------- what every predicted case would lack


def _with_tables(model: GeophysicsModel, n: int) -> GeophysicsModel:
    """``model`` with ``n`` temperature tables (the deck's RTEMPVD by EQLNUM)."""
    tables = tuple(((0.0, 30.0 + 10 * r), (3000.0, 90.0 + 10 * r)) for r in range(n))
    return dataclasses.replace(model, temperature=CellTemperature(tables=tables))


def test_temperature_tables_by_region_need_the_regions(written: tuple[Path, Path]) -> None:
    """A deck run's INIT always has EQLNUM (1 where defaulted); a pack may lack it (it
    differed between the runs, or was not stored): with several tables region 1 would be a
    guess, so the predicted path refuses, up front and at each run's field names. One
    table, or EQLNUM from the pack or the member's state, is read as before; the deck path
    is unchanged (region 1 without EQLNUM)."""
    grid, case = written
    model = _avo_model(_avo_section(grid))
    keys = _keys(model)
    two = _with_tables(model, 2)
    pack = _pack(case)
    assert "EQLNUM" not in pack.statics  # the written INIT has none
    forward = PredictedGeophysics(two, pack)
    assert forward.static_names(keys) == ("DEPTH", "EQLNUM", "PORO")
    with pytest.raises(ConfigError, match=r"2 temperature tables .* no EQLNUM"):
        forward.check_case(keys)
    with pytest.raises(ConfigError, match=r"2 temperature tables .* no EQLNUM"):
        forward.field_names(keys, FIELDS)
    # Given by the member's state, or one table: no region to tell.
    PredictedGeophysics(two, pack, {"EQLNUM": "regions"}).check_case(keys)
    one = PredictedGeophysics(_with_tables(model, 1), pack)
    assert one.static_names(keys) == ("DEPTH", "PORO")
    one.check_case(keys)
    assert one.field_names(keys, FIELDS) == ("PRESSURE", "SWAT")
    # In the pack: the same values a deck run's INIT would give.
    regions = dict(pack.statics) | {"EQLNUM": np.ones(N_ACTIVE)}
    with_regions = dataclasses.replace(pack, statics=regions)
    PredictedGeophysics(two, with_regions).check_case(keys)
    # The deck path reads such a case as region 1, as before.
    state = CaseState(EclipseFiles(case))
    assert "EQLNUM" not in state.init
    cells = two.temperature.cells(state, JUL) if two.temperature else None
    assert cells is not None
    expected = _with_tables(model, 1).temperature
    assert expected is not None
    assert cells.tobytes() == expected.cells(state, JUL).tobytes()


def test_static_arrays_a_folder_or_another_grid_are_refused_up_front(
    tmp_path: Path, written: tuple[Path, Path], write_case: Callable[..., Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:  # fmt: skip
    grid, case = written
    model = _avo_model(_avo_section(grid))
    keys = _keys(model)
    # Neither the pack's nor the member's: refused before any member, naming it.
    forward = PredictedGeophysics(model, _pack(case, statics=["DEPTH"]))
    with pytest.raises(
        ConfigError, match=r"static array\(s\) PORO, which the reference pack does not hold"
    ):
        forward.check_case(keys)
    PredictedGeophysics(model, _pack(case, statics=["DEPTH"]), {"PORO": "poro"}).check_case(keys)
    PredictedGeophysics(model, _pack(case)).check_case(keys)
    # Displacement from RPORV reads no static array.
    displacement = _displacement_model(grid, tmp_path, volume_change="pore_volume")
    bare = PredictedGeophysics(displacement, _pack(case, statics=[]))
    assert bare.static_names(_keys(displacement)) == ()
    bare.check_case(_keys(displacement))
    # A pack grid other than grid_file's: every member's, so a configuration error.
    other = write_case(tmp_path / "o" / "C", (3, 2, 3), {JAN: {"PRESSURE": 200.0}}, porosity=0.25)
    reader = EclipseFiles(other)
    pack = ReferencePack(
        reader.corner_geometry(), reader.unit_system, reader.phases, {}, "2020-01-01", {},
        False, TIMES,
    )  # fmt: skip
    with pytest.raises(ConfigError, match=r"the reference pack's grid is \(3, 2, 3\)"):
        PredictedGeophysics(model, pack).check_case(keys)
    # A survey running a program in the member's folder: a predicted case has none.
    monkeypatch.setattr(AVOSurvey, "needs_work_dir", property(lambda self: True))
    with pytest.raises(ConfigError, match="runs a program in the member's folder"):
        PredictedGeophysics(model, _pack(case)).check_case(keys)


def test_the_composition_refuses_what_every_member_would_lack(
    avo: tuple[Path, GeophysicsModel, PredictedGeophysics], monkeypatch: pytest.MonkeyPatch
) -> None:
    """``predicted_geophysics`` (apex validate) checks the case up front."""
    case, model, _ = avo
    observations = cast(ObservationSet, SimpleNamespace(keys=[OWN, *_keys(model)]))
    simulator, _ = _surrogate(case, None)
    monkeypatch.setattr(surrogates, "reference_pack", lambda path: _pack(case, statics=["DEPTH"]))
    with pytest.raises(ConfigError, match=r"static array\(s\) PORO"):
        surrogates.predicted_geophysics(_active(simulator), model, observations)
    two = _with_tables(model, 2)
    monkeypatch.setattr(surrogates, "reference_pack", lambda path: _pack(case))
    with pytest.raises(ConfigError, match="no EQLNUM"):
        surrogates.predicted_geophysics(_active(simulator), two, observations)


def test_a_stopped_runs_advice_leaves_out_a_refit_of_derived_data(
    avo: tuple[Path, GeophysicsModel, PredictedGeophysics], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The check failure's message names only what the composition accepts."""
    case, _, _ = avo
    simulator, _ = _surrogate(case, None)
    observations = cast(ObservationSet, SimpleNamespace(keys=[OWN]))
    gate = SimpleNamespace(datatypes=[])
    manifest = SimpleNamespace(validation=None, gate=gate, snapshots=SimpleNamespace(path="s"))
    active = dataclasses.replace(_active(simulator), manifest=cast(Any, manifest))
    section = SimpleNamespace(on_check_failure="stop", check_members=10)
    plain: dict[str, object] = {"surrogate": section, "model_error": None, "field_responses": [],
             "data_transforms": []}  # fmt: skip

    def choices(
        changes: dict[str, object], *, derived: bool = False, **state: bool
    ) -> tuple[str, list[str]]:
        config = cast(Any, SimpleNamespace(**(plain | changes)))
        found = surrogates.refit_refusals(config, active, observations, derived_geophysics=derived)
        run = cast(Any, SimpleNamespace(refit_refused=found))
        return check_failure_choices(run, **state), found

    # A model fitted on fields, unless its plugin says it refits without them.
    said, found = choices({})
    assert said == '"simulator"'
    assert "was fitted on state fields" in found[0]
    monkeypatch.setattr(type(active.model), "refits_without_fields", True, raising=False)
    assert choices({}) == ('"refit" or "simulator"', [])
    assert choices({}, exhausted=True)[0] == ('"refit" with a larger max_refits or "simulator"')
    # Every reason a run configured with "refit" is refused for, though this one says "stop".
    reasons: tuple[tuple[dict[str, object], str], ...] = (
        ({"model_error": object()}, "[model_error]"),
        ({"field_responses": [object()]}, "[[field_responses]]"),
        ({"data_transforms": [object()]}, "[[data_transforms]]"),
    )
    for changes, reason in reasons:
        said, found = choices(changes)
        assert said == '"simulator"'
        assert len(found) == 1
        assert reason in found[0]
    said, found = choices({}, derived=True)
    assert said == '"simulator"'
    assert "[geophysics]" in found[0]
    manifest.snapshots = None
    said, found = choices({})
    assert said == '"simulator"'
    assert "no snapshot set" in found[0]
    # An iterative method that cannot rescore its accepted iterate takes neither.
    assert choices({}, can_change_source=False)[0] == ""


def test_a_survey_declaring_eqlnum_gets_the_missing_statics_refusal(
    written: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """EQLNUM a survey declares (no deck temperature) is refused as any static array the
    pack lacks, not taken for the temperature regions."""
    grid, case = written
    model = _avo_model(_avo_section(grid))
    keys = _keys(model)
    assert model.temperature is None
    monkeypatch.setattr(AVOSurvey, "static_fields", lambda self, context: frozenset({"EQLNUM"}))
    forward = PredictedGeophysics(model, _pack(case))
    assert "EQLNUM" in forward.static_names(keys)
    assert forward.field_names(keys, FIELDS) == ("PRESSURE", "SWAT")  # no region refusal
    with pytest.raises(ConfigError, match=r"static array\(s\) EQLNUM, which the reference"):
        forward.check_case(keys)


def test_gravity_data_alone_need_no_elastic_statics(
    tmp_path: Path, written: tuple[Path, Path]
) -> None:
    """With an AVO datum configured but only gravity observed, the elastic properties'
    statics (and temperature regions) are not required; with the AVO data they are."""
    grid, case = written
    np.save(tmp_path / "stations.npy", STATIONS)
    avo = _avo_section(grid).data[0].model_dump()
    gravity = {"kind": "gravity", "datatype": "grav", "vintages": ["2020-07-01"],
               "options": {"baseline": "2020-01-01",
                           "stations": {"file": str(tmp_path / "stations.npy")}}}  # fmt: skip
    section = GeophysicsSection.model_validate(
        {**_avo_section(grid).model_dump(), "data": [avo, gravity]}
    )
    attribute = avo_attributes.create(section.data[0].avo().attribute)
    model = build_geophysics_model(
        section, StandardModel(), [Zoeppritz(), None], [attribute, None], None, [None, None]
    )
    model = _with_tables(model, 2)
    keys = _keys(model)
    grav = [k for k in keys if k.datatype == "grav"]
    bare = PredictedGeophysics(model, _pack(case, statics=[]))
    assert bare.static_names(grav) == ()
    bare.check_case(grav)
    assert bare.static_names(keys) == ("DEPTH", "EQLNUM", "PORO")
    with pytest.raises(ConfigError, match="no EQLNUM"):
        bare.check_case(keys)


def test_a_start_the_pack_cannot_serve_is_predicted_whole_or_refused(
    tmp_path: Path, written: tuple[Path, Path], caplog: pytest.LogCaptureFixture
) -> None:
    """The runs' initial RPORV differs when the porosity is estimated, so the pack leaves it
    out: gravity at the start is then computed from the predicted initial state (as with a
    pack that says its initial state is no member's), or refused when the start is no field
    time; a pack that has all the arrays read keeps the exact start."""
    grid, case = written
    np.save(tmp_path / "stations.npy", STATIONS)
    section = GeophysicsSection.model_validate(
        {"grid_file": grid, "data": [
            {"kind": "gravity", "datatype": "grav", "vintages": ["2020-07-01"],
             "options": {"baseline": "2020-01-01",
                         "stations": {"file": str(tmp_path / "stations.npy")}}}]}
    )  # fmt: skip
    model = build_geophysics_model(section, None, [None], [None], None, [None])
    keys = _keys(model)
    whole = _pack(case)
    shared = {n: v for n, v in whole.initial.items() if n != "RPORV"}
    times = whole.field_times
    exact = PredictedGeophysics(model, whole)
    assert exact.with_initial_for(keys, FIELDS, times) is exact
    lacking = PredictedGeophysics(model, _pack(case, initial=shared))
    with pytest.raises(ConfigError, match=r"reads RPORV at 2020-01-01.*among its field_times"):
        lacking.with_initial_for(keys, FIELDS, times[1:]).field_names(keys, FIELDS)
    with caplog.at_level("INFO"):
        predicted = lacking.with_initial_for(keys, FIELDS, times)
    assert "the deck runs share no RPORV there" in caplog.text
    names = predicted.field_names(keys, FIELDS)
    reader = EclipseFiles(case)
    states = [reader.state(t, FIELDS) for t in reader.times()]
    fields = {n: np.stack([_whole(s[n]) for s in states], axis=1) for n in names}
    fields["RPORV"][:, 0] *= 1.01  # the start's is the surrogate's own, whatever the pack's is
    told = PredictedGeophysics(model, _pack(case, exact=False))
    values = predicted.forecast(0, {}, fields, times, keys)
    np.testing.assert_array_equal(values, told.forecast(0, {}, fields, times, keys))
    assert np.any(values != exact.forecast(0, {}, fields, times, keys))
