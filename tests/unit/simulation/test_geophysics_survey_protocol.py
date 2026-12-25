"""The geophysical survey interface: the protocol, its registry and the view.

A toy survey registered in a test runs end to end through
:meth:`~apex.workflows.geophysics.GeophysicsModel.forecast`, reading a restart array through
the view; ``forecast_reader`` equals ``forecast`` bit for bit; the restart needs of core's
kinds are unchanged; an unknown kind is refused, naming the known ones. The case files are
written with resdata (``tests/conftest.py``); no simulator runs.
"""

import datetime as dt
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from apex.algorithms.geophysics import Geertsma, StandardModel, Zoeppritz
from apex.algorithms.geophysics.registries import avo_attributes
from apex.core.errors import ConfigError
from apex.core.geophysics import (
    Survey,
    SurveyBase,
    SurveyContext,
    SurveyView,
    geophysical_surveys,
)
from apex.domain.config import GeophysicsDataSection, GeophysicsSection, avo_datatype
from apex.domain.observations import DataKey
from apex.services.plugins import check_options, geophysics_sections
from apex.simulation.eclipse_files import EclipseFiles
from apex.workflows.geophysics import (
    AVOSurvey,
    DisplacementSurvey,
    GeophysicsModel,
    GravitySurvey,
    SurveyBuild,
    build_geophysics_model,
)

SHAPE = (3, 2, 2)
JAN, JUL, OCT = dt.date(2020, 1, 1), dt.date(2020, 7, 1), dt.date(2020, 10, 1)
ACTNUM = [1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1]
N_ACTIVE = 11
STATIONS = np.array([[50.0, 50.0, 300.0], [150.0, 100.0, 300.0], [-400.0, 250.0, 280.0]])

type Array = NDArray[np.float64]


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


@dataclass(frozen=True)
class _MeanSaturation(SurveyBase):
    """A toy survey: ``scale`` times each active cell's water saturation at a vintage."""

    datatype: str
    vintages: tuple[dt.date, ...]
    scale: float

    @property
    def field_size(self) -> int:
        return N_ACTIVE

    @property
    def extent(self) -> str:
        return f"{N_ACTIVE} cells"

    def datatypes(self) -> dict[str, int]:
        return {self.datatype: 0}

    def state_fields(self, context: SurveyContext) -> frozenset[str]:
        return frozenset({"SWAT"})

    def times_needed(self, vintage: dt.date) -> tuple[dt.date, ...]:
        return (vintage,)

    def values(self, view: SurveyView, date: dt.date) -> Array:
        swat = view.state(date, ("SWAT",))["SWAT"]
        out: Array = self.scale * swat[np.newaxis, :]
        return out


def _toy(datum: GeophysicsDataSection, context: SurveyBuild, scale: float = 1.0) -> Survey:
    """Build the toy survey (its option ``scale`` from the entry's table)."""
    return _MeanSaturation(
        datum.datatype, tuple(dt.date.fromisoformat(v) for v in datum.vintages), scale
    )


@pytest.fixture
def toy_kind() -> Iterator[str]:
    geophysical_surveys.add("toy_saturation", _toy)
    yield "toy_saturation"
    geophysical_surveys.remove("toy_saturation")


def _station_section(grid: Path, tmp_path: Path, **displacement: Any) -> GeophysicsSection:  # noqa: ANN401
    np.save(tmp_path / "stations.npy", STATIONS)
    stations = {"file": str(tmp_path / "stations.npy")}
    return GeophysicsSection.model_validate(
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


def _keys(model: GeophysicsModel) -> list[DataKey]:
    """Every key of every field at every vintage."""
    sizes = model.field_sizes()
    return [
        DataKey(t, name, i)
        for name, times in model.field_vintages().items()
        for t in times
        for i in range(sizes[name])
    ]


def test_a_registered_survey_builds_from_its_table_and_forecasts_through_the_view(
    tmp_path: Path,
    write_grid: Callable[..., Path],
    write_case: Callable[..., Path],
    toy_kind: str,
) -> None:
    grid = write_grid(tmp_path / "REF.EGRID", SHAPE, actnum=ACTNUM)
    section = GeophysicsSection.model_validate(
        {
            "grid_file": grid,
            "data": [{"kind": toy_kind, "datatype": "sat", "vintages": ["2020-07-01"],
                      "options": {"scale": 2.0}}],
        }
    )  # fmt: skip
    datum = section.data[0]
    assert datum.plugin_options() == {"scale": 2.0}
    assert datum.baseline() is None
    # Validation sees the kind as a plugin section, its options checked by its signature.
    assert geophysics_sections_of(section) == [("geophysical_surveys", toy_kind)]
    assert check_options("geophysical_surveys", toy_kind, {"scale": 2.0}) == []
    assert check_options("geophysical_surveys", toy_kind, {"scael": 2.0}) != []

    model = build_geophysics_model(section, None, [None], [None])
    assert isinstance(model.surveys[0], Survey)
    assert model.restart_needs() == {"SWAT": "sat"}
    assert model.positions("sat") is None
    with pytest.raises(ConfigError, match="no grid a wavelet transform"):
        model.wavelet_layout("sat")
    case = write_case(tmp_path / "m" / "C", SHAPE, _restarts(), actnum=ACTNUM)
    got = model.forecast(case, [DataKey("2020-07-01", "sat", i) for i in range(N_ACTIVE)])
    np.testing.assert_allclose(got, 2.0 * np.linspace(0.2, 0.8, N_ACTIVE), rtol=1e-6)


@pytest.mark.parametrize(
    ("datatype", "rows", "fields"),
    [("em", 2, "['em_0', 'em_1']"), ("other", 1, "['other']")],
)
def test_a_registered_survey_giving_other_fields_than_its_datatype_is_refused(
    tmp_path: Path, write_grid: Callable[..., Path], datatype: str, rows: int, fields: str
) -> None:
    """Configuration-level checks (wavelet layouts, study metrics, duplicates) know a
    registered kind's datum as one field named by its datatype, so a survey giving others
    (several, or one of another name) is refused when built, not half seen."""

    def other_fields(datum: Any, context: Any) -> _Configurable:  # noqa: ANN401
        return _Configurable(datatype, (JUL,), 1.0, rows=rows)

    grid = write_grid(tmp_path / "REF.EGRID", SHAPE, actnum=ACTNUM)
    section = GeophysicsSection.model_validate(
        {"grid_file": grid, "data": [{"kind": "toy_two", "datatype": "em",
                                      "vintages": ["2020-07-01"], "options": {}}]}
    )  # fmt: skip
    geophysical_surveys.add("toy_two", other_fields)
    try:
        with pytest.raises(ConfigError, match=re.escape(f"gives the fields {fields}")):
            build_geophysics_model(section, None, [None], [None])
    finally:
        geophysical_surveys.remove("toy_two")


@dataclass(frozen=True)
class _LowerCase(_MeanSaturation):
    """The toy survey naming its restart array in lower case."""

    def state_fields(self, context: SurveyContext) -> frozenset[str]:
        return frozenset({"swat"})

    def values(self, view: SurveyView, date: dt.date) -> Array:
        out: Array = self.scale * view.state(date, ("swat",))["swat"][np.newaxis, :]
        return out


def test_a_mnemonic_in_lower_case_is_read_as_the_deck_check_confirms_it(
    tmp_path: Path, write_grid: Callable[..., Path], write_case: Callable[..., Path]
) -> None:
    """The deck check upper-cases a survey's mnemonics, so the view reads them so too and
    returns them under the survey's own names."""
    model = _toy_model(tmp_path, write_grid, _LowerCase("sat", (JUL,), 1.0))
    assert model.restart_needs() == {"SWAT": "sat"}
    case = write_case(tmp_path / "m" / "C", SHAPE, _restarts(), actnum=ACTNUM)
    got = model.forecast(case, [DataKey("2020-07-01", "sat", i) for i in range(N_ACTIVE)])
    np.testing.assert_allclose(got, np.linspace(0.2, 0.8, N_ACTIVE), rtol=1e-6)


def geophysics_sections_of(section: GeophysicsSection) -> list[tuple[str, str]]:
    """Return ``geophysics_sections``' (registry, name) of a configuration with ``section``."""

    class _Config:
        geophysics = section

    return [(r, s.name) for r, s in geophysics_sections(_Config())]  # type: ignore[arg-type]


def test_forecast_reader_equals_forecast_bit_for_bit(
    tmp_path: Path, write_grid: Callable[..., Path], write_case: Callable[..., Path]
) -> None:
    grid = write_grid(tmp_path / "REF.EGRID", SHAPE, actnum=ACTNUM)
    case = write_case(tmp_path / "m" / "C", SHAPE, _restarts(), actnum=ACTNUM)
    models = [
        _avo_model(_avo_section(grid)),
        _avo_model(_avo_section(grid, form="traces", four_d="differences", baseline="2020-01-01")),
        _avo_model(_avo_section(grid, four_d="differences", baseline="2020-01-01",
                                baseline_mode="rolling")),
        _avo_model(_avo_section(grid, angles=[0], attribute="time_shift", baseline="2020-01-01",
                                four_d="differences")),
        build_geophysics_model(_station_section(grid, tmp_path, compressibility=1e-9),
                               None, [None, None], [None, None], None, [None, Geertsma()]),
        build_geophysics_model(
            _station_section(grid, tmp_path, compressibility=1e-9, volume="pore"), None,
            [None, None], [None, None], None, [None, Geertsma()],
        ),
        build_geophysics_model(
            _station_section(grid, tmp_path, volume_change="pore_volume"), None, [None, None],
            [None, None], None, [None, Geertsma()],
        ),
    ]  # fmt: skip
    for model in models:
        keys = _keys(model)
        expected = model.forecast(case, keys)
        got = model.forecast_reader(EclipseFiles(case), keys)
        assert got.tobytes() == expected.tobytes()
        assert np.abs(expected).max() > 0


def test_core_kinds_keep_their_restart_needs(
    tmp_path: Path, write_grid: Callable[..., Path]
) -> None:
    grid = write_grid(tmp_path / "REF.EGRID", SHAPE, actnum=ACTNUM)
    stations = build_geophysics_model(
        _station_section(grid, tmp_path, compressibility=1e-9), None, [None, None],
        [None, None], None, [None, Geertsma()],
    )  # fmt: skip
    gravity, displacement = stations.surveys
    assert isinstance(gravity, GravitySurvey)
    assert isinstance(displacement, DisplacementSurvey)
    # The bulk volume and the pressure: no RPORV for the displacement.
    assert stations.restart_needs() == {"DEN": "grav", "RPORV": "grav"}
    pore = build_geophysics_model(
        _station_section(grid, tmp_path, volume_change="pore_volume"), None, [None, None],
        [None, None], None, [None, Geertsma()],
    )  # fmt: skip
    assert pore.restart_needs() == {"DEN": "grav", "RPORV": "grav, sub"}
    avo = _avo_model(_avo_section(grid))
    assert isinstance(avo.surveys[0], AVOSurvey)
    assert avo.restart_needs() == {}  # the standard model reads no densities
    assert avo.surveys[0].times_needed(JUL) == (JUL,)
    fixed = _avo_model(_avo_section(grid, four_d="differences", baseline="2020-01-01"))
    assert fixed.surveys[0].times_needed(OCT) == (OCT, JAN)
    rolling = _avo_model(
        _avo_section(grid, four_d="differences", baseline="2020-01-01", baseline_mode="rolling")
    )
    assert rolling.surveys[0].times_needed(JUL) == (JUL, JAN)
    assert rolling.surveys[0].times_needed(OCT) == (OCT, JUL)
    assert gravity.times_needed(OCT) == (OCT, JAN)
    assert avo_datatype("avo", 10) in avo.field_sizes()


def test_an_unknown_kind_is_refused_naming_the_known_ones(
    tmp_path: Path, write_grid: Callable[..., Path]
) -> None:
    grid = write_grid(tmp_path / "REF.EGRID", SHAPE, actnum=ACTNUM)
    section = GeophysicsSection.model_validate(
        {
            "grid_file": grid,
            "data": [{"kind": "magnetic", "datatype": "mag", "vintages": ["2020-07-01"],
                      "options": {"x": 1}}],
        }
    )  # fmt: skip
    with pytest.raises(ConfigError, match=r"mag: kind 'magnetic': unknown geophysical_surveys"):
        build_geophysics_model(section, None, [None], [None])
    (problem,) = check_options("geophysical_surveys", "magnetic", {"x": 1})
    assert "unknown geophysical_surveys plugin 'magnetic'" in problem
    assert "avo, gravity, seafloor_displacement" in problem


def test_core_kinds_dump_as_before() -> None:
    """Core's kinds keep their typed options, so their configuration (and a run's identity)
    dumps as it did with the closed kind; a registered kind keeps its table."""
    stations = {"spacing": 500.0}
    datum = GeophysicsDataSection.model_validate(
        {"kind": "gravity", "datatype": "grav", "vintages": ["2026-01-01"],
         "options": {"baseline": "2025-01-01", "stations": stations}}
    )  # fmt: skip
    assert type(datum.options).__name__ == "GravityOptions"
    # The dump made by commit 99836000, before the kinds became a registry.
    assert datum.model_dump_json() == (
        '{"kind":"gravity","datatype":"grav","vintages":["2026-01-01"],"options":'
        '{"baseline":"2025-01-01","stations":{"spacing":500.0,"padding":0.0,"depth":0.0,'
        '"seabed_file":null,"seabed_key":null,"refine":null},"model":"point_mass",'
        '"gravitational_constant":6.6743e-11}}'
    )
    again = GeophysicsDataSection.model_validate_json(datum.model_dump_json())
    assert again == datum
    plugin = GeophysicsDataSection.model_validate(
        {"kind": "em", "datatype": "em", "vintages": ["2026-01-01"],
         "options": {"baseline": "2025-01-01", "stations": stations}}
    )  # fmt: skip
    assert plugin.options == {"baseline": "2025-01-01", "stations": stations}
    assert GeophysicsDataSection.model_validate_json(plugin.model_dump_json()) == plugin


# --- the review's fixes ------------------------------------------------------------------


@dataclass(frozen=True)
class _Configurable(_MeanSaturation):
    """The toy survey with what a test sets: its rows, its shape, its elastic reads."""

    rows: int = 1
    shape: tuple[int, int] | None = None
    elastic: bool = False
    folder: bool = False

    @property
    def needs_work_dir(self) -> bool:
        return self.folder

    def datatypes(self) -> dict[str, int]:
        if self.rows == 1:
            return {self.datatype: 0}
        return {f"{self.datatype}_{r}": r for r in range(self.rows)}

    def values(self, view: SurveyView, date: dt.date) -> Array:
        if self.elastic:
            view.elastic(date)
        shape = self.shape or (self.rows, N_ACTIVE)
        return np.zeros(shape)


def _toy_model(
    tmp_path: Path, write_grid: Callable[..., Path], *surveys: Survey
) -> GeophysicsModel:
    grid = write_grid(tmp_path / "REF.EGRID", SHAPE, actnum=ACTNUM)
    from apex.simulation.geophysics import Grid

    return GeophysicsModel(None, None, tuple(surveys), Grid.read(grid))


def test_a_survey_of_another_shape_is_refused_naming_both(
    tmp_path: Path, write_grid: Callable[..., Path], write_case: Callable[..., Path]
) -> None:
    survey = _Configurable("odd", (JUL,), 1.0, rows=2, shape=(2, 5))
    model = _toy_model(tmp_path, write_grid, survey)
    case = write_case(tmp_path / "m" / "C", SHAPE, _restarts(), actnum=ACTNUM)
    with pytest.raises(ConfigError, match=r"odd: .*shape \(2, 5\), not .* \(2, 11\)"):
        model.forecast(case, [DataKey("2020-07-01", "odd_0", 0)])


def test_two_surveys_giving_one_field_are_refused(
    tmp_path: Path, write_grid: Callable[..., Path]
) -> None:
    a = _Configurable("sat", (JUL,), 1.0)
    b = _Configurable("sat", (OCT,), 2.0)
    with pytest.raises(ConfigError, match="sat and sat both give the field sat"):
        _toy_model(tmp_path, write_grid, a, b)


def test_the_elastic_properties_without_a_pem_name_the_survey(
    tmp_path: Path, write_grid: Callable[..., Path], write_case: Callable[..., Path]
) -> None:
    model = _toy_model(tmp_path, write_grid, _Configurable("seis", (JUL,), 1.0, elastic=True))
    case = write_case(tmp_path / "m" / "C", SHAPE, _restarts(), actnum=ACTNUM)
    with pytest.raises(ConfigError, match=r"seis reads the elastic properties, which need"):
        model.forecast(case, [DataKey("2020-07-01", "seis", 0)])


def test_a_survey_needing_the_members_folder_is_refused_by_forecast_reader(
    tmp_path: Path, write_grid: Callable[..., Path], write_case: Callable[..., Path]
) -> None:
    model = _toy_model(tmp_path, write_grid, _Configurable("em", (JUL,), 1.0, folder=True))
    case = write_case(tmp_path / "m" / "C", SHAPE, _restarts(), actnum=ACTNUM)
    keys = [DataKey("2020-07-01", "em", 0)]
    assert model.forecast(case, keys).shape == (1,)  # a member's folder: allowed
    with pytest.raises(ConfigError, match="em: the survey runs a program in the member's"):
        model.forecast_reader(EclipseFiles(case), keys)


def test_a_plugin_kind_sees_whether_elastic_properties_are_available(
    tmp_path: Path, write_grid: Callable[..., Path], toy_kind: str
) -> None:
    """A plugin kind with a PEM must have the overburden too (both or neither), and its
    build context says whether the view gives elastic properties."""
    from pydantic import ValidationError

    grid = write_grid(tmp_path / "REF.EGRID", SHAPE, actnum=ACTNUM)
    datum = {"kind": toy_kind, "datatype": "sat", "vintages": ["2020-07-01"], "options": {}}
    with pytest.raises(ValidationError, match="pem and overburden_pressure go together"):
        GeophysicsSection.model_validate(
            {"grid_file": grid, "pem": {"name": "standard"}, "data": [datum]}
        )
    seen: list[bool] = []

    def factory(datum: GeophysicsDataSection, context: SurveyBuild) -> Survey:
        seen.append(context.elastic_available)
        return _toy(datum, context)

    geophysical_surveys.add("toy_elastic", factory)
    try:
        for pem in (None, StandardModel()):
            extra = {"pem": {"name": "standard"},
                     "overburden_pressure": {"gradient": 22600.0}} if pem else {}  # fmt: skip
            section = GeophysicsSection.model_validate(
                {"grid_file": grid, **extra, "data": [{**datum, "kind": "toy_elastic"}]}
            )
            build_geophysics_model(section, pem, [None], [None])
    finally:
        geophysical_surveys.remove("toy_elastic")
    assert seen == [False, True]


def test_core_only_configurations_keep_the_avo_only_rule() -> None:
    from pydantic import ValidationError

    gravity = {"kind": "gravity", "datatype": "grav", "vintages": ["2026-01-01"],
               "options": {"baseline": "2025-01-01", "stations": {"spacing": 500.0}}}  # fmt: skip
    with pytest.raises(ValidationError, match="used only by AVO data; remove them"):
        GeophysicsSection.model_validate(
            {"grid_file": "g.EGRID", "pem": {"name": "standard"},
             "overburden_pressure": {"gradient": 22600.0}, "data": [gravity]}
        )  # fmt: skip


@pytest.mark.parametrize("options", ["x", 3, ["a"]])
def test_options_that_are_no_table_are_refused_readably(options: object) -> None:
    from pydantic import ValidationError

    for kind in ("gravity", "magnetic"):
        with pytest.raises(ValidationError, match="options must be a table") as error:
            GeophysicsDataSection.model_validate(
                {"kind": kind, "datatype": "d", "vintages": ["2026-01-01"], "options": options}
            )
        assert "discriminator" not in str(error.value)


def test_option_strings_are_mapped_by_their_declarations() -> None:
    from apex.core.options import INPUT, TEXT, map_strings, mapping

    roles = {
        "grid": INPUT, "label": TEXT, "table": mapping(file=INPUT, name=TEXT), "grids": INPUT,
    }  # fmt: skip
    options = {
        "grid": "g.npy", "label": "x", "grids": ["p.npy", "q.npy"],
        "table": [{"file": "a.npy", "name": "a"}, {"file": "b.npy", "name": "b"}],
        "other_file": "o.npy", "other": {"file": "nested.npy"},
    }  # fmt: skip
    seen: list[tuple[str, str, str | None]] = []

    def change(key: str, text: str, role: object) -> str:
        seen.append((key, text, getattr(role, "kind", None)))
        return text.upper()

    out = map_strings(options, roles, change)
    assert out == {
        "grid": "G.NPY", "label": "X", "grids": ["P.NPY", "Q.NPY"],
        "table": [{"file": "A.NPY", "name": "A"}, {"file": "B.NPY", "name": "B"}],
        "other_file": "O.NPY", "other": {"file": "nested.npy"},
    }  # fmt: skip
    # Every element of a list has a key of its own, so none is lost from the listed files.
    assert ("table[0].file", "a.npy", "input") in seen
    assert ("table[1].file", "b.npy", "input") in seen
    assert ("grids[0]", "p.npy", "input") in seen
    assert ("grids[1]", "q.npy", "input") in seen
    keys = [key for key, _, _ in seen]
    assert len(keys) == len(set(keys))
    assert ("other_file", "o.npy", None) in seen
