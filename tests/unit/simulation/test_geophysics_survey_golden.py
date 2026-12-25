"""The geophysical surveys forecast as before the survey protocol.

The reference ``tests/data/reference/geophysics/survey_protocol_99836000.npz`` holds forecasts
made by commit 99836000, the code before the surveys became a protocol, on the cases below:
AVO maps, whole traces with a fixed baseline, a rolling baseline, a time shift, two AVO data (with
distinct datatypes and with one datatype shared), gravity (point masses and prisms) and seafloor
displacement (bulk, pore and pore-volume change). Regenerate only from that commit:
``python tests/unit/simulation/test_geophysics_survey_golden.py OUT.npz`` with ``PYTHONPATH`` at
its ``src``. Each forecast must also not depend on the order of its keys.
"""

import datetime as dt
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from apex.algorithms.geophysics import Geertsma, StandardModel, Zoeppritz
from apex.algorithms.geophysics.registries import avo_attributes
from apex.domain.config import GeophysicsSection
from apex.domain.observations import DataKey
from apex.workflows.geophysics import GeophysicsModel, build_geophysics_model

REFERENCE = (
    Path(__file__).parents[2] / "data" / "reference" / "geophysics" / "survey_protocol_99836000.npz"
)
SHAPE = (3, 2, 2)
JAN, JUL, OCT = dt.date(2020, 1, 1), dt.date(2020, 7, 1), dt.date(2020, 10, 1)
ACTNUM = [1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1]
N = 11
STATIONS = np.array([[50.0, 50.0, 300.0], [150.0, 100.0, 300.0], [-400.0, 250.0, 280.0]])
RESTARTS: dict[dt.date, dict[str, Any]] = {
    JAN: {"PRESSURE": 200.0, "SWAT": 0.3, "OIL_DEN": 800.0, "WAT_DEN": 1000.0, "RPORV": 12000.0},
    JUL: {
        "PRESSURE": np.linspace(170.0, 190.0, N),
        "SWAT": np.linspace(0.2, 0.8, N),
        "OIL_DEN": 790.0,
        "WAT_DEN": 1010.0,
        "RPORV": np.linspace(11800, 11900, N),
    },
    OCT: {
        "PRESSURE": 165.0,
        "SWAT": np.linspace(0.3, 0.9, N),
        "OIL_DEN": 785.0,
        "WAT_DEN": 1012.0,
        "RPORV": np.linspace(11700, 11850, N),
    },
}


def _avo(
    datatype: str = "avo",
    angles: tuple[float, ...] = (10, 12.5),
    **options: Any,  # noqa: ANN401
) -> dict[str, Any]:
    return {
        "kind": "avo",
        "datatype": datatype,
        "vintages": ["2020-07-01", "2020-10-01"],
        "options": {
            "angles": list(angles),
            "wavelet": {"frequency": 45.0, "length": 0.05},
            "overburden": {"vp": 2450.0, "vs": 849.0, "density": 2300.0},
            "times": {"start": 1.62, "end": 1.66, "step": 0.002},
            **options,
        },
    }


def models(grid: Path, stations: Path) -> dict[str, GeophysicsModel]:
    """Return the compared models, by name."""

    def avo_model(*data: dict[str, Any]) -> GeophysicsModel:
        section = GeophysicsSection.model_validate(
            {
                "pem": {"name": "standard"},
                "overburden_pressure": {"gradient": 22600.0, "surface": 101325.0},
                "grid_file": grid,
                "data": list(data),
            }
        )
        attributes = [
            avo_attributes.create("trace" if d.avo().form == "traces" else d.avo().attribute)
            for d in section.data
        ]
        return build_geophysics_model(
            section, StandardModel(), [Zoeppritz()] * len(section.data), attributes
        )

    def station_model(
        gravity: dict[str, Any] | None = None,
        **displacement: Any,  # noqa: ANN401
    ) -> GeophysicsModel:
        where = {"file": str(stations)}
        section = GeophysicsSection.model_validate(
            {
                "grid_file": grid,
                "data": [
                    {
                        "kind": "gravity",
                        "datatype": "grav",
                        "vintages": ["2020-07-01", "2020-10-01"],
                        "options": {"baseline": "2020-01-01", "stations": where, **(gravity or {})},
                    },
                    {
                        "kind": "seafloor_displacement",
                        "datatype": "sub",
                        "vintages": ["2020-07-01", "2020-10-01"],
                        "options": {"baseline": "2020-01-01", "stations": where, **displacement},
                    },
                ],
            }
        )
        return build_geophysics_model(
            section, None, [None, None], [None, None], None, [None, Geertsma()]
        )

    fixed: dict[str, Any] = {"four_d": "differences", "baseline": "2020-01-01"}
    return {
        "rms": avo_model(_avo()),
        "traces_fixed": avo_model(_avo(form="traces", **fixed)),
        "rolling": avo_model(_avo(baseline_mode="rolling", **fixed)),
        "tshift": avo_model(_avo(angles=(0,), attribute="time_shift", **fixed)),
        "two_avo_distinct": avo_model(_avo("a1", (10,)), _avo("a2", (20,), **fixed)),
        "two_avo_same_datatype": avo_model(_avo("avo", (10,)), _avo("avo", (20,), **fixed)),
        "st_bulk": station_model(compressibility=1e-9),
        "st_pore": station_model(compressibility=1e-9, volume="pore"),
        "st_pv": station_model(volume_change="pore_volume"),
        "st_prism": station_model(gravity={"model": "prism"}, compressibility=1e-9),
    }


def forecasts(
    work: Path, write_grid: Callable[..., Path], write_case: Callable[..., Path]
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return each model's forecast on all its keys, in order and in reverse order."""
    grid = write_grid(work / "REF.EGRID", SHAPE, actnum=ACTNUM)
    case = write_case(work / "m" / "C", SHAPE, RESTARTS, actnum=ACTNUM)
    np.save(work / "stations.npy", STATIONS)
    out = {}
    for name, model in models(grid, work / "stations.npy").items():
        sizes = model.field_sizes()
        keys = [
            DataKey(t, n, i)
            for n, times in model.field_vintages().items()
            for t in times
            for i in range(sizes[n])
        ]
        out[name] = (model.forecast(case, keys), model.forecast(case, keys[::-1])[::-1])
    return out


def test_every_survey_forecasts_as_before(
    tmp_path: Path, write_grid: Callable[..., Path], write_case: Callable[..., Path]
) -> None:
    reference = np.load(REFERENCE)
    found = forecasts(tmp_path, write_grid, write_case)
    assert sorted(found) == sorted(reference.files)
    for name, (forward, backward) in found.items():
        assert forward.dtype == reference[name].dtype, name
        # Byte for byte on the workstation that made the reference (2026-12-22); other CPUs may
        # round the float64 arithmetic differently in the last bits, far below what a wrong
        # baseline or another survey's fields (the regression this guards against) would give.
        np.testing.assert_allclose(forward, reference[name], rtol=1e-12, atol=0.0, err_msg=name)
        assert backward.tobytes() == forward.tobytes(), f"{name} depends on the keys' order"


if __name__ == "__main__":
    import importlib.util
    import sys
    import tempfile

    # Loaded by path: importing it as ``tests.conftest`` makes mypy see the file twice.
    spec = importlib.util.spec_from_file_location(
        "_geophysics_golden_conftest", Path(__file__).parents[2] / "conftest.py"
    )
    assert spec is not None
    assert spec.loader is not None
    writers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(writers)

    with tempfile.TemporaryDirectory() as work:
        found = forecasts(Path(work), writers._write_grid, writers._write_case)
    arrays: dict[str, Any] = {name: pair[0] for name, pair in found.items()}
    np.savez(sys.argv[1], **arrays)
