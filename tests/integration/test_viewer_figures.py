"""The 3D viewers' figures with the real programs (opt-in).

``APEX_RUN_PARAVIEW=1`` draws with ParaView, and with PyVista where a Python has it;
``APEX_RUN_RESINSIGHT=1`` with ResInsight. The tests find the programs themselves: under
``~/softwares`` (:data:`STANDARD`), else on the ``PATH``. A switch that is on and finds no
program fails its tests with the reason.

The check is the same for every viewer and needs no stored picture: a layer seen from above
and two sections are drawn with a random value per cell, and the pixel at each cell's middle,
worked out here from the grid file and the camera, must have the colour of that cell's value.
The values differ from layer to layer by more than within one, so a viewer that scaled the
colours to the cells it shows would fail; the true model's scale leaves some of the posterior's
values beyond it; and a whole side of the grid has no value.
"""

import importlib.util
import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

pytest.importorskip("matplotlib")

import matplotlib
import matplotlib.pyplot as plt

import apex.reporting.figures.viewers as viewer_figures
from apex.core.figures import GridView, IterateView, Viewers
from apex.core.plugins import figures
from apex.storage.egrid import EgridGeometry

pytestmark = pytest.mark.integration

EGRID = Path(__file__).resolve().parents[2] / "examples" / "3dbox_production_avo" / "REF.EGRID"
SOFTWARES = Path.home() / "softwares"
#: Where each program is looked for before the ``PATH``.
STANDARD = {
    "pvbatch": "ParaView*/bin/pvbatch",
    "ResInsight": "ResInsight*/bin/ResInsight",
    "Xvfb": "xvfb*/bin/Xvfb",
}


def _program(name: str, switch: str) -> str:
    found = sorted(SOFTWARES.glob(STANDARD[name])) if SOFTWARES.is_dir() else []
    program = str(found[-1]) if found else shutil.which(name)
    if program is None:
        pytest.fail(f"{switch}=1 but no {name} at ~/softwares/{STANDARD[name]} nor on the PATH")
    return program


def _python(module: str) -> str | None:
    """Return a Python that has ``module``: this one (``""``), or a virtual environment."""
    if importlib.util.find_spec(module) is not None:
        return ""
    python = SOFTWARES / f"{module}-venv" / "bin" / "python"
    return str(python) if python.is_file() else None


@pytest.fixture(params=["paraview", "pyvista", "resinsight"])
def viewer(request: pytest.FixtureRequest) -> tuple[str, Viewers]:
    """Return the figure and the viewers that draw it, if its switch is on."""
    name: str = request.param
    switch = "APEX_RUN_RESINSIGHT" if name == "resinsight" else "APEX_RUN_PARAVIEW"
    if os.environ.get(switch) != "1":
        pytest.skip(f"set {switch}=1")
    if name == "paraview":
        return name, Viewers(pvbatch=_program("pvbatch", switch))
    python = _python("pyvista" if name == "pyvista" else "rips")
    if name == "pyvista":
        if python is None:
            pytest.skip("no PyVista here or in ~/softwares/pyvista-venv (ParaView is tested)")
        return "paraview", Viewers(pvbatch="no-pvbatch", pyvista_python=python or None)
    if python is None:
        pytest.fail(f"{switch}=1 but no rips here nor in ~/softwares/rips-venv")
    return name, Viewers(resinsight=_program("ResInsight", switch), xvfb=_program("Xvfb", switch),
                         resinsight_python=python or None)  # fmt: skip


class _View:
    """A run's view with the 3dBox grid and one variable of random values."""

    posterior_iteration = 0

    def __init__(self, viewers: Viewers) -> None:
        self.viewers = viewers
        self.box = EgridGeometry(EGRID)
        size = int(np.prod(self.box.dims))
        nx, _, nz = self.box.dims
        i, _, k = np.unravel_index(np.arange(size), self.box.dims, order="F")
        spread = np.random.default_rng(3).uniform(0.0, 1.0, size)
        self.values = 10.0 ** (3 * (k + spread) / nz)  # 1 to 1000, a range of its own per layer
        # Cells the variable has no value for: every 7th, and the eastern side.
        self.actnum = (np.arange(size) % 7 != 0) & (i < 0.8 * nx)

    def variables(self) -> list[str]:
        return ["poro"]

    def grid(self, variable: str) -> GridView:
        return GridView(self.box.dims, "F", self.actnum)

    def geometry(self, variable: str) -> EgridGeometry:
        return self.box

    def truth(self) -> dict[str, NDArray[np.float64]]:
        return {"poro": self.values}

    def iterate(self, iteration: int) -> IterateView:
        # Beyond the true model's colour scale at both ends.
        wider = 30 * (self.values / 30) ** 1.3
        state = {"poro": np.column_stack((wider, wider))}
        return IterateView(iteration, state, np.zeros((0, 2)), np.arange(2))


@pytest.mark.parametrize("log", [False, True])
def test_each_cell_has_its_values_colour(
    log: bool, viewer: tuple[str, Viewers], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    name, viewers = viewer
    view = _View(viewers)
    nx, ny, nz = view.box.dims
    scenes: list[dict[str, Any]] = []
    raw: list[NDArray[np.float64]] = []

    def keep(self: Any, command: Any, scene: dict[str, Any], *rest: Any) -> None:  # noqa: ANN401
        start(self, command, scene, *rest)
        scenes.append(scene)
        raw.extend(plt.imread(p["file"])[:, :, :3] for p in scene["pictures"])

    start = viewer_figures._GridScene._start
    monkeypatch.setattr(viewer_figures._GridScene, "_start", keep)
    figure = figures.create(name, kinds=["ref", "post"], views=["3d", "layers", "sections"],
                            log=["poro"] if log else [],
                            layers=[nz], sections=[f"i={nx // 3}", f"j={ny // 3}"])  # fmt: skip
    assert figure.applies(view) is None  # type: ignore[arg-type]
    pngs = figure.draw(view, tmp_path)  # type: ignore[arg-type]
    assert len(pngs) == 8
    assert all(p.is_file() and p.with_suffix(".pdf").is_file() for p in pngs)

    # ResInsight also shows the active cells without a value: they count for the middle.
    active = view.box.active()
    cells = np.flatnonzero(active if name == "resinsight" else active & view.actnum)
    corners = view.box.corners(cells) * [1.0, 1.0, -1.0]
    corners -= (corners.min(axis=(0, 1)) + corners.max(axis=(0, 1))) / 2
    ijk = np.column_stack(np.unravel_index(cells, view.box.dims, order="F"))
    of_kind = {"ref": view.values, "post": view.iterate(0).state["poro"][:, 0]}
    jet = matplotlib.colormaps["jet"]
    (scene,) = scenes
    flat = [(p, r) for p, r in zip(scene["pictures"], raw, strict=True) if p["axis"]]
    assert len(flat) == 6
    for picture, pixels in flat:
        values = of_kind[picture["values"].split("/")[1]][cells]
        shown = view.actnum[cells] & (ijk[:, "ijk".index(picture["axis"])] == picture["at"])
        middles = corners[shown].mean(axis=1) * [1.0, 1.0, picture["z_scale"]]
        camera = picture["camera"]
        back = np.subtract(camera["position"], camera["focal"])
        right = np.cross(camera["up"], back / np.linalg.norm(back))
        across = (middles - camera["focal"]) @ np.column_stack((right, camera["up"]))
        height, width = pixels.shape[:2]
        scale = height / 2 / camera["half_height"]
        column = np.round(width / 2 + across[:, 0] * scale).astype(int)
        row = np.round(height / 2 - across[:, 1] * scale).astype(int)
        low, high = picture["limits"]
        assert picture["log"] == log
        assert (low, high) == pytest.approx((view.values[active & view.actnum].min(),
                                             view.values[active & view.actnum].max()))  # fmt: skip
        scaled = np.log if log else np.asarray
        part = (scaled(values[shown]) - scaled(low)) / (scaled(high) - scaled(low))
        wanted = jet(np.clip(part, 0, 1))[:, :3]
        off = np.abs(pixels[row, column] - wanted).max(axis=1)
        # A pixel on an edge may show the neighbour.
        assert (off < 0.06).mean() > 0.97, (picture["axis"], np.percentile(off, [50, 90, 99]))


def test_every_side_has_its_values_colour(
    viewer: tuple[str, Viewers], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In the 3D view the top and both visible sides are one colour for one value."""
    name, viewers = viewer
    view = _View(viewers)
    nx, ny, nz = view.box.dims
    ijk = np.column_stack(np.unravel_index(np.arange(nx * ny * nz), view.box.dims, order="F"))
    view.actnum = np.ones(len(ijk), bool)
    view.values = np.full(len(ijk), 0.7)
    # Two cells inside, not seen, give the colour scale its ends.
    middle = np.array([nx // 2, ny // 2, nz // 2])
    view.values[(ijk == middle).all(axis=1)] = 0.0
    view.values[(ijk == middle + np.array([1, 0, 0])).all(axis=1)] = 1.0
    raw: list[NDArray[np.float64]] = []
    scenes: list[dict[str, Any]] = []
    start = viewer_figures._GridScene._start

    def keep(self: Any, command: Any, scene: dict[str, Any], *rest: Any) -> None:  # noqa: ANN401
        start(self, command, scene, *rest)
        scenes.append(scene)
        raw.append(plt.imread(scene["pictures"][0]["file"])[:, :, :3])

    monkeypatch.setattr(viewer_figures._GridScene, "_start", keep)
    figure = figures.create(name, kinds=["ref"], views=["3d"])
    figure.draw(view, tmp_path)  # type: ignore[arg-type]
    (picture,), (pixels,) = scenes[0]["pictures"], raw
    wanted = matplotlib.colormaps["jet"](0.7)[:3]
    same = np.abs(pixels - wanted).max(axis=2) < 0.03
    drawn = (pixels < 0.98).any(axis=2)
    # The rest: the outline, or ResInsight's edges of the cells.
    least = 0.5 if name == "resinsight" else 0.95
    assert same[drawn].mean() > least
    dark = (np.abs(pixels - 0.2) < 0.1).all(axis=2)
    assert name == "resinsight" or dark.sum() > 500  # the outline is there
    # The middle of each face seen: of the top, and of the sides to the south and the west.
    corners = view.box.corners(np.arange(len(ijk))) * [1.0, 1.0, -1.0]
    low, high = corners.min(axis=(0, 1)), corners.max(axis=(0, 1))
    half = (high - low) / 2 * [1.0, 1.0, picture["z_scale"]]
    camera = picture["camera"]
    back = np.subtract(camera["position"], camera["focal"])
    back /= np.linalg.norm(back)
    axes = np.column_stack((np.cross(camera["up"], back), camera["up"]))
    height, width = pixels.shape[:2]
    for axis in range(3):
        face = np.zeros(3)
        face[axis] = np.sign(back[axis]) * half[axis]
        across = face @ axes * height / 2 / camera["half_height"]
        if name == "resinsight":  # it draws in perspective: what is nearer is larger
            far = (height + 320) / height * camera["half_height"] / np.tan(np.radians(20))
            across *= far / (far + camera["depth"] - face @ back)
        row, column = round(height / 2 - across[1]), round(width / 2 + across[0])
        # A window: a line may cross the middle.
        assert same[row - 8 : row + 9, column - 8 : column + 9].mean() > min(least, 0.8), "xyz"[
            axis
        ]
