"""The figures drawn by ResInsight, ParaView and PyVista.

No viewer runs here: a small program stands in for ParaView's ``pvbatch``, so the scene it
is given, the limits it runs under and what becomes of its pictures are checked. The real
viewers draw in ``tests/integration/test_viewer_figures.py``.
"""

import dataclasses
import getpass
import importlib
import json
import os
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

pytest.importorskip("matplotlib")

from PIL import Image

import apex.reporting.figures.viewers as viewer_figures
from apex.agents.plotter import plot_facts, rules
from apex.core.figures import FigureRequest, GridGeometryError, Viewers
from apex.core.plugins import figures
from apex.reporting.figures.viewer_scripts import paraview_scene, resinsight_scene
from apex.reporting.figures.viewers import run_limited
from apex.services.figures import check_request, draw, pictures
from apex.services.settings import PlotterSection

#: The in-memory run of ``test_figures.py`` (mypy names that module by another path).
_shared = importlib.import_module("tests.workflows.test_figures")
FakeView = _shared.FakeView
DIMS: tuple[int, int, int] = _shared.DIMS
#: Large coordinates, as a projected system's; the middle layer dips along i.
ORIGIN = np.array([4.5e5, 6.7e6, 2000.0])


class BoxGeometry:
    """100 x 50 x 10 m cells; the cell (5, 4, 1) is inactive in the file only."""

    source = Path("/nowhere/CASE.EGRID")
    dims = DIMS

    def active(self) -> NDArray[np.bool_]:
        found = np.ones(int(np.prod(DIMS)), dtype=bool)
        found[-1] = False
        return found

    def corners(self, cells: NDArray[np.int64]) -> NDArray[np.float64]:
        low = np.column_stack(np.unravel_index(cells, DIMS, order="F"))
        steps = np.array([[i, j, k] for k in (0, 1) for j in (0, 1) for i in (0, 1)])
        found: NDArray[np.float64] = ORIGIN + (low[:, None, :] + steps[None]) * [100, 50, 10]
        return found


class CellView:
    """The figures' in-memory run with cell geometry and viewers of the test's own."""

    def __init__(self, viewers: Viewers) -> None:
        self.run = FakeView()
        self.viewers = viewers
        self.missing: str | None = None

    def __getattr__(self, name: str) -> Any:  # noqa: ANN401
        return getattr(self.run, name)

    def geometry(self, variable: str) -> BoxGeometry:
        if self.missing is not None:
            raise GridGeometryError(self.missing)
        return BoxGeometry()


#: The stand-in: draws each picture as a coloured block on white, and keeps the scene.
DRAWS = """
import json, shutil, sys, numpy as np
from pathlib import Path
from PIL import Image
scene = json.loads(Path(sys.argv[-1]).read_text())
for picture in scene["pictures"]:
    w, h = scene["size"]
    pixels = np.full((h, w, 3), 255, np.uint8)
    pixels[h // 4 : h // 2, w // 4 : 3 * w // 4] = (200, 30, 30)
    Image.fromarray(pixels).save(picture["file"])
shutil.copy(sys.argv[-1], KEEP + ".json")
shutil.copy(scene["arrays"], KEEP + ".npz")
"""

MakeViewers = Callable[[str], Viewers]


@pytest.fixture
def stand_in(tmp_path: Path) -> MakeViewers:
    """Return viewers whose ``pvbatch`` runs the given Python code."""

    def make(code: str) -> Viewers:
        program = tmp_path / "pvbatch"
        program.write_text(f"#!{sys.executable}\nKEEP = {str(tmp_path / 'scene')!r}\n{code}")
        program.chmod(0o755)
        return Viewers(resinsight="no-resinsight", xvfb="no-xvfb", pvbatch=str(program),
                       pyvista_python="no-python", cores=1)  # fmt: skip

    return make


def _scene(tmp_path: Path) -> tuple[dict[str, Any], dict[str, NDArray[Any]]]:
    with np.load(tmp_path / "scene.npz") as stored:
        return json.loads((tmp_path / "scene.json").read_text()), dict(stored)


def test_the_scene_holds_the_cells_values_and_views(tmp_path: Path, stand_in: MakeViewers) -> None:
    view = CellView(stand_in(DRAWS))
    figure = figures.create("paraview", variables=["permx"], kinds=["ref", "post", "std_post"],
                            views=["3d", "layers", "sections"], layers=[2],
                            sections=["i=3"])  # fmt: skip
    assert figure.applies(view) is None
    (tmp_path / "out").mkdir()
    pngs = figure.draw(view, tmp_path / "out", dpi_scale=0.25)
    assert [p.name for p in pngs] == [
        f"permx_{kind}_paraview_{part}.png"
        for kind in ("ref", "post", "std_post") for part in ("3d", "layer2", "i3")
    ]  # fmt: skip
    assert all(p.is_file() and p.with_suffix(".pdf").is_file() for p in pngs)

    scene, arrays = _scene(tmp_path)
    # The cells active in the run and in the file: 60, less 3 and 1.
    assert arrays["ijk"].shape == (56, 3)
    assert arrays["corners"].shape == (56, 8, 3)
    shown = np.ravel_multi_index(tuple(arrays["ijk"].T), DIMS, order="F")
    np.testing.assert_array_equal(shown, np.arange(3, 59))
    truth = view.truth()
    assert truth is not None
    np.testing.assert_allclose(arrays["permx/ref"], np.exp(truth["permx"][3:59]))
    members = np.exp(view.iterate(4).state["permx"][3:59])
    np.testing.assert_allclose(arrays["permx/std_post"], members.std(axis=-1, ddof=1))
    # Centred (the viewers draw in single precision), z upwards: layer 1 above layer 2.
    assert np.abs(arrays["corners"]).max() <= 300
    z = arrays["corners"][:, :, 2].mean(axis=1)
    assert z[arrays["ijk"][:, 2] == 0].min() > z[arrays["ijk"][:, 2] == 1].max()

    ref3d, ref_layer, ref_section, post3d, *_, std3d, _, _ = scene["pictures"]
    # The truth, and the means on its scale, are logarithmic; the spread is linear.
    low, high = np.exp(truth["permx"][3:59]).min(), np.exp(truth["permx"][3:59]).max()
    np.testing.assert_allclose(ref3d["limits"], [low, high])
    assert ref3d["limits"] == post3d["limits"]
    assert ref3d["log"]
    assert post3d["log"]
    assert not std3d["log"]
    assert (ref_layer["axis"], ref_layer["at"]) == ("k", 1)
    assert (ref_section["axis"], ref_section["at"]) == ("i", 2)
    assert ref3d["outline"]
    assert not ref_layer["outline"]
    assert not ref_section["outline"]


@pytest.mark.parametrize("part", [0, 1, 2, 3])
def test_every_camera_shows_the_whole_of_its_cells(
    tmp_path: Path, stand_in: MakeViewers, part: int
) -> None:
    view = CellView(stand_in(DRAWS))
    figures.create("paraview", variables=["poro"], kinds=["ref"], layers=[1],
                   views=["3d", "layers", "sections"]
                   ).draw(view, tmp_path, dpi_scale=0.25)  # fmt: skip
    scene, arrays = _scene(tmp_path)
    picture = scene["pictures"][part]  # 3D, layer 1, and the middle sections i and j
    camera, (width, height) = picture["camera"], scene["size"]
    mask = paraview_scene.shown_cells(picture, arrays["ijk"])
    points = arrays["corners"][mask].reshape(-1, 3) * [1, 1, picture["z_scale"]]
    back = np.subtract(camera["position"], camera["focal"])
    back /= np.linalg.norm(back)
    right = np.cross(camera["up"], back)
    assert np.linalg.norm(right) == pytest.approx(1)
    across = (points - camera["focal"]) @ np.column_stack((right, camera["up"]))
    half = camera["half_height"] * np.array([width / height, 1])
    filled = np.abs(across).max(axis=0) / half
    assert filled.max() == pytest.approx(1 / 1.08, rel=1e-2)  # whole, and as large as fits
    np.testing.assert_allclose(across.min(axis=0), -across.max(axis=0), atol=1e-6)  # centred
    # From above north is up; a section across i is seen with north (y) to the right.
    if picture["axis"] == "k":
        np.testing.assert_allclose(right, [1, 0, 0], atol=1e-9)
    if picture["axis"] == "i":
        np.testing.assert_allclose(right, [0, 1, 0], atol=1e-9)
        np.testing.assert_allclose(camera["up"], [0, 0, 1], atol=1e-9)


def test_the_picture_is_cropped_and_gets_a_colour_bar(
    tmp_path: Path, stand_in: MakeViewers
) -> None:
    view = CellView(stand_in(DRAWS))
    png, = figures.create("paraview", variables=["poro"], kinds=["ref"],
                          views=["3d"]).draw(view, tmp_path, dpi_scale=0.5)  # fmt: skip
    pixels = np.asarray(Image.open(png).convert("RGB")).astype(int)
    block = np.argwhere(np.abs(pixels - [200, 30, 30]).max(axis=2) < 8)
    (_, left), (_, right) = block.min(axis=0), block.max(axis=0)
    assert (right - left) / pixels.shape[1] > 0.7  # half of the viewer's picture was margin
    beyond = pixels[:, right + 1 :].reshape(-1, 3)
    for jet in ([0, 0, 255], [255, 0, 0]):  # the colour bar's blue and red
        assert (np.abs(beyond - jet).max(axis=1) < 12).any()


# ------------------------------------------------------------------- what is refused


def test_a_missing_viewer_or_grid_is_a_reason_not_an_error(
    tmp_path: Path, stand_in: MakeViewers
) -> None:
    absent = dataclasses.replace(stand_in(DRAWS), pvbatch="no-pvbatch")
    view = CellView(absent)
    assert "neither ParaView" in str(figures.create("paraview").applies(view))
    assert "no-resinsight is not installed" in str(figures.create("resinsight").applies(view))
    view = CellView(stand_in(DRAWS))
    view.missing = "the run has no grid file"
    assert figures.create("paraview").applies(view) == "the run has no grid file"
    # A view written before these figures (another package's) is refused, not an error.
    assert figures.create("paraview").applies(FakeView()) == (
        "this run's view gives no cell geometry"
    )
    for figure in ("paraview", "resinsight"):
        assert plot_facts(FakeView())["figures"][figure]["applies"]


@pytest.mark.parametrize(
    ("options", "said"),
    [
        ({"views": ["4d"]}, "unknown views"),
        ({"views": "3d"}, "must be a list"),
        ({"kinds": []}, "must be a list"),
        ({"layers": [0]}, "1-based"),
        ({"sections": ["k=1"]}, "i=N or j=N"),
        ({"z_scale": 0}, "z_scale"),
        ({"elevation": 91}, "elevation"),
        ({"azimuth": float("nan")}, "azimuth"),
        ({"font_size": 0}, "font_size"),
        ({"edges": "false"}, "true or false"),
        ({"prefix": "../x"}, "prefix"),
        # A program is never a figure's option: no request may name one.
        ({"pvbatch": "/bin/sh"}, "pvbatch"),
        ({"program": "/bin/sh"}, "program"),
    ],
)
@pytest.mark.parametrize("figure", ["paraview", "resinsight"])
def test_bad_options_are_refused(figure: str, options: dict[str, Any], said: str) -> None:
    assert said in str(check_request(FigureRequest(figure, options)))


@pytest.mark.parametrize(
    ("options", "said"),
    [
        ({"views": ["layers"], "layers": [3]}, "has 2 cells along k"),
        ({"views": ["sections"], "sections": ["i=7"]}, "has 6 cells along i"),
        ({"log": ["permx"], "exponentiate": []}, "logarithmic"),
    ],
)
def test_what_the_grid_lacks_is_said(
    tmp_path: Path, stand_in: MakeViewers, options: dict[str, Any], said: str
) -> None:
    view = CellView(stand_in(DRAWS))
    view.run._state[4]["permx"][:] -= 10
    view.run._truth["permx"] -= 10
    with pytest.raises(ValueError, match=said):
        figures.create("paraview", variables=["permx"], **options).draw(view, tmp_path)


def test_a_missing_kind_is_said(tmp_path: Path, stand_in: MakeViewers) -> None:
    view = CellView(stand_in(DRAWS))
    view.run._has_truth = False
    with pytest.raises(ValueError, match="'ref' needs a true model"):
        figures.create("paraview", variables=["poro"], kinds=["ref"]).draw(view, tmp_path)
    view.run._state[4] = {k: v[:, :1] for k, v in view.run._state[4].items()}  # one member
    with pytest.raises(ValueError, match="a spread two members or more"):
        figures.create("paraview", variables=["poro"], kinds=["std_post"]).draw(view, tmp_path)
    pngs = figures.create("paraview", variables=["poro"], views=["3d"]).draw(
        view, tmp_path, dpi_scale=0.2
    )
    assert [p.name for p in pngs] == ["poro_prior_paraview_3d.png", "poro_post_paraview_3d.png"]


def test_resinsights_camera_shows_the_grey_cells_too(
    tmp_path: Path, stand_in: MakeViewers, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It draws every active cell of the file, also a side the variable has no value for."""
    scenes: list[dict[str, Any]] = []

    def keep(self: Any, command: Any, scene: dict[str, Any], *rest: Any) -> None:  # noqa: ANN401
        scenes.append(scene)
        for picture in scene["pictures"]:
            Image.new("RGB", (40, 30), "red").save(picture["file"])

    monkeypatch.setattr(viewer_figures._GridScene, "_start", keep)
    view = CellView(stand_in(DRAWS))
    i = np.unravel_index(np.arange(60), DIMS, order="F")[0]
    view.run.actnum = i < 4  # none in the two eastern columns
    for name in ("resinsight", "paraview"):
        figures.create(name, variables=["poro"], kinds=["ref"], views=["layers", "sections"],
                       layers=[1], sections=["i=6", "j=2"]).draw(view, tmp_path)  # fmt: skip
    whole, valued = scenes
    # Layer 1 is 600 m by 250 m: the camera fits all of it, or the 400 m with values.
    ratio = viewer_figures.SIZE[1] / viewer_figures.SIZE[0]
    assert whole["pictures"][0]["camera"]["half_height"] == pytest.approx(300 * ratio * 1.08)
    assert valued["pictures"][0]["camera"]["half_height"] == pytest.approx(200 * ratio * 1.08)
    assert whole["middle"][0] == pytest.approx(ORIGIN[0] + 300)
    assert whole["shift"] == pytest.approx([0, 0, 0])
    # A section without any value is left out, not drawn grey.
    assert [p["axis"] for p in whole["pictures"]] == ["k", "j"]


@pytest.mark.parametrize("lean", [-0.005, 0.0, 0.005])
def test_a_section_is_always_seen_from_the_same_side(lean: float) -> None:
    y = np.linspace(0, 1000, 20)
    column = np.column_stack((lean * y, y, np.zeros(20)))  # north-south, a little turned
    assert viewer_figures._across(column)[0] > 0.99  # from the east
    row = column[:, [1, 0, 2]]
    assert viewer_figures._across(row)[1] < -0.99  # from the south
    camera = {"position": viewer_figures._across(row).tolist(), "focal": [0, 0, 0]}
    assert viewer_figures._seen_from(camera) == "south"


# ----------------------------------------------------------------- the viewer's process


def test_a_failed_viewer_is_skipped_with_its_words(tmp_path: Path, stand_in: MakeViewers) -> None:
    code = "import sys, os; print('no OpenGL in', os.getcwd()); sys.exit(3)"
    result = draw(tmp_path / "run", [FigureRequest("paraview", {"kinds": ["ref"]})],
                  output_dir=tmp_path / "out", view=CellView(stand_in(code)))  # fmt: skip
    reason = result.drawn[0].skipped
    assert reason is not None
    assert "code 3" in reason
    assert "no OpenGL in apex_viewer_" in reason
    assert not result.files


@pytest.mark.parametrize(
    ("printed", "shown"),
    [
        ('File "/srv/data/env/lib/numpy/core.py", line 3', 'File "core.py", line 3'),
        ("cannot open /opt/some/where/x.so: gone", "cannot open x.so: gone"),
        ("in:/srv/a/b", "in:b"),
        ("see https://www.paraview.org/a/b and 3/4 of it", "see https://www.paraview.org/a/b and"),
        ("file:///srv/x/y.py", "y.py"),
        ("//srv/x/y.py and /srv/b//opt/z", "y.py and z"),
        ("-I/srv/x/inc/a.h", "a.h"),
        ("\x1b[31m/srv/v/q.so\x1b[0m", ": q.so"),
        ("open '/srv/a b/secret/x.py'", "open 'x.py'"),
        (f"cannot chdir /srv/{getpass.getuser()}", "cannot chdir <user>"),
        (f"in {Path.home()}/deep/er/x.py", "in x.py"),
        ("10 kg/m3", "10 kg/m3"),
    ],
)
def test_a_reason_holds_no_folder_of_the_server(
    tmp_path: Path, stand_in: MakeViewers, printed: str, shown: str
) -> None:
    viewers = stand_in(f"print({printed!r}); raise SystemExit(3)")
    with pytest.raises(ValueError, match="code 3") as caught:
        run_limited([viewers.pvbatch], tmp_path, viewers)
    assert shown in str(caught.value)
    assert "/srv" not in str(caught.value)
    assert "/opt" not in str(caught.value)


def test_a_full_disk_is_said_without_the_folder(
    tmp_path: Path, stand_in: MakeViewers, monkeypatch: pytest.MonkeyPatch
) -> None:
    def full(path: Path, **arrays: object) -> None:
        raise OSError(28, "No space left on device", str(path))

    monkeypatch.setattr(np, "savez", full)
    with pytest.raises(ValueError, match=r"^No space left on device: arrays\.npz$"):
        figures.create("paraview", variables=["poro"]).draw(CellView(stand_in(DRAWS)), tmp_path)


def test_a_picture_that_cannot_be_composed_leaves_no_files(
    tmp_path: Path, stand_in: MakeViewers, monkeypatch: pytest.MonkeyPatch
) -> None:
    compose, calls = viewer_figures._GridScene._compose, []

    def second_fails(self: Any, *args: Any) -> Path:  # noqa: ANN401
        calls.append(1)
        if len(calls) == 2:
            raise ValueError("no room")
        return compose(self, *args)

    monkeypatch.setattr(viewer_figures._GridScene, "_compose", second_fails)
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(ValueError, match="no room"):
        figures.create("paraview", variables=["poro"]).draw(
            CellView(stand_in(DRAWS)), out, dpi_scale=0.2
        )
    assert len(calls) == 2
    assert not list(out.iterdir())


def test_a_large_exit_code_is_not_a_signal(tmp_path: Path, stand_in: MakeViewers) -> None:
    viewers = stand_in("raise SystemExit(255)")
    with pytest.raises(ValueError, match="code 255"):
        run_limited([viewers.pvbatch], tmp_path, viewers)


def test_a_viewer_killed_by_a_signal_says_so(tmp_path: Path, stand_in: MakeViewers) -> None:
    viewers = stand_in("import os; os.kill(os.getpid(), 9)")
    with pytest.raises(ValueError, match="signal 9"):
        run_limited([viewers.pvbatch], tmp_path, viewers)


def test_a_later_variables_failure_leaves_no_files(tmp_path: Path, stand_in: MakeViewers) -> None:
    code = DRAWS + "\nif len(list(Path(KEEP).parent.glob('again'))): raise SystemExit(2)\n"
    code += "open(str(Path(KEEP).parent / 'again'), 'w').close()\n"
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(ValueError, match="code 2"):
        figures.create("paraview", variables=["poro", "permx"], kinds=["ref"], views=["3d"]).draw(
            CellView(stand_in(code)), out, dpi_scale=0.2
        )
    assert not list(out.iterdir())


def test_a_viewer_that_leaves_pictures_out_is_an_error(
    tmp_path: Path, stand_in: MakeViewers
) -> None:
    with pytest.raises(ValueError, match="without 1 of its pictures"):
        figures.create("paraview", variables=["poro"], kinds=["ref"], views=["3d"]).draw(
            CellView(stand_in("pass")), tmp_path
        )


def _gone(pid: int) -> bool:
    """Whether the process ends within some seconds (a zombie counts as ended)."""
    if not Path("/proc/self/stat").is_file():
        pytest.skip("needs /proc to see whether a process has ended")
    for _ in range(100):
        try:
            state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
        except OSError:
            return True
        if state == "Z":
            return True
        time.sleep(0.1)
    return False


def test_a_slow_viewer_is_killed_with_what_it_started(
    tmp_path: Path, stand_in: MakeViewers
) -> None:
    code = ("import subprocess, time; p = subprocess.Popen(['sleep', '600']); "
            "open(KEEP, 'w').write(str(p.pid)); time.sleep(600)")  # fmt: skip
    viewers = dataclasses.replace(stand_in(code), timeout_s=8.0)
    with pytest.raises(ValueError, match="stopped after 8 s"):
        run_limited([viewers.pvbatch], tmp_path, viewers)
    assert _gone(int((tmp_path / "scene").read_text()))


def test_a_killed_drawing_leaves_no_viewer(tmp_path: Path, stand_in: MakeViewers) -> None:
    """SIGKILL (as the kernel's, out of memory) gives the drawing no chance to stop it."""
    code = (
        "import json, os, subprocess, time; p = subprocess.Popen(['sleep', '600']); "
        "json.dump([os.getpid(), p.pid], open(KEEP + '.new', 'w')); "
        "os.replace(KEEP + '.new', KEEP); time.sleep(600)"
    )
    viewers = stand_in(code)
    drawer = subprocess.Popen(
        [sys.executable, "-c",
         "import sys; from pathlib import Path; from apex.core.figures import Viewers; "
         "from apex.reporting.figures.viewers import run_limited; "
         "run_limited([sys.argv[1]], Path(sys.argv[2]), Viewers(cores=1))",
         viewers.pvbatch, str(tmp_path)]
    )  # fmt: skip
    try:
        deadline = time.monotonic() + 60
        while not (tmp_path / "scene").is_file():
            assert time.monotonic() < deadline
            time.sleep(0.1)
    finally:
        drawer.kill()
        drawer.wait()
    assert all(_gone(pid) for pid in json.loads((tmp_path / "scene").read_text()))


#: A viewer that starts a program as a desktop service is: in a session of its own, by a
#: parent that ends (as D-Bus starts its bus), and that shrugs off a polite stop.
_LEAVES = """#!{python}
import os, signal, sys, time
if os.fork() == 0:
    os.setsid()
    if os.fork() == 0:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        open({file!r}, "w").write(str(os.getpid()))
        time.sleep(120)
    os._exit(0)
os.wait()
while not os.path.exists({file!r}) or not open({file!r}).read():
    time.sleep(0.01)
{then}
"""


@pytest.mark.skipif(sys.platform != "linux", reason="a process that left is found on Linux only")
@pytest.mark.parametrize("how", ["ends well", "takes too long", "ignores the stop", "is killed"])
def test_nothing_a_viewer_started_is_left(tmp_path: Path, how: str) -> None:
    """ResInsight's desktop services stayed behind: they leave the viewer's process group."""
    file, viewer = tmp_path / "pid", tmp_path / "viewer"
    then = {
        "ends well": "",
        "ignores the stop": "signal.signal(15, signal.SIG_IGN)\ntime.sleep(120)",
    }
    viewer.write_text(_LEAVES.format(python=sys.executable, file=str(file),
                                     then=then.get(how, "time.sleep(120)")))  # fmt: skip
    viewer.chmod(0o755)
    if how == "ends well":
        run_limited([str(viewer)], tmp_path, Viewers(cores=1))
    elif how == "is killed":
        drawing = subprocess.Popen(
            [sys.executable, "-c",
             "import sys; from pathlib import Path; from apex.core.figures import Viewers; "
             "from apex.reporting.figures.viewers import run_limited; "
             "run_limited([sys.argv[1]], Path(sys.argv[2]), Viewers(cores=1))",
             str(viewer), str(tmp_path)],
        )  # fmt: skip
        try:
            deadline = time.monotonic() + 60
            while not (file.is_file() and file.read_text()):
                assert drawing.poll() is None
                assert time.monotonic() < deadline
                time.sleep(0.05)
        finally:
            drawing.kill()
            drawing.wait()
    else:
        with pytest.raises(ValueError, match="stopped after"):
            run_limited([str(viewer)], tmp_path, Viewers(cores=1, timeout_s=10.0))
    assert _gone(int(file.read_text()))


@pytest.mark.skipif(sys.platform != "linux", reason="a process that left is found on Linux only")
def test_a_process_that_keeps_moving_is_ended(tmp_path: Path) -> None:
    """One look at ``/proc`` misses a process that forks and ends during it (the review)."""
    file, viewer = tmp_path / "pid", tmp_path / "viewer"
    # Hands over to a child every 5 ms, for 20 s, in a session of its own.
    viewer.write_text(f"""#!{sys.executable}
import os, signal, time
if os.fork() == 0:
    os.setsid()
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    end = time.monotonic() + 20
    while time.monotonic() < end:
        with open({str(file)!r}, "w") as out:
            out.write(str(os.getpid()))
        time.sleep(0.005)
        if os.fork():
            os._exit(0)
    os._exit(0)
time.sleep(0.5)
""")
    viewer.chmod(0o755)
    run_limited([str(viewer)], tmp_path, Viewers(cores=1))
    before = file.read_text()
    time.sleep(0.5)
    assert file.read_text() == before


def test_a_viewer_reaches_no_desktop_services(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without a session bus in its environment, ResInsight started one, and it stayed."""
    monkeypatch.setenv("DBUS_SESSION_BUS_ADDRESS", "unix:path=/run/user/1/bus")
    viewer = tmp_path / "viewer"
    viewer.write_text(f"#!/bin/sh\nenv > {tmp_path}/seen\n")
    viewer.chmod(0o755)
    run_limited([str(viewer)], tmp_path, Viewers(cores=1))
    seen = (tmp_path / "seen").read_text().splitlines()
    assert "DBUS_SESSION_BUS_ADDRESS=disabled:" in seen
    assert "NO_AT_BRIDGE=1" in seen


def _starting(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, does: str, limit: float) -> str:
    """Start a stand-in for ResInsight and return why it did not answer."""
    monkeypatch.setitem(sys.modules, "rips", SimpleNamespace(Instance=int))
    program = tmp_path / "ResInsight"
    program.write_text(f"#!/bin/sh\n{does}\n")
    program.chmod(0o755)
    start = resinsight_scene.resinsight(str(program), tmp_path, dict(os.environ), limit)
    with pytest.raises(SystemExit) as ended, start:
        pass
    return str(ended.value)


def test_a_slow_start_is_not_blamed_on_the_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On a busy disk the right build was called one without a Python server."""
    slow = _starting(tmp_path, monkeypatch, "exec sleep 60", 0.5)
    assert "did not answer within 0.5 s" in slow
    assert "viewer_timeout_s" in slow
    assert slow.index("busy") < slow.index("build")  # the likelier cause first


def test_a_build_without_the_server_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ended = _starting(tmp_path, monkeypatch, "exit 0", 30.0)
    assert "use a build that has it" in ended


def test_the_folder_of_a_killed_drawing_is_removed_later(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    old, new, other = (tmp_path / n for n in ("apex_viewer_old", "apex_viewer_new", "other"))
    for folder in (old, new, other):
        folder.mkdir()
    for folder in (old, other):
        os.utime(folder, (0, 0))
    viewer_figures._remove_stale(tmp_path, "apex_viewer_")
    assert not old.exists()
    assert new.is_dir()
    assert other.is_dir()


@pytest.mark.skipif(sys.platform != "linux", reason="the limits are Linux's")
def test_the_viewer_runs_within_its_limits(
    tmp_path: Path, stand_in: MakeViewers, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DISPLAY", ":0")
    code = (
        "import json, os, resource; json.dump([len(os.sched_getaffinity(0)), "
        "resource.getrlimit(resource.RLIMIT_DATA)[0], dict(os.environ)], open(KEEP, 'w'))"
    )
    viewers = dataclasses.replace(stand_in(code), memory_gb=2.0)
    run_limited([viewers.pvbatch], tmp_path, viewers)
    cores, memory, environment = json.loads((tmp_path / "scene").read_text())
    assert cores == 1
    assert memory == 2 * 1024**3
    assert "DISPLAY" not in environment
    assert environment["LP_NUM_THREADS"] == "1"
    greedy = dataclasses.replace(stand_in("x = bytearray(3 * 1024**3)"), memory_gb=1.0)
    with pytest.raises(ValueError, match="MemoryError"):
        run_limited([greedy.pvbatch], tmp_path, greedy)


def test_the_temporary_folder_is_removed(
    tmp_path: Path, stand_in: MakeViewers, monkeypatch: pytest.MonkeyPatch
) -> None:
    import tempfile

    folder = tmp_path / "tmp"
    folder.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(folder))
    for code in (DRAWS, "raise SystemExit(1)"):
        draw(tmp_path / "run", [FigureRequest("paraview", {"variables": ["poro"]})],
             output_dir=tmp_path / "out", view=CellView(stand_in(code)), dpi_scale=0.2)  # fmt: skip
    assert not os.listdir(folder)


# ------------------------------------------------------------------------- the settings


def test_the_settings_name_the_programs() -> None:
    settings = PlotterSection(pvbatch="/opt/pv/bin/pvbatch", viewer_cores=2, viewer_memory_gb=3)
    viewers = settings.viewers()
    assert (viewers.pvbatch, viewers.cores, viewers.memory_gb) == ("/opt/pv/bin/pvbatch", 2, 3)
    assert PlotterSection().viewers() == Viewers()


@pytest.mark.parametrize(
    ("request_", "expected"),
    [
        ("plot the permeability in ResInsight", {"resinsight": {}}),
        ("3D view in resinsight", {"resinsight": {"views": ["3d"]}}),
        ("layer maps with ParaView", {"paraview": {"views": ["layers"]}}),
        ("a 3d picture and cross-sections", {"paraview": {"views": ["3d", "sections"]}}),
        ("paraview and resinsight", {"paraview": {}, "resinsight": {}}),
        ("the layer maps", {"field_layers": {}}),
    ],
)
def test_the_rules_know_the_viewers(
    monkeypatch: pytest.MonkeyPatch, stand_in: MakeViewers, request_: str,
    expected: dict[str, Any],
) -> None:  # fmt: skip
    kind = type(figures.create("resinsight"))
    monkeypatch.setattr(kind, "_missing_program", lambda self, viewers: None)
    plan = rules(request_, CellView(stand_in(DRAWS)))
    assert {c.figure: c.options for c in plan.figures} == expected


def test_3d_is_drawn_by_the_viewer_that_is_there(
    monkeypatch: pytest.MonkeyPatch, stand_in: MakeViewers
) -> None:
    monkeypatch.setattr(type(figures.create("resinsight")), "_missing_program",
                        lambda self, viewers: None)  # fmt: skip
    view = CellView(dataclasses.replace(stand_in(DRAWS), pvbatch="no-pvbatch"))
    plan = rules("a 3D view of the permeability", view)
    assert [(c.figure, c.options, c.subdir) for c in plan.figures] == [
        ("resinsight", {"views": ["3d"]}, "resinsight")
    ]
    # Asked for by name, the missing one is said.
    assert "neither ParaView" in rules("a 3D view in ParaView", view).reason


def test_the_rules_fall_back_when_the_viewer_is_missing(stand_in: MakeViewers) -> None:
    plan = rules("the layer maps in resinsight", CellView(stand_in(DRAWS)))
    assert [c.figure for c in plan.figures] == ["field_layers"]
    assert "no-resinsight is not installed" in plan.reason


# ----------------------------------------------------------- the scripts' own reckoning


def test_colours_follow_the_limits() -> None:
    linear = {"limits": [0.0, 10.0], "log": False}
    np.testing.assert_allclose(
        paraview_scene.colour_values(linear, np.array([-1.0, 5.0, 20.0])), [0, 0.5, 1]
    )
    log = {"limits": [1.0, 100.0], "log": True}
    np.testing.assert_allclose(paraview_scene.colour_values(log, np.array([1.0, 10.0])), [0, 0.5])


PROJECT = """<ResInsightProject><ReservoirView>
<OverlayInfoConfig><RimOverlay><Active>True </Active></RimOverlay></OverlayInfoConfig>
<RangeFilters><CellFilterCollection><CellFilters/></CellFilterCollection></RangeFilters>
<GridCellResult><ResultSlot><ResultVariable>P0</ResultVariable><ResultVarLegendDefinitionList>
<Legend><ShowLegend>True </ShowLegend><ColorLegend>x</ColorLegend>
<MappingMode>LinearContinuous</MappingMode><RangeType>AUTOMATIC_ALLTIMESTEPS</RangeType>
<UserDefinedMax>1</UserDefinedMax><UserDefinedMin>0</UserDefinedMin>
<ResultVariableUsage>None</ResultVariableUsage></Legend>
</ResultVarLegendDefinitionList></ResultSlot></GridCellResult>
</ReservoirView></ResInsightProject>"""


def test_resinsights_project_gets_the_layer_and_the_scale() -> None:
    project = ET.ElementTree(ET.fromstring(PROJECT))
    pictures = {"P0": {"axis": "k", "at": 1, "limits": [0.1, 100.0], "log": True}}
    resinsight_scene.edit(project, pictures, [6, 5, 2])
    one = project.find(".//CellRangeFilter")
    assert one is not None
    fields = {e.tag: e.text for e in one}
    assert (fields["StartIndexK"], fields["CellCountK"]) == ("2", "1")
    assert (fields["StartIndexI"], fields["CellCountI"]) == ("1", "6")
    legend = project.findall(".//Legend")[1]  # the property's own, beside the default one
    assert legend.findtext("ResultVariableUsage") == "P0"
    assert legend.findtext("MappingMode") == "Log10Continuous"
    resinsight_scene.check(project, pictures, [6, 5, 2])
    # A version that drops a setting is an error, not a wrong picture.
    mode = legend.find("MappingMode")
    assert mode is not None
    mode.text = "LinearContinuous"
    with pytest.raises(SystemExit, match="did not keep MappingMode"):
        resinsight_scene.check(project, pictures, [6, 5, 2])
    bare = ET.ElementTree(ET.fromstring(PROJECT.replace("ResultVarLegendDefinitionList", "New")))
    with pytest.raises(SystemExit, match="no colour legends where expected"):
        resinsight_scene.edit(bare, pictures, [6, 5, 2])


def test_resinsights_camera_looks_at_the_shifted_middle() -> None:
    camera = {"focal": [0.0, 0.0, 5.0], "position": [0.0, 0.0, 100.0], "up": [0.0, 1.0, 0.0],
              "half_height": 10.0, "depth": 2.0}  # fmt: skip
    matrix = np.reshape(resinsight_scene.camera_matrix(camera, np.array([1.0, 2.0, 3.0]), 1.5),
                        (4, 4))  # fmt: skip
    seen = matrix @ [1.0, 2.0, 8.0, 1.0]
    np.testing.assert_allclose(seen, [0, 0, -(15 / np.tan(np.radians(20)) + 2), 1], atol=1e-12)


def test_a_shifted_picture_is_refused() -> None:
    pixels = np.ones((100, 200, 4))
    pixels[40:60, 20:180, :3] = 0.5
    resinsight_scene.check_centred(pixels, {"axis": "k"})
    pixels[40:60, 180:200, :3] = 0.5  # cut off at the right
    with pytest.raises(SystemExit, match="places the grid elsewhere"):
        resinsight_scene.check_centred(pixels, {"axis": "k"})
    with pytest.raises(SystemExit, match="empty"):
        resinsight_scene.check_centred(np.ones((10, 10, 4)), {"axis": None})


# ------------------------------------------------------- what may be missing or go wrong


def test_an_unreadable_grid_file_is_a_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Python 3.12's ``is_file`` raises ``PermissionError``: every plot of the run failed."""
    from apex.storage.egrid import EgridGeometry

    def refused(self: Path, **_: object) -> bool:
        raise PermissionError(13, "Permission denied", str(self))

    monkeypatch.setattr(Path, "is_file", refused)
    with pytest.raises(GridGeometryError) as caught:
        EgridGeometry(tmp_path / "CASE.EGRID")
    assert "CASE.EGRID" in str(caught.value)
    assert "Permission denied" in str(caught.value)
    assert str(tmp_path) not in str(caught.value)


@pytest.mark.parametrize("home", ["/", None])
def test_a_reason_is_masked_without_a_usable_home(
    monkeypatch: pytest.MonkeyPatch, home: str | None
) -> None:
    def at_home() -> Path:
        if home is None:
            raise RuntimeError("Could not determine home directory.")
        return Path(home)

    monkeypatch.setattr(Path, "home", at_home)
    assert viewer_figures._masked("in /srv/data/env/x.py") == "in x.py"


def test_a_quoted_path_at_home_with_a_space_is_masked(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Path, "home", lambda: Path("/home/u"))
    assert viewer_figures._masked("open '/home/u/My Project/secret/x.py'") == "open 'x.py'"


def test_a_reason_does_not_name_the_machine(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("socket.gethostname", lambda: "node-17.example.org")
    assert viewer_figures._masked("node-17.example.org: no GPU on node-17") == (
        "<host>: no GPU on <host>"
    )


@pytest.mark.parametrize("iteration", [0, 4])
def test_a_field_with_missing_values_is_refused_not_drawn_with_holes(
    tmp_path: Path, stand_in: MakeViewers, iteration: int
) -> None:
    """A NaN in the prior took the cell out of every picture; one in the posterior was drawn."""
    view = CellView(stand_in(DRAWS))
    view.run._state[iteration]["poro"][20, 0] = np.nan
    with pytest.raises(ValueError, match="not numbers"):
        figures.create("paraview", variables=["poro"], kinds=["ref", "prior", "post"]).draw(
            view, tmp_path, dpi_scale=0.2
        )


def test_pictures_of_other_options_have_other_names(tmp_path: Path, stand_in: MakeViewers) -> None:
    view = CellView(stand_in(DRAWS))
    options: list[dict[str, Any]] = [
        {}, {"azimuth": 45.0}, {"elevation": 60.0}, {"z_scale": 5.0}, {"log": ["poro"]},
        {"exponentiate": ["poro"]}, {"edges": True}, {"font_size": 20.0},
    ]  # fmt: skip
    names = [
        figures.create("paraview", variables=["poro"], kinds=["ref"], views=["3d"], **chosen)
        .draw(view, tmp_path, dpi_scale=0.2)[0].name
        for chosen in options
    ]  # fmt: skip
    assert names[0] == "poro_ref_paraview_3d.png"
    assert len(set(names)) == len(options)


@pytest.mark.parametrize("error", [ValueError("no room"), KeyboardInterrupt(), MemoryError()])
def test_a_failing_redraw_keeps_the_pictures_there_were(
    tmp_path: Path, stand_in: MakeViewers, monkeypatch: pytest.MonkeyPatch, error: BaseException
) -> None:
    view = CellView(stand_in(DRAWS))
    figure = figures.create("paraview", variables=["poro"], kinds=["ref"])
    out = tmp_path / "out"
    out.mkdir()
    figure.draw(view, out, dpi_scale=0.2)
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    compose, calls = viewer_figures._GridScene._compose, []

    def second_fails(self: Any, *args: Any) -> Path:  # noqa: ANN401
        calls.append(1)
        if len(calls) == 2:
            raise error
        return compose(self, *args)

    monkeypatch.setattr(viewer_figures._GridScene, "_compose", second_fails)
    with pytest.raises(type(error)):
        figure.draw(view, out, dpi_scale=0.3)
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before


def test_a_blank_picture_is_an_error(tmp_path: Path, stand_in: MakeViewers) -> None:
    view = CellView(stand_in(DRAWS.replace("(200, 30, 30)", "255")))
    with pytest.raises(ValueError, match="empty picture"):
        figures.create("paraview", variables=["poro"], kinds=["ref"]).draw(view, tmp_path)


def test_the_viewer_gets_no_secrets_and_no_python_paths(
    tmp_path: Path, stand_in: MakeViewers, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("ANTHROPIC_API_KEY", "MY_TOKEN", "PYTHONPATH", "PYTHONHOME_X", "APEX_HOME"):
        monkeypatch.setenv(name, "/secret")
    monkeypatch.setenv("LC_ALL", "C.UTF-8")
    viewers = stand_in("import json, os; json.dump(dict(os.environ), open(KEEP, 'w'))")
    run_limited([viewers.pvbatch], tmp_path, viewers)
    environment = json.loads((tmp_path / "scene").read_text())
    assert "/secret" not in environment.values()
    assert environment["LC_ALL"] == "C.UTF-8"
    assert environment["PATH"] == os.environ["PATH"]


def test_unfinished_pictures_are_not_listed(tmp_path: Path) -> None:
    (tmp_path / "models").mkdir()
    (tmp_path / ".apex_drawing_x").mkdir()
    for name in ("models/b.png", "a.png", "a.pdf", ".apex_drawing_x/c.png"):
        (tmp_path / name).write_text("")
    assert pictures(tmp_path) == [tmp_path / "a.png", tmp_path / "models" / "b.png"]
    assert pictures(tmp_path / "gone") == []


def test_a_viewer_can_be_switched_off(stand_in: MakeViewers) -> None:
    """An empty name: the program is not looked for, also where it is installed."""
    settings = PlotterSection(resinsight="", pvbatch="", pyvista_python="")
    view = CellView(settings.viewers())
    assert "switched off" in str(figures.create("resinsight").applies(view))
    assert "switched off" in str(figures.create("paraview").applies(view))


def test_pyvista_draws_when_pvbatch_is_switched_off(
    tmp_path: Path, stand_in: MakeViewers, monkeypatch: pytest.MonkeyPatch
) -> None:
    commands: list[list[str]] = []
    monkeypatch.setattr(viewer_figures, "run_limited", lambda c, *_: commands.append(list(c)))
    monkeypatch.setattr(viewer_figures, "_has_module", lambda python, module: True)
    installed = stand_in(DRAWS)
    for viewers in (installed, dataclasses.replace(installed, pvbatch="", pyvista_python=None)):
        figure = figures.create("paraview", variables=["poro"], kinds=["ref"], views=["3d"])
        assert figure.applies(CellView(viewers)) is None
        with pytest.raises(ValueError, match="without 1 of its pictures"):
            figure.draw(CellView(viewers), tmp_path)
    assert commands[0][0] == installed.pvbatch
    assert "--no-mpi" in commands[0]  # with MPI it listens on a port
    assert commands[1][0] == sys.executable


def test_a_module_only_apexs_own_path_has_is_not_there(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "only_here.py").write_text("")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    monkeypatch.syspath_prepend(str(tmp_path))
    assert not viewer_figures._has_module(None, "only_here")
    assert viewer_figures._has_module(None, "numpy")
    assert not viewer_figures._has_module("no-python", "numpy")


def test_a_prior_has_one_scale_whatever_is_drawn_beside_it(
    tmp_path: Path, stand_in: MakeViewers
) -> None:
    view = CellView(stand_in(DRAWS))
    view.run._has_truth = False
    limits = []
    for kinds in (["prior"], ["prior", "post"]):
        figures.create("paraview", variables=["poro"], kinds=kinds, views=["3d"]).draw(
            view, tmp_path, dpi_scale=0.2
        )
        limits.append(_scene(tmp_path)[0]["pictures"][0]["limits"])
    assert limits[0] == limits[1]


def test_a_host_named_by_a_number_leaves_numbers_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("socket.gethostname", lambda: "10.example.org")
    assert viewer_figures._masked("10 cells on 10.example.org") == "10 cells on <host>"


def _cells(n: tuple[int, int, int], step: float = 0.0) -> tuple[Any, Any]:
    """Return corners and (i, j, k) of a box of unit cells, each column ``step`` higher."""
    ijk = np.stack(np.meshgrid(*map(np.arange, n), indexing="ij"), -1).reshape(-1, 3)
    corner = np.array([[a, b, c] for c in (0, -1) for b in (0, 1) for a in (0, 1)], float)
    corners = (ijk * [1, 1, -1])[:, None] + corner
    corners[..., 2] += step * ijk[:, :1]
    return corners, ijk


def _length(lines: NDArray[np.float64]) -> float:
    return float(np.linalg.norm(lines[:, 1] - lines[:, 0], axis=1).sum())


def test_the_outline_is_the_box() -> None:
    corners, ijk = _cells((4, 5, 3))
    assert _length(paraview_scene.outline(corners, ijk)) == pytest.approx(4 * (4 + 5 + 3))
    # A step between all columns, as in a dipping grid of flat cells, adds no line.
    corners, ijk = _cells((4, 5, 3), step=0.1)
    assert _length(paraview_scene.outline(corners, ijk)) == pytest.approx(4 * (4 + 5 + 3))
    # Nor does a layer without cells.
    corners, ijk = _cells((4, 5, 3))
    kept = ijk[:, 2] != 1
    lines = paraview_scene.outline(corners[kept], ijk[kept])
    assert _length(lines) == pytest.approx(4 * (4 + 5 + 2))


def test_the_outline_follows_a_missing_corner() -> None:
    corners, ijk = _cells((4, 5, 3))
    kept = ~((ijk[:, 0] == 3) & (ijk[:, 1] == 4))
    lines = paraview_scene.outline(corners[kept], ijk[kept])
    # As long round the top and the base, with six corners instead of four.
    assert _length(lines) == pytest.approx(4 * (4 + 5) + 6 * 3)


def test_no_viewer_shades_the_cells() -> None:
    """A shaded side would not have the colour bar's colour for its value.

    The opt-in tests compare the colours of the pictures themselves.
    """
    view = SimpleNamespace(update=lambda: None)
    picture = {"edges": False, "outline": True, "z_scale": 1.0, "spacing": 20.0}
    resinsight_scene._style(view, picture)
    assert view.disable_lighting is True
    assert view.mesh_mode == "FULL_MESH"  # shows the shape


@pytest.mark.parametrize(("n", "azimuth", "elevation", "drawn"), [
    ((40, 60, 3), -30, 35, True), ((40, 60, 50), -30, 35, False), ((400, 60, 3), -30, 35, False),
    # One side seen from its edge: its lines hide nothing.
    ((40, 60, 3), 0, 35, True), ((40, 60, 3), 90, 35, True), ((40, 60, 3), 3, 35, True),
    ((40, 60, 3), -30, 89.9, True), ((40, 60, 3), -30, 0, True),
    ((40, 60, 50), 0, 35, False),
])  # fmt: skip
def test_edges_that_would_hide_the_colours_are_not_drawn(
    n: tuple[int, int, int], azimuth: float, elevation: float, drawn: bool
) -> None:
    corners, ijk = _cells(n)
    corners = corners * [100.0, 100.0, 600.0 / n[2]]  # as the figures stretch a flat grid
    a, e = np.radians(azimuth), np.radians(elevation)
    towards = np.array([np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e)])
    camera = viewer_figures._camera(corners.reshape(-1, 3), towards, np.array([0.0, 0.0, 1.0]))
    spacing = viewer_figures._spacing(corners, ijk, camera, 1200)
    picture = {"edges": False, "outline": True, "spacing": spacing}
    assert resinsight_scene.draws_edges(picture) is drawn, spacing
    assert resinsight_scene.draws_edges({**picture, "edges": True})
    assert not resinsight_scene.draws_edges({**picture, "outline": False})
    # A smaller picture has its lines closer together.
    assert viewer_figures._spacing(corners, ijk, camera, 600) == pytest.approx(spacing / 2)
