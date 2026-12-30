"""Draw a scene with ResInsight on a screen of its own: ``resinsight_scene.py SCENE.json``.

ResInsight draws only with a graphical interface, so it runs on Xvfb, with an access cookie
(other users of the machine cannot look at it) and preferences of its own. It is driven
through ``rips``, its Python client.

``rips`` cannot set a layer filter, a logarithmic colour scale or colour limits. They are
written into the project ResInsight saved, which it then opens again. The project it holds
afterwards is read back and compared, so a version that ignores or renames a setting is
an error, never a wrong picture.
"""

import contextlib
import copy
import importlib
import json
import os
import secrets
import struct
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

#: Views opened at once: each holds its own drawing of the grid.
_VIEWS = 8
#: ResInsight's perspective: half its vertical angle of view (degrees).
_HALF_ANGLE = 20.0
#: Pixels drawn beyond the picture on each side.
_BORDER = 160
#: The cells' edges show the shape in 3D if they are this far apart (pixels).
_EDGE_PIXELS = 8
#: Colours of the legend: ResInsight interpolates between them.
_COLOURS = 33
_LEGENDS = "GridCellResult/ResultSlot/ResultVarLegendDefinitionList"


@contextlib.contextmanager
def screen(xvfb: str, work: Path, size: list[int]) -> Iterator[dict[str, str]]:
    """Run Xvfb on a free display and yield the environment that reaches it."""
    cookie = work / "Xauthority"
    name, value = b"MIT-MAGIC-COOKIE-1", secrets.token_bytes(16)
    # One entry for any host and display: family, address, display, name, value.
    fields = b"".join(struct.pack(">H", len(f)) + f for f in (b"", b"", name, value))
    cookie.touch(mode=0o600)
    cookie.write_bytes(struct.pack(">H", 0xFFFF) + fields)
    read, write = os.pipe()
    width, height = max(size[0], 1920), max(size[1], 1200)
    server = subprocess.Popen([xvfb, "-displayfd", str(write),
                     "-screen", "0", f"{width}x{height}x24",
                     "-nolisten", "tcp", "-auth", str(cookie)], pass_fds=(write,),
                    stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL)  # fmt: skip
    os.close(write)
    try:
        with os.fdopen(read) as pipe:
            number = pipe.readline().strip()  # ends when Xvfb is ready, or has ended
        if not number:
            raise SystemExit("Xvfb did not start")
        yield {**os.environ, "DISPLAY": f":{number}", "XAUTHORITY": str(cookie)}
    finally:
        server.terminate()
        server.wait()


@contextlib.contextmanager
def resinsight(
    program: str, work: Path, environment: dict[str, str], start_s: float
) -> Iterator[Any]:
    """Run ResInsight with its Python server and yield a ``rips`` connection.

    It has ``start_s`` seconds to answer: starting can take minutes on a busy machine.
    """
    rips: Any = importlib.import_module("rips")

    settings = work / "config" / "Ceetron" / "ResInsight.conf"
    settings.parent.mkdir(parents=True)
    settings.write_text("[General]\nenableGrpcServer=true\nshowProjectChangedDialog=false\n")
    port_file = work / "port"
    process = subprocess.Popen([program, "--server", "0", "--portnumberfile", str(port_file)],
                     env={**environment, "XDG_CONFIG_HOME": str(settings.parent.parent)},
                     cwd=work, stdin=subprocess.DEVNULL)  # fmt: skip
    try:
        deadline = time.monotonic() + start_s
        while not (port_file.is_file() and port_file.read_text().strip()):
            if process.poll() is not None:
                raise SystemExit(
                    "ResInsight ended before its Python server answered: use a build that has "
                    "it (the project's own download does, some distributions' packages do not)"
                )
            if time.monotonic() > deadline:
                raise SystemExit(
                    f"ResInsight did not answer within {start_s:g} s: the machine may be busy; "
                    "try again, or raise [agents.plotter] viewer_timeout_s (it may start for "
                    "half of it). If it never answers, its build may lack the Python server"
                )
            time.sleep(0.2)
        yield rips.Instance(int(port_file.read_text()))
    finally:
        process.terminate()
        with contextlib.suppress(subprocess.TimeoutExpired):
            process.wait(10)
        process.kill()
        process.wait()


def _views(project: Any) -> dict[str, ET.Element]:  # noqa: ANN401 (an ElementTree)
    """Return a project's reservoir views by the property each shows."""
    found = {}
    for view in project.iter("ReservoirView"):
        shown = view.findtext("GridCellResult/ResultSlot/ResultVariable")
        found[(shown or "").strip()] = view
    return found


def _add_legend(view: ET.Element, name: str) -> None:
    """Give a view the legend of property ``name``, copied from the one of no property.

    ResInsight makes a property's own legend only when it shows it, and saves none before.
    """
    legends = view.find(_LEGENDS)
    if legends is None or legends.find("Legend") is None:
        raise SystemExit("this ResInsight's project has no colour legends where expected")
    legend = copy.deepcopy(legends.find("Legend"))
    assert legend is not None
    usage = legend.find("ResultVariableUsage")
    if usage is None:
        raise SystemExit("this ResInsight's colour legend has no ResultVariableUsage")
    usage.text = name
    legends.append(legend)


def _legend(view: ET.Element, name: str) -> ET.Element:
    """Return a view's colour legend for property ``name``."""
    for legend in view.iterfind(f"{_LEGENDS}/Legend"):
        if (legend.findtext("ResultVariableUsage") or "").strip() == name:
            return legend
    raise SystemExit(f"this ResInsight's project has no colour legend for {name}")


def _range(picture: dict[str, Any], dims: list[int]) -> dict[str, str]:
    """Return the cell filter's fields for the picture's layer, row or column (1-based)."""
    fields = {}
    for axis, n in zip("IJK", dims, strict=True):
        one = axis.lower() == picture["axis"]
        fields[f"StartIndex{axis}"] = str(picture["at"] + 1 if one else 1)
        fields[f"CellCount{axis}"] = str(1 if one else n)
    return fields


def _legend_fields(picture: dict[str, Any]) -> dict[str, str]:
    low, high = picture["limits"]
    return {
        "MappingMode": "Log10Continuous" if picture["log"] else "LinearContinuous",
        "RangeType": "USER_DEFINED_MAX_MIN",
        "UserDefinedMin": repr(float(low)),
        "UserDefinedMax": repr(float(high)),
        "ShowLegend": "False",  # APEX draws the colour bar
        "ColorLegend": "$ROOT$ ColorLegendCollection 0 CustomColorLegends 0",
    }


def edit(
    project: Any,  # noqa: ANN401
    pictures: dict[str, dict[str, Any]],
    dims: list[int],
) -> None:
    """Write each picture's layer filter and colour scale into its view."""
    views = _views(project)
    for name, picture in pictures.items():
        if name not in views:
            raise SystemExit("this ResInsight's project does not hold the views as expected")
        _add_legend(views[name], name)
        for field, text in _legend_fields(picture).items():
            element = _legend(views[name], name).find(field)
            if element is None:
                raise SystemExit(f"this ResInsight's colour legend has no {field}")
            element.text = text
        overlay = views[name].find("OverlayInfoConfig//Active")
        if overlay is None:
            raise SystemExit("this ResInsight's project has no information box where expected")
        overlay.text = "False"
        if picture["axis"] is None:
            continue
        filters = views[name].find("RangeFilters/CellFilterCollection/CellFilters")
        if filters is None:
            raise SystemExit("this ResInsight's project has no cell filters where expected")
        one = ET.SubElement(filters, "CellRangeFilter")
        fixed = {"Name": "cells", "IsChecked": "True", "Case": ".. .. .. ..",
                 "FilterType": "INCLUDE", "GridIndex": "0"}  # fmt: skip
        for field, text in {**fixed, **_range(picture, dims)}.items():
            ET.SubElement(one, field).text = text


def check(
    project: Any,  # noqa: ANN401
    pictures: dict[str, dict[str, Any]],
    dims: list[int],
) -> None:
    """Refuse a project whose views lost a setting that :func:`edit` wrote."""
    views = _views(project)
    for name, picture in pictures.items():
        if name not in views:
            raise SystemExit("ResInsight did not open the views again")
        checks = [(_legend(views[name], name), _legend_fields(picture))]
        filters = views[name].findall(
            "RangeFilters/CellFilterCollection/CellFilters/CellRangeFilter"
        )
        if picture["axis"] is not None:
            if len(filters) != 1:
                raise SystemExit("ResInsight did not keep the layer filter")
            checks.append((filters[0], _range(picture, dims)))
        for element, wanted in checks:
            for field, text in wanted.items():
                kept = (element.findtext(field) or "").strip()
                try:
                    same = bool(np.isclose(float(kept), float(text), rtol=1e-5))
                except ValueError:
                    same = kept == text
                if not same:
                    raise SystemExit(f"ResInsight did not keep {field}: {kept!r}, not {text!r}")


def check_centred(pixels: Any, picture: dict[str, Any]) -> None:  # noqa: ANN401
    """Refuse a picture whose cells are not in its middle, where the camera puts them.

    ResInsight's coordinates start at the middle of all cells, inactive ones included: a
    version that starts elsewhere would show the grid shifted, or cut off. In the 3D view
    the perspective moves the middle a little.
    """
    drawn = np.argwhere((pixels[:, :, :3] < 0.999).any(axis=2))
    if not drawn.size:
        raise SystemExit("ResInsight drew an empty picture")
    middle = (drawn.min(axis=0) + drawn.max(axis=0) + 1) / 2 / pixels.shape[:2]
    if np.abs(middle - 0.5).max() > (0.12 if picture["axis"] is None else 0.03):
        raise SystemExit(f"this ResInsight places the grid elsewhere: its middle is at "
                         f"{middle.round(2).tolist()} of the picture")  # fmt: skip


def camera_matrix(
    camera: dict[str, Any], shift: Any, wider: float  # noqa: ANN401
) -> list[float]:  # fmt: skip
    """Return the view matrix (row by row) of the scene's camera for ResInsight.

    ``shift`` takes the scene's coordinates to ResInsight's; the view shows ``wider`` times
    the camera's height. Its projection is a perspective one: the distance gives the height.
    """
    focal = np.asarray(camera["focal"]) + shift
    back = np.asarray(camera["position"], float) - np.asarray(camera["focal"], float)
    back /= np.linalg.norm(back)
    right = np.cross(camera["up"], back)
    right /= np.linalg.norm(right)
    rotation = np.vstack((right, np.cross(back, right), back))
    distance = wider * camera["half_height"] / np.tan(np.radians(_HALF_ANGLE)) + camera["depth"]
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = -rotation @ focal - [0.0, 0.0, distance]
    return [float(x) for x in matrix.ravel()]


def draws_edges(picture: dict[str, Any]) -> bool:
    """Whether the cells' edges are drawn: when asked for, or to show the shape in 3D.

    ResInsight cannot draw the outline alone. In 3D its edges stand in for it, unless they
    are so close to each other that they would hide the colours.
    """
    return bool(picture["edges"] or (picture["outline"] and picture["spacing"] >= _EDGE_PIXELS))


def _style(view: Any, picture: dict[str, Any]) -> None:  # noqa: ANN401
    view.background_color = "#ffffff"
    view.show_grid_box = False
    view.show_z_scale = False
    view.disable_lighting = True  # every face in its value's own colour
    view.grid_z_scale = picture["z_scale"]
    view.mesh_mode = "FULL_MESH" if draws_edges(picture) else "NO_MESH"
    view.update()


def draw(instance: Any, scene: dict[str, Any], data: Any, work: Path) -> None:  # noqa: ANN401
    """Draw the scene's pictures, some views at a time."""
    size = [side + 2 * _BORDER for side in scene["size"]]
    for start in range(0, len(scene["pictures"]), _VIEWS):
        batch = scene["pictures"][start : start + _VIEWS]
        # A property of its own per picture: its name finds the view again.
        pictures = {f"P{start + n}": p for n, p in enumerate(batch)}
        instance.project.close()
        case = instance.project.load_case(path=scene["egrid"])
        legend = instance.project.color_legend_collection().create_color_legend("apex")
        table = np.asarray(scene["colours"])
        for n, at in enumerate(np.linspace(0, len(table) - 1, _COLOURS).round().astype(int)):
            rgb = "#" + "".join(f"{round(255 * x):02x}" for x in table[at])
            legend.add_color_legend_item(n, str(n), rgb)

        def send(case: Any, pictures: dict[str, Any] = pictures) -> None:  # noqa: ANN401
            for name, picture in pictures.items():
                case.set_active_cell_property(
                    data[picture["values"]].tolist(), "GENERATED", name, 0
                )

        send(case)
        for name, picture in pictures.items():
            view = case.create_view()
            view.apply_cell_result("GENERATED", name)
            _style(view, picture)
        saved, edited = work / f"saved{start}.rsp", work / f"edited{start}.rsp"
        instance.project.save(str(saved))
        project = ET.parse(saved)
        edit(project, pictures, scene["dims"])
        project.write(edited, encoding="UTF-8", xml_declaration=True)
        instance.project.open(str(edited))
        case = instance.project.cases()[0]
        send(case)  # generated properties are not stored in a project
        shown = {}
        for view in case.views():
            result = view.cell_result()
            shown[result.result_variable] = view
        for name, picture in pictures.items():
            if name not in shown:
                raise SystemExit("ResInsight did not open the views again")
            view = shown[name]
            view.apply_cell_result("GENERATED", name)
            _style(view, picture)
        kept = work / f"kept{start}.rsp"
        instance.project.save(str(kept))
        check(ET.parse(kept), pictures, scene["dims"])
        for name, picture in pictures.items():
            view = shown[name]
            shift = np.asarray(scene["shift"]) * [1, 1, picture["z_scale"]]
            view.camera_matrix = camera_matrix(picture["camera"], shift, size[1] / scene["size"][1])
            view.update()
            folder = work / name
            folder.mkdir()
            view.export_snapshot(export_folder=str(folder), prefix="",
                                 width=size[0], height=size[1])  # fmt: skip
            pngs = list(folder.glob("*.png"))
            if len(pngs) != 1:
                raise SystemExit(f"ResInsight wrote {len(pngs)} pictures, not one")
            # Without the border: ResInsight writes labels and an axis cross in its corners.
            import matplotlib.image as image

            whole = image.imread(pngs[0])
            if whole.shape[:2] != (size[1], size[0]):
                raise SystemExit(f"ResInsight drew {whole.shape[1::-1]} pixels, not {size}")
            pixels = whole[_BORDER:-_BORDER, _BORDER:-_BORDER]
            check_centred(pixels, picture)
            image.imsave(picture["file"], pixels)


def main(scene_file: str) -> None:
    """Draw the scene."""
    scene = json.loads(Path(scene_file).read_text())
    work = Path(scene_file).resolve().parent
    with np.load(scene["arrays"]) as stored:
        data = {name: stored[name] for name in stored.files}
    with (
        screen(scene["xvfb"], work, scene["size"]) as environment,
        resinsight(scene["resinsight"], work, environment, scene["start_s"]) as instance,
    ):
        draw(instance, scene, data, work)


if __name__ == "__main__":
    main(sys.argv[-1])
