"""Draw a scene with ParaView (under ``pvbatch``) or PyVista: ``paraview_scene.py SCENE.json``.

The scene (see :mod:`apex.reporting.figures.viewers`) names an ``.npz`` with the cells'
corners and (i, j, k), the value arrays, the colour table and the pictures. Each picture is
one PNG without a title or colour bar, which APEX adds: a parallel projection of the chosen
cells, coloured by cell value.
"""

import json
import sys
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np

#: The hexahedron's corners (VTK's order, round the top, then round the base) among the
#: scene's ((i, j), (i+1, j), (i, j+1), (i+1, j+1) of the top, then of the base).
_HEXAHEDRON = [0, 1, 3, 2, 4, 5, 7, 6]
_VTK_HEXAHEDRON = 12
#: The colour of the cells' edges and of the outline.
_LINE = [0.2, 0.2, 0.2]


def shown_cells(picture: dict[str, Any], ijk: Any) -> Any:  # noqa: ANN401 (arrays)
    """Return the mask of the picture's cells: all, or those of one layer, row or column."""
    axis = picture["axis"]
    return np.ones(len(ijk), bool) if axis is None else ijk[:, "ijk".index(axis)] == picture["at"]


def colour_values(picture: dict[str, Any], values: Any) -> Any:  # noqa: ANN401
    """Return the values as the colour table reads them: in 0-1 over the picture's limits."""
    low, high = picture["limits"]
    if picture["log"]:
        values, low, high = np.log(values), np.log(low), np.log(high)
    return np.clip((values - low) / (high - low), 0.0, 1.0)


def _selections(scene: dict[str, Any], data: Any) -> Any:  # noqa: ANN401
    """Yield each picture with its points, ``(8 n, 3)``, its cells' colour values and its outline.

    The outline is ``None`` where the picture asks for none.
    """
    for picture in scene["pictures"]:
        mask = shown_cells(picture, data["ijk"])
        corners = data["corners"][mask] * [1, 1, picture["z_scale"]]
        lines = _polydata(outline(corners, data["ijk"][mask])) if picture["outline"] else None
        points = corners[:, _HEXAHEDRON].reshape(-1, 3)
        yield picture, points, colour_values(picture, data[picture["values"]][mask]), lines


def outline(corners: Any, ijk: Any) -> Any:  # noqa: ANN401
    """Return the lines round the reservoir, ``(n, 2, 3)``, from its cells' ``(n, 8, 3)`` corners.

    A line is drawn where the columns of cells end: along their tops and bases beside a
    column with no cell, and down the corners. Steps between columns get none: where every
    cell is a little higher than the next, they would cover the colours.
    """
    first = ijk[:, :2].min(axis=0) - 1
    shape = ijk[:, :2].max(axis=0) - first + 2
    there = np.zeros(shape, bool)
    i, j = (ijk[:, :2] - first).T
    there[i, j] = True
    # The uppermost and the lowest cell of each column (k counts downwards).
    order = np.lexsort((ijk[:, 2], j, i))
    new = np.ones(len(order), bool)
    new[1:] = (np.diff(i[order]) != 0) | (np.diff(j[order]) != 0)
    tops = order[new]
    bases = order[np.append(new[1:], True)]
    lines = []
    # A side's direction, and its two corners of the top (those of the base are 4 later).
    for di, dj, a, b in ((-1, 0, 0, 2), (1, 0, 1, 3), (0, -1, 0, 1), (0, 1, 2, 3)):
        for cells, below in ((tops, 0), (bases, 4)):
            ends = cells[~there[i[cells] + di, j[cells] + dj]]
            lines.append(corners[ends][:, [a + below, b + below]])
    for di, dj, a in ((-1, -1, 0), (1, -1, 1), (-1, 1, 2), (1, 1, 3)):
        beside, along = there[i + di, j], there[i, j + dj]
        bend = (~beside & ~along) | (beside & along & ~there[i + di, j + dj])
        lines.append(corners[bend][:, [a, a + 4]])
    return np.concatenate(lines)


def _polydata(lines: Any) -> Any:  # noqa: ANN401
    """Return the lines as VTK draws them."""
    support: Any = import_module("vtkmodules.util.numpy_support")
    model: Any = import_module("vtkmodules.vtkCommonDataModel")
    ends = import_module("vtkmodules.vtkCommonCore").vtkPoints()
    ends.SetData(support.numpy_to_vtk(lines.reshape(-1, 3), deep=True))
    cells = model.vtkCellArray()
    numbers = np.arange(2 * len(lines), dtype=np.int64)
    cells.SetData(2, support.numpy_to_vtkIdTypeArray(numbers, deep=True))
    drawn = model.vtkPolyData()
    drawn.SetPoints(ends)
    drawn.SetLines(cells)
    return drawn


def draw_paraview(scene: dict[str, Any], data: Any) -> None:  # noqa: ANN401
    """Draw the pictures with ParaView's Python interface."""
    # Untyped, and here only under pvbatch.
    simple: Any = import_module("paraview.simple")
    support: Any = import_module("vtkmodules.util.numpy_support")
    model: Any = import_module("vtkmodules.vtkCommonDataModel")
    points_class: Any = import_module("vtkmodules.vtkCommonCore").vtkPoints

    view = simple.CreateView("RenderView")
    view.ViewSize = scene["size"]
    view.UseColorPaletteForBackground = 0
    view.Background = [1, 1, 1]
    view.OrientationAxesVisibility = 0
    view.CameraParallelProjection = 1
    table = [x for i, rgb in enumerate(scene["colours"])
             for x in (i / (len(scene["colours"]) - 1), *rgb)]  # fmt: skip
    for picture, points, values, lines in _selections(scene, data):
        n = len(values)
        grid, corners, cells = model.vtkUnstructuredGrid(), points_class(), model.vtkCellArray()
        corners.SetData(support.numpy_to_vtk(points, deep=True))
        cells.SetData(
            8, support.numpy_to_vtkIdTypeArray(np.arange(8 * n, dtype=np.int64), deep=True)
        )
        grid.SetPoints(corners)
        grid.SetCells(_VTK_HEXAHEDRON, cells)
        array = support.numpy_to_vtk(values, deep=True)
        array.SetName("value")
        grid.GetCellData().AddArray(array)
        source = simple.TrivialProducer()
        source.GetClientSideObject().SetOutput(grid)
        source.UpdatePipeline()
        display = simple.Show(source, view)
        display.Representation = "Surface With Edges" if picture["edges"] else "Surface"
        display.EdgeColor = _LINE
        # Every face in its value's own colour, whichever way it looks.
        display.Ambient, display.Diffuse, display.Specular = 1.0, 0.0, 0.0
        simple.ColorBy(display, ("CELLS", "value"))
        colours = simple.GetColorTransferFunction("value")
        colours.ColorSpace = "RGB"
        colours.RGBPoints = table
        display.SetScalarBarVisibility(view, False)
        drawn = [source]
        if lines is not None:
            shape = simple.TrivialProducer()
            shape.GetClientSideObject().SetOutput(lines)
            shape.UpdatePipeline()
            line = simple.Show(shape, view)
            line.ColorArrayName = [None, ""]
            line.AmbientColor = line.DiffuseColor = _LINE
            line.Ambient, line.Diffuse, line.LineWidth = 1.0, 0.0, 2.0
            drawn.append(shape)
        camera = picture["camera"]
        view.CameraFocalPoint = camera["focal"]
        view.CameraPosition = camera["position"]
        view.CameraViewUp = camera["up"]
        view.CameraParallelScale = camera["half_height"]
        simple.SaveScreenshot(picture["file"], view, ImageResolution=scene["size"])
        for shown in drawn:
            simple.Delete(shown)


def draw_pyvista(scene: dict[str, Any], data: Any) -> None:  # noqa: ANN401
    """Draw the pictures with PyVista."""
    pyvista: Any = import_module("pyvista")
    from matplotlib.colors import ListedColormap

    for picture, points, values, lines in _selections(scene, data):
        n = len(values)
        cells = np.column_stack((np.full(n, 8), np.arange(8 * n).reshape(n, 8))).ravel()
        grid = pyvista.UnstructuredGrid(cells, np.full(n, _VTK_HEXAHEDRON, np.uint8), points)
        plotter = pyvista.Plotter(off_screen=True, window_size=scene["size"])
        plotter.set_background("white")
        plotter.add_mesh(grid, scalars=values, preference="cell", clim=(0, 1),
                         cmap=ListedColormap(scene["colours"]), show_scalar_bar=False,
                         lighting=False,  # every face in its value's own colour
                         show_edges=picture["edges"], edge_color=_LINE)  # fmt: skip
        if lines is not None:
            plotter.add_mesh(pyvista.wrap(lines), color=_LINE, line_width=2,
                             lighting=False)  # fmt: skip
        camera = picture["camera"]
        plotter.camera_position = [camera["position"], camera["focal"], camera["up"]]
        plotter.enable_parallel_projection()
        plotter.camera.parallel_scale = camera["half_height"]
        plotter.reset_camera_clipping_range()
        plotter.screenshot(picture["file"])
        plotter.close()


def main(scene_file: str) -> None:
    """Draw the scene with the viewer this interpreter has."""
    scene = json.loads(Path(scene_file).read_text())
    with np.load(scene["arrays"]) as stored:
        data = {name: stored[name] for name in stored.files}
    (draw_paraview if scene["viewer"] == "paraview" else draw_pyvista)(scene, data)


if __name__ == "__main__":
    main(sys.argv[-1])
