"""Figures of the reservoir grid drawn by ResInsight, ParaView or PyVista.

The other figures show a layer as a map over the (i, j) indices. These show the cells where
they are: the run's Eclipse grid file gives their corners, and an external viewer, run
without a screen, draws them in three dimensions, layer by layer, or along sections. Each
picture gets APEX's title and vertical ``jet`` colour bar and is written as PNG and PDF.

The viewer runs as a process of its own within limits (cores, memory, time; ``[agents.plotter]``
in the service's settings, :class:`~apex.core.figures.Viewers`) and is killed with
every process of its group when it exceeds them or the drawing ends. Which program runs is the
settings' alone: no option of a figure names one, so neither a request nor a model can.
"""

import contextlib
import getpass
import json
import logging
import math
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from apex.core.figures import CellView, GridGeometry, GridGeometryError, RunView, Viewers
from apex.core.options import Text, TextList
from apex.core.plugins import figures
from apex.reporting.figures.classic import (
    _LAYER_TITLES,
    LAYER_KINDS,
    MAX_FONT_SIZE,
    _checked_prefix,
    _file_part,
    _layers,
    _pyplot,
    _save,
)

#: The views a figure may draw.
VIEWS = ("3d", "layers", "sections")
#: The most pictures one figure draws (each a file pair and a second or so).
MAX_PICTURES = 400
#: A picture's size in pixels at ``dpi_scale`` 1, and the figure's resolution.
SIZE = (1600, 1100)
DPI = 200.0
#: Vertical exaggerations the default picks from: the shown cells' height is then at most
#: this fraction of their length, in the 3D view and in a section.
_Z_SCALES = (1.0, 2.0, 5.0, 10.0, 20.0, 50.0)
_HEIGHT_FRACTION = (0.15, 0.4)
#: Where the 3D view looks from, and the text size, unless asked for otherwise.
AZIMUTH, ELEVATION, FONT_SIZE = -30.0, 35.0, 12.0
_SCRIPTS = Path(__file__).resolve().parent / "viewer_scripts"
#: The last lines of a failed viewer's output a reason quotes.
_SHOWN = 300
#: Seconds a stopped viewer has to end by itself (Xvfb removes its lock file) before it is killed.
_GRACE_S = 5.0
#: The share of the time limit ResInsight may take to start.
_START_SHARE = 0.5
#: The folders a drawing works in; one that was killed leaves its own behind.
_WORK = "apex_viewer_"
_STAGING = ".apex_drawing_"
_STALE_S = 86400.0
#: A web address, kept, or a path up to its last slash: one that starts with a slash, or has two.
_FOLDERS = re.compile(r"(https?://\S+)|[^\s'\",:;()/]*(?:/+[^\s'\",:;()/]+)+/+")
_QUOTED = re.compile(r"(['\"])/[^'\"\n]*/([^'\"\n/]*)\1")
_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")

#: The environment a viewer gets: what a program needs to start and to draw. Not the rest:
#: no API key or token, no screen, and none of this Python's paths (its own Python differs).
_PASSED = ("PATH", "HOME", "USER", "LOGNAME", "LANG", "LANGUAGE", "TZ", "LD_LIBRARY_PATH",
           "PV_PLUGIN_PATH", "OPAL_PREFIX",
           "OPENBLAS_CORETYPE", "NUMPY_MADVISE_HUGEPAGE")  # fmt: skip
_PASSED_PREFIXES = ("LC_", "MESA_", "GALLIUM_", "LIBGL_", "VTK_", "EGL_", "__EGL_",
                    "FONTCONFIG_")  # fmt: skip

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _Picture:
    """One picture: what it shows, its title and file, and its colour scale."""

    kind: str
    values: str
    title: str
    label: str
    stem: str
    axis: str | None  # "i", "j", "k": one index's cells; None: all
    at: int  # 0-based
    limits: tuple[float, float]
    log: bool


def _camera(
    points: NDArray[np.float64], towards: NDArray[np.float64], up: NDArray[np.float64]
) -> dict[str, Any]:
    """Return the camera that shows ``points`` whole, looking from ``towards`` (unit vector)."""
    back = towards / np.linalg.norm(towards)
    right = np.cross(up, back)
    right /= np.linalg.norm(right)
    above = np.cross(back, right)
    along = points @ np.column_stack((right, above, back))
    low, high = along.min(axis=0), along.max(axis=0)
    middle, half = (low + high) / 2, (high - low) / 2
    focal = np.column_stack((right, above, back)) @ middle
    # 8 % of margin, and never a height of zero (one flat cell).
    height = max(half[1], half[0] * SIZE[1] / SIZE[0], 1e-6) * 1.08
    distance = float(4 * np.linalg.norm(half) + height)
    return {
        "focal": focal.tolist(),
        "position": (focal + distance * back).tolist(),
        "up": above.tolist(),
        "half_height": float(height),
        "depth": float(half[2]),
    }


def _spacing(
    corners: NDArray[np.float64], ijk: NDArray[np.int64], camera: dict[str, Any], height: int
) -> float:
    """Return how far apart the cells' edges are in a picture ``height`` pixels high, where closest.

    Per kind of side (top, front, end), the median over the cells ``corners``, ``(n, 8, 3)``,
    of the side's height over its longer edge. A kind seen so much from its edge that it
    covers little of the picture does not count: its lines hide nothing.
    """
    back = np.subtract(camera["position"], camera["focal"])
    right = np.cross(camera["up"], back / np.linalg.norm(back))
    seen = (corners @ np.column_stack((right, camera["up"]))) * height / 2 / camera["half_height"]
    along = [seen[:, n] - seen[:, 0] for n in (1, 2, 4)]
    covered, apart = [], []
    for a, b in ((0, 1), (0, 2), (1, 2)):
        area = np.abs(along[a][:, 0] * along[b][:, 1] - along[a][:, 1] * along[b][:, 0])
        longer = np.maximum(np.hypot(*along[a].T), np.hypot(*along[b].T))
        # As many outer sides of the kind as the grid has cells along its two directions.
        covered.append(np.median(area) * len(np.unique(ijk[:, [a, b]], axis=0)))
        apart.append(float(np.median(area / np.maximum(longer, 1e-9))))
    return min(d for d, c in zip(apart, covered, strict=True) if c >= 0.05 * max(covered))


def _across(points: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the horizontal direction across a section (the least spread of its points)."""
    lateral = points[:, :2] - points[:, :2].mean(axis=0)
    _, vectors = np.linalg.eigh(lateral.T @ lateral)
    x, y = vectors[:, 0]
    # From the south (or, for a north-south section, from the east): east or north is right.
    # Not zero exactly: a slightly turned column would flip to the other side.
    if y > 1e-2 or (abs(y) <= 1e-2 and x < 0):
        x, y = -x, -y
    return np.array([x, y, 0.0])


def _seen_from(camera: dict[str, Any]) -> str:
    """Return the side a section is seen from, y being north."""
    x, y, _ = np.subtract(camera["position"], camera["focal"])
    names = ("east", "north-east", "north", "north-west", "west", "south-west", "south",
             "south-east")  # fmt: skip
    return names[round(math.degrees(math.atan2(y, x)) / 45) % 8]


def _masked(text: str) -> str:
    """Return ``text`` without the server's folders, user and host: it reaches the web UI."""
    text = _QUOTED.sub(r"\1\2\1", _ANSI.sub("", text))  # quoted, a folder may have spaces
    with contextlib.suppress(RuntimeError):  # no home at all (a container)
        home = str(Path.home())
        if home.strip("/"):  # "/" would turn every slash into "~"
            text = text.replace(home, "~")
    text = _FOLDERS.sub(lambda found: found[1] or "", text)
    with contextlib.suppress(KeyError, OSError):  # no such user (a container)
        text = re.sub(rf"\b{re.escape(getpass.getuser())}\b", "<user>", text)
    host = socket.gethostname()
    for name in (host, host.split(".")[0]):
        if name and not name.isdigit():  # a number would be taken out of the text's own
            text = re.sub(rf"(?<![\w-]){re.escape(name)}(?![\w-])", "<host>", text)
    return text


def _program(name: str) -> str | None:
    """Return a program's absolute path, or ``None`` if it is not installed."""
    found = shutil.which(os.path.expanduser(name))
    return None if found is None else os.path.abspath(found)


def _end_group(process: "subprocess.Popen[bytes]") -> None:
    """Stop a process group: asked first, then killed."""
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGTERM)
        deadline = time.monotonic() + _GRACE_S
        while time.monotonic() < deadline:
            process.poll()  # an ended leader still counts until it is waited for
            os.killpg(process.pid, 0)
            time.sleep(0.05)
        os.killpg(process.pid, signal.SIGKILL)
    process.wait()


def _remove_stale(parent: Path, prefix: str) -> None:
    """Remove the folders of drawings that were killed (one's own, a day old or more)."""
    for folder in parent.glob(f"{prefix}*"):
        with contextlib.suppress(OSError):
            status = folder.lstat()
            if status.st_uid == os.getuid() and time.time() - status.st_mtime > _STALE_S:
                shutil.rmtree(folder, ignore_errors=True)


def _environment() -> dict[str, str]:
    """Return the environment a viewer gets."""
    return {name: value for name, value in os.environ.items()
            if name in _PASSED or name.startswith(_PASSED_PREFIXES)}  # fmt: skip


def run_limited(command: Sequence[str], work: Path, viewers: Viewers) -> None:
    """Run a viewer's script in ``work`` within the settings' limits, without a screen.

    Raises
    ------
    ValueError
        If it fails or takes longer than ``timeout_s``: the end of its output, without the
        folders of any path. Every process of its group has ended, and on Linux those
        it started that left the group (unless the launcher itself is killed).
    """
    environment = _environment()
    threads = str(viewers.cores)
    # LP_NUM_THREADS: Mesa's software renderer, which would take every core.
    environment |= {"LP_NUM_THREADS": threads, "OMP_NUM_THREADS": threads, "TMPDIR": str(work)}
    # No desktop services: without a session bus to reach, a Qt program (ResInsight) starts
    # one, which starts portals and mounts a folder in the user's home, and all of it stays.
    environment |= {"DBUS_SESSION_BUS_ADDRESS": "disabled:", "NO_AT_BRIDGE": "1"}
    launcher = [sys.executable, str(_SCRIPTS / "launcher.py"), str(os.getpid()), threads,
                str(int(viewers.memory_gb * 1024**3))]  # fmt: skip
    log = work / "viewer.log"
    with log.open("wb") as output:
        process = subprocess.Popen(
            [*launcher, *command], cwd=work, env=environment, stdin=subprocess.DEVNULL,
            stdout=output, stderr=subprocess.STDOUT, start_new_session=True,
        )  # fmt: skip
        try:
            code = process.wait(timeout=viewers.timeout_s)
        except subprocess.TimeoutExpired:
            raise ValueError(
                f"the viewer was stopped after {viewers.timeout_s:g} s: draw fewer pictures, "
                "or raise [agents.plotter] viewer_timeout_s"
            ) from None
        finally:
            _end_group(process)  # whatever ended the wait (a stop, too)
    if code != 0:
        text = log.read_text(errors="replace")
        # The paths in full stay in the server's log: the reason reaches the web UI.
        logger.warning("viewer failed", extra={"event": "viewer_failed", "code": code,
                                               "output": text[-4000:]})  # fmt: skip
        said = " ".join(_masked(text[-4000:]).split())[-_SHOWN:] or "it said nothing"
        signalled = -code if code < 0 else code - 128  # the launcher's own, or the program's
        known = signalled in {int(s) for s in signal.valid_signals()}
        ended = f"signal {signalled}" if known else f"code {code}"
        raise ValueError(f"the viewer failed ({ended}; the limits are {viewers.cores} cores and "
                         f"{viewers.memory_gb:g} GB): {said}")  # fmt: skip


class _GridScene:
    """What the viewers' figures share: the options, the pictures and their composition."""

    #: The figure's name, for its files' names.
    name = ""
    #: Whether the viewer also shows active cells the variable has no value for (in grey).
    draws_every_active_cell = False

    def __init__(
        self,
        variables: TextList = (),
        views: TextList = ("3d", "sections"),
        kinds: TextList = ("ref", "prior", "post", "std_post"),
        layers: Sequence[int] = (),
        sections: TextList = (),
        exponentiate: TextList | None = None,
        log: TextList | None = None,
        z_scale: float | None = None,
        azimuth: float = AZIMUTH,
        elevation: float = ELEVATION,
        edges: bool = False,
        font_size: float = FONT_SIZE,
        prefix: Text = "",
    ) -> None:
        for what, asked, known in (("views", views, VIEWS), ("kinds", kinds, LAYER_KINDS)):
            if isinstance(asked, str) or not asked:
                raise ValueError(f"{what} must be a list of {list(known)}")
            unknown = sorted(set(asked) - set(known))
            if unknown:
                raise ValueError(f"unknown {what} {unknown}: use {list(known)}")
        if any(int(layer) < 1 for layer in layers):
            raise ValueError(f"layers are 1-based, got {list(layers)}")
        if z_scale is not None and not 0 < z_scale <= 1000:
            raise ValueError(f"z_scale must be in (0, 1000], got {z_scale}")
        if not 0 <= elevation <= 90:
            raise ValueError(f"elevation must be 0 to 90 degrees, got {elevation}")
        if not -360 <= azimuth <= 360:
            raise ValueError(f"azimuth must be -360 to 360 degrees, got {azimuth}")
        if not 0 < font_size <= MAX_FONT_SIZE:
            raise ValueError(f"font_size must be in (0, {MAX_FONT_SIZE:g}], got {font_size}")
        if not isinstance(edges, bool):
            raise ValueError(f"edges must be true or false, got {edges!r}")
        self.variables = tuple(variables)
        self.views = tuple(v for v in VIEWS if v in views)
        self.kinds = tuple(k for k in LAYER_KINDS if k in kinds)
        self.layers = tuple(int(layer) for layer in layers)
        self.sections = tuple(self._section(text) for text in sections)
        self.exponentiate = None if exponentiate is None else tuple(exponentiate)
        self.log = None if log is None else tuple(log)
        self.z_scale = z_scale
        self.azimuth = float(azimuth)
        self.elevation = float(elevation)
        self.edges = edges
        self.font_size = float(font_size)
        self.prefix = _checked_prefix(prefix)

    @staticmethod
    def _section(text: str) -> tuple[str, int]:
        """Return ``"i=12"`` as ``("i", 12)``."""
        axis, _, index = str(text).replace(" ", "").partition("=")
        if axis not in ("i", "j") or not index.isdigit() or int(index) < 1:
            raise ValueError(f"a section is i=N or j=N (1-based), got {text!r}")
        return axis, int(index)

    # ---------------------------------------------------------------- the run

    def _chosen(self, view: RunView) -> list[str]:
        return list(self.variables) or [n for n in view.variables() if view.grid(n) is not None]

    def _missing_program(self, viewers: Viewers) -> str | None:
        """Why the viewer cannot run here, or ``None``."""
        raise NotImplementedError

    def applies(self, view: RunView) -> str | None:
        """Why the run's cells cannot be drawn, or ``None``."""
        cells = _cell_view(view)
        if cells is None:
            return "this run's view gives no cell geometry"
        missing = self._missing_program(cells.viewers)
        if missing is not None:
            return missing
        chosen = self._chosen(view)
        if not chosen:
            return "the run has no state variable with a grid"
        gridless = [name for name in chosen if view.grid(name) is None]
        if gridless:
            return f"no grid for {gridless}"
        try:
            for name in chosen:
                cells.geometry(name)
        except GridGeometryError as error:
            return str(error)
        return None

    def _exp(self, name: str) -> bool:
        return "perm" in name.lower() if self.exponentiate is None else name in self.exponentiate

    def _fields(self, view: RunView, name: str) -> dict[str, NDArray[np.float64]]:
        """Return a variable's fields by kind, flat in F order, NaN where inactive."""
        grid = view.grid(name)
        assert grid is not None  # checked by applies
        transform = np.exp if self._exp(name) else (lambda a: a)
        found: dict[str, NDArray[np.float64]] = {}
        for word, iteration in (("prior", 0), ("post", view.posterior_iteration)):
            # The posterior gives the colour scale where there is no true model, also of a
            # prior drawn alone: the same picture must not have two scales.
            others = {"diff", "ref", "prior"} if word == "post" else {"diff"}
            if not {word, f"std_{word}", *others} & set(self.kinds):
                continue
            values = transform(np.asarray(view.iterate(iteration).state[name], dtype=float))
            found[word] = values.mean(axis=-1)
            if values.shape[-1] > 1:  # one member has no spread
                found[f"std_{word}"] = values.std(axis=-1, ddof=1)
        if "diff" in self.kinds:
            found["diff"] = found["post"] - found["prior"]
        truth = view.truth()
        if truth is not None and name in truth:
            found["ref"] = transform(np.asarray(truth[name], dtype=float))
        return {kind: _layers(values, grid).ravel(order="F") for kind, values in found.items()}

    def _variant(self, name: str, axis: str | None) -> str:
        """Return a file name's ending for the options that change how a picture looks.

        Two requests with other options would otherwise write the same file, each
        reported as drawn.
        """
        found = []
        if axis is None and (self.azimuth, self.elevation) != (AZIMUTH, ELEVATION):
            found.append(f"a{self.azimuth:g}_e{self.elevation:g}")
        if self.z_scale is not None and axis != "k":
            found.append(f"z{self.z_scale:g}")
        if self._exp(name) != ("perm" in name.lower()):
            found.append("exp" if self._exp(name) else "plain")
        if self.log is not None and (name in self.log) != self._exp(name):
            found.append("log" if name in self.log else "linear")
        if self.edges:
            found.append("edges")
        if self.font_size != FONT_SIZE:
            found.append(f"f{self.font_size:g}")
        return "".join(f"_{part}" for part in found).replace(".", "p")

    def _pictures(
        self, name: str, fields: dict[str, NDArray[np.float64]], cells: NDArray[np.int64],
        dims: tuple[int, int, int],
    ) -> list[_Picture]:  # fmt: skip
        """Return a variable's pictures, with one colour scale per kind of quantity."""
        nx, ny, nz = dims
        shown: list[tuple[str, str | None, int, str]] = []
        if "3d" in self.views:
            shown.append(("3d", None, 0, ""))
        if "layers" in self.views:
            shown += [(f"layer{k}", "k", k, f" at layer {k}")
                      for k in self.layers or range(1, nz + 1)]  # fmt: skip
        if "sections" in self.views:
            middle = (("i", (nx + 1) // 2), ("j", (ny + 1) // 2))
            shown += [(f"{a}{n}", a, n, f" at {a} = {n}") for a, n in self.sections or middle]
        for _, axis, at, where in shown:
            if axis is not None and at > dims["ijk".index(axis)]:
                raise ValueError(f"{name} has {dims['ijk'.index(axis)]} cells along {axis}, "
                                 f"asked for one{where}")  # fmt: skip
        log = self._exp(name) if self.log is None else name in self.log
        # The true, prior and posterior fields on one scale: the truth's, else the posterior's.
        main = fields.get("ref", fields.get("post"))
        pictures = []
        for kind in self.kinds:
            if kind not in fields:
                continue
            of_field = kind in ("ref", "prior", "post")
            scale = main if of_field and main is not None else fields[kind]
            low, high = float(np.min(scale[cells])), float(np.max(scale[cells]))
            if not (np.isfinite(scale[cells]).all() and np.isfinite(fields[kind][cells]).all()):
                raise ValueError(f"{name}: {kind}, or the field that gives its colour scale, has "
                                 "values that are not numbers")  # fmt: skip
            if of_field and log and low <= 0:
                raise ValueError(f"{name} has values <= 0: no logarithmic scale (option log)")
            if kind == "diff":
                low, high = -max(abs(low), abs(high)), max(abs(low), abs(high))
            if not high > low:  # a constant field
                low, high = low - (abs(low) or 1.0) * 0.05, high + (abs(high) or 1.0) * 0.05
            pictures += [
                _Picture(kind, f"{name}/{kind}", _LAYER_TITLES[kind].format(name=name) + where,
                         name, _file_part(f"{self.prefix}{name}_{kind}_{self.name}_{part}"
                                    f"{self._variant(name, axis)}"),
                         axis, at - 1, (low, high), of_field and log)
                for part, axis, at, where in shown
            ]  # fmt: skip
        return pictures

    # ---------------------------------------------------------------- the scene

    def draw(self, view: RunView, output_dir: Path, *, dpi_scale: float = 1.0) -> list[Path]:
        """Write the pictures of every chosen variable."""
        cells = _cell_view(view)
        if cells is None:
            raise ValueError("this run's view gives no cell geometry")
        drawn: list[Path] = []
        _remove_stale(Path(tempfile.gettempdir()), _WORK)
        _remove_stale(Path(output_dir), _STAGING)
        # Drawn beside the output and moved into it once all are there: a figure that fails
        # or is stopped while it is drawn leaves no pictures, and those of an earlier drawing
        # as they were. Each file is replaced whole, but not all at once: a stop during the
        # moves leaves some new pictures beside earlier ones.
        try:
            with tempfile.TemporaryDirectory(prefix=_STAGING, dir=output_dir) as staging:
                for name in self._chosen(view):
                    with tempfile.TemporaryDirectory(prefix=_WORK) as folder:
                        drawn += self._draw_variable(cells, name, Path(folder),
                                                     Path(staging), dpi_scale)  # fmt: skip
                for path in Path(staging).iterdir():
                    path.replace(output_dir / path.name)
        except OSError as error:  # its text names the folder
            named = f": {Path(str(error.filename)).name}" if error.filename else ""
            raise ValueError(_masked(f"{error.strerror or error}{named}")) from error
        except (GridGeometryError, ValueError) as error:
            raise ValueError(_masked(str(error))) from error
        return [output_dir / path.name for path in drawn]

    def _draw_variable(
        self, view: CellView, name: str, work: Path, output_dir: Path, dpi_scale: float
    ) -> list[Path]:
        """Draw a variable's pictures into ``output_dir``, and return them."""
        geometry = view.geometry(name)
        fields = self._fields(view, name)
        if not set(self.kinds) & set(fields):
            raise ValueError(f"{name} has none of {list(self.kinds)}: 'ref' needs a true model, "
                             "a spread two members or more")  # fmt: skip
        active = geometry.active()
        grid = view.grid(name)
        assert grid is not None  # checked by applies
        # The run's active cells by its own mask, never by a field's gaps: a missing value in
        # one field would otherwise take the cell out of the others unseen.
        valued = active & np.isfinite(_layers(np.ones(active.size), grid).ravel(order="F"))
        cells = np.flatnonzero(valued)
        if not cells.size:
            raise ValueError(f"{name} has no value in an active cell of the grid")
        pictures = self._pictures(name, fields, cells, geometry.dims)
        if len(pictures) > MAX_PICTURES:
            raise ValueError(f"{len(pictures)} pictures of {name}: at most {MAX_PICTURES} (choose "
                             "variables, kinds or layers)")  # fmt: skip
        # The cells the viewer shows: a camera that left out the grey ones would cut them off.
        seen = np.flatnonzero(active) if self.draws_every_active_cell else cells
        ijk = np.column_stack(np.unravel_index(seen, geometry.dims, order="F"))
        corners = geometry.corners(seen) * [1.0, 1.0, -1.0]  # upwards
        # Projected coordinates are large (millions of metres): the viewers' single
        # precision would round the cells.
        low, high = corners.min(axis=(0, 1)), corners.max(axis=(0, 1))
        corners -= (low + high) / 2
        size = [max(200, round(side * math.sqrt(dpi_scale))) for side in SIZE]
        scene, shown = self._scene(corners, ijk, valued[seen], pictures, work, size[1]), []
        for picture, entry in zip(pictures, scene, strict=True):
            if entry is not None:
                shown.append((picture, entry))
        if not shown:
            raise ValueError(f"no active cell of {name} in the layers or sections asked for")
        arrays: dict[str, Any] = {"corners": corners[valued[seen]], "ijk": ijk[valued[seen]]}
        used = {picture.values: picture.kind for picture, _ in shown}
        arrays |= self._values({key: fields[kind] for key, kind in used.items()}, cells, active)
        np.savez(work / "arrays.npz", **arrays)
        import matplotlib

        colours = matplotlib.colormaps["jet"](np.linspace(0, 1, 256))[:, :3]
        document = {"arrays": str(work / "arrays.npz"), "size": size, "colours": colours.tolist(),
                    "middle": ((low + high) / 2).tolist(),
                    "pictures": [entry for _, entry in shown]}  # fmt: skip
        self._run(document, geometry, view.viewers, work)
        with _pyplot() as plt:
            return [self._compose(plt, picture, entry, output_dir, dpi_scale)
                    for picture, entry in shown]  # fmt: skip

    @staticmethod
    def _default_z_scale(points: NDArray[np.float64], axis: str | None) -> float:
        """Return the exaggeration that makes the shown cells readable, not taller than long."""
        extent = np.ptp(points, axis=0)
        length = float(np.hypot(extent[0], extent[1]))
        wanted = _HEIGHT_FRACTION[axis is not None] * length / max(float(extent[2]), 1e-9)
        return max([scale for scale in _Z_SCALES if scale <= wanted], default=1.0)

    def _scene(
        self, corners: NDArray[np.float64], ijk: NDArray[np.int64],
        valued: NDArray[np.bool_], pictures: Sequence[_Picture], work: Path, height: int,
    ) -> list[dict[str, Any] | None]:  # fmt: skip
        """Return the pictures as the scripts read them; ``None`` for one without a value."""
        cameras: dict[tuple[str | None, int], tuple[float, dict[str, Any]] | None] = {}
        spacings: dict[tuple[str | None, int], float] = {}
        entries: list[dict[str, Any] | None] = []
        for n, picture in enumerate(pictures):
            key = (picture.axis, picture.at)
            if key not in cameras:
                mask = (np.ones(len(ijk), bool) if picture.axis is None
                        else ijk[:, "ijk".index(picture.axis)] == picture.at)  # fmt: skip
                points = corners[mask].reshape(-1, 3)
                cameras[key] = None
                if valued[mask].any():
                    # Seen from above, a layer's heights do not show.
                    z = 1.0 if picture.axis == "k" else (
                        self.z_scale or self._default_z_scale(points, picture.axis)
                    )  # fmt: skip
                    camera = self._look(points * [1.0, 1.0, z], picture.axis)
                    cameras[key] = z, camera
                    spacings[key] = _spacing(corners[mask] * [1.0, 1.0, z], ijk[mask],
                                              camera, height)  # fmt: skip
            found = cameras[key]
            if found is None:
                entries.append(None)
                continue
            z_scale, camera = found
            entries.append({
                "file": str(work / f"picture{n}.png"), "values": picture.values,
                "axis": picture.axis, "at": picture.at, "limits": list(picture.limits),
                "log": picture.log, "z_scale": z_scale, "edges": self.edges,
                # No shading, which would falsify the colours: lines show the shape in 3D.
                "outline": picture.axis is None and not self.edges,
                "spacing": spacings[key], "camera": camera,
            })  # fmt: skip
        return entries

    def _look(self, points: NDArray[np.float64], axis: str | None) -> dict[str, Any]:
        north, up = np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])
        if axis == "k":
            return _camera(points, up, north)
        if axis is not None:
            return _camera(points, _across(points), up)
        a, e = math.radians(self.azimuth), math.radians(min(self.elevation, 89.9))
        towards = np.array([math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)])
        return _camera(points, towards, up)

    def _values(
        self, fields: dict[str, NDArray[np.float64]], cells: NDArray[np.int64],
        active: NDArray[np.bool_],
    ) -> dict[str, NDArray[np.float64]]:  # fmt: skip
        """Return the value arrays as the viewer's script reads them."""
        return {key: values[cells] for key, values in fields.items()}

    def _run(
        self, scene: dict[str, Any], geometry: GridGeometry, viewers: Viewers, work: Path
    ) -> None:
        """Run the viewer on the scene."""
        raise NotImplementedError

    def _start(self, command: Sequence[str], scene: dict[str, Any], viewers: Viewers,
               work: Path) -> None:  # fmt: skip
        """Write the scene, run ``command`` on it, and check that every picture was drawn."""
        path = work / "scene.json"
        path.write_text(json.dumps(scene))
        run_limited([*command, str(path)], work, viewers)
        missing = [p for p in scene["pictures"] if not Path(p["file"]).is_file()]
        if missing:
            raise ValueError(f"the viewer ended without {len(missing)} of its pictures")

    # ---------------------------------------------------------------- the figure

    def _compose(
        self, plt: Any, picture: _Picture, entry: dict[str, Any],  # noqa: ANN401
        output_dir: Path, dpi_scale: float,
    ) -> Path:  # fmt: skip
        """Add the title and the colour bar to a viewer's picture, and save it."""
        from matplotlib.cm import ScalarMappable
        from matplotlib.colors import LogNorm, Normalize

        image = plt.imread(entry["file"])[:, :, :3]
        drawn = np.argwhere((image < 0.999).any(axis=2))
        if not drawn.size:
            raise ValueError("the viewer drew an empty picture")
        (top, left), (bottom, right) = drawn.min(axis=0), drawn.max(axis=0) + 1
        image = image[top:bottom, left:right]  # without the white margins
        height, width = image.shape[:2]
        # Between a flat strip and a tall column: room for the title and the colour bar.
        fig, ax = plt.subplots(figsize=(8.0, min(max(8.0 * height / width, 2.5), 8.0)))
        ax.imshow(image)
        ax.set_axis_off()
        z = entry["z_scale"]
        side = f", from the {_seen_from(entry['camera'])}" if picture.axis in ("i", "j") else ""
        stretched = "" if picture.axis == "k" or z == 1 else f" (vertical x {z:g})"
        ax.set_title(picture.title + side + stretched, fontsize=self.font_size)
        norm = (LogNorm if picture.log else Normalize)(*picture.limits)
        bar = fig.colorbar(ScalarMappable(norm, "jet"), ax=ax, fraction=0.05, pad=0.02)
        bar.set_label(picture.label, fontsize=self.font_size)
        bar.ax.tick_params(labelsize=self.font_size)
        return _save(plt, fig, output_dir / picture.stem, DPI * dpi_scale, crop=True)


def _cell_view(view: RunView) -> CellView | None:
    """Return ``view`` if it gives cells and viewers (one of an older package does not)."""
    return cast(CellView, view) if hasattr(view, "geometry") and hasattr(view, "viewers") else None


def _has_module(python: str | None, module: str) -> bool:
    """Whether ``python`` (``None``: APEX's own) has ``module``, in the viewer's environment.

    Asked of the interpreter itself: a module APEX finds through ``PYTHONPATH`` is not there
    for a viewer, which does not get that variable.
    """
    program = _program(python or sys.executable)
    if python == "" or program is None:
        return False
    code = f"import importlib.util, sys; sys.exit(importlib.util.find_spec({module!r}) is None)"
    try:
        found = subprocess.run([program, "-c", code], env=_environment(), timeout=30,
                               stdin=subprocess.DEVNULL, capture_output=True)  # fmt: skip
    except (OSError, subprocess.TimeoutExpired):
        return False
    return found.returncode == 0


@figures.register("paraview")
class ParaViewFigure(_GridScene):
    """The reservoir's cells in 3D, by layer and in sections, drawn by ParaView or PyVista.

    Per gridded state variable, the true, prior mean, posterior mean, change and spread
    fields on the grid's own cells, faults included. Needs the run's grid file (EGRID) and
    ParaView's ``pvbatch``, or PyVista where that is not installed.

    Files ``<variable>_<kind>_paraview_<view>`` with ``view`` ``3d``, ``layer<K>``, ``i<I>``
    or ``j<J>``.

    Parameters
    ----------
    variables
        The variables to draw (default: every one with a grid).
    views
        ``3d``, ``layers`` (from above) and ``sections`` (from the side).
    kinds
        ``ref`` (the true model), ``prior`` and ``post`` (the means), ``diff``,
        ``std_prior``, ``std_post``. ``ref``, ``prior`` and ``post`` share one colour scale.
    layers
        1-based layers for ``layers`` (default: all).
    sections
        For ``sections``: ``i=N`` or ``j=N``, 1-based (default: the middle of each).
    exponentiate
        Variables shown as ``exp`` of their values (default: those whose name contains
        ``perm``, whose states are ln-permeabilities). The means are of the exponentiated
        members.
    log
        Variables on a logarithmic colour scale (default: the exponentiated ones). ``diff``
        and the spreads are always linear.
    z_scale
        The vertical exaggeration (default: chosen from the grid's shape, 1 to 50).
    azimuth, elevation
        Where the ``3d`` view looks from, in degrees: 0 from the south, positive from the
        east; the height above the horizon.
    edges
        Draw the cells' edges.
    font_size
        The title's and the colour bar's.
    prefix
        The file prefix.
    """

    name = "paraview"

    def _missing_program(self, viewers: Viewers) -> str | None:
        if _program(viewers.pvbatch) or _has_module(viewers.pyvista_python, "pyvista"):
            return None
        if viewers.pvbatch == viewers.pyvista_python == "":
            return "ParaView and PyVista are switched off in [agents.plotter]"
        return ("neither ParaView (pvbatch) nor PyVista is installed: see [agents.plotter] pvbatch "
                "and pyvista_python")  # fmt: skip

    def _run(
        self, scene: dict[str, Any], geometry: GridGeometry, viewers: Viewers, work: Path
    ) -> None:
        script = str(_SCRIPTS / "paraview_scene.py")
        pvbatch = _program(viewers.pvbatch)
        if pvbatch is not None:
            # Without MPI, which one process does not need and which listens on a port.
            command = [pvbatch, "--force-offscreen-rendering", "--no-mpi", script]
            self._start(command, {**scene, "viewer": "paraview"}, viewers, work)
        else:
            command = [_program(viewers.pyvista_python or sys.executable) or "", script]
            self._start(command, {**scene, "viewer": "pyvista"}, viewers, work)


@figures.register("resinsight")
class ResInsightFigure(_GridScene):
    """The reservoir's cells in 3D, by layer and in sections, drawn by ResInsight.

    Per gridded state variable, the true, prior mean, posterior mean, change and spread
    fields on the grid's own cells, faults included. Needs the run's grid file (EGRID),
    ResInsight with its Python server, its client ``rips`` of the same version, and Xvfb.
    Active cells the variable has no value for are grey.

    Files ``<variable>_<kind>_resinsight_<view>`` with ``view`` ``3d``, ``layer<K>``,
    ``i<I>`` or ``j<J>``.

    Parameters
    ----------
    variables
        The variables to draw (default: every one with a grid).
    views
        ``3d``, ``layers`` (from above) and ``sections`` (from the side).
    kinds
        ``ref`` (the true model), ``prior`` and ``post`` (the means), ``diff``,
        ``std_prior``, ``std_post``. ``ref``, ``prior`` and ``post`` share one colour scale.
    layers
        1-based layers for ``layers`` (default: all).
    sections
        For ``sections``: ``i=N`` or ``j=N``, 1-based (default: the middle of each).
    exponentiate
        Variables shown as ``exp`` of their values (default: those whose name contains
        ``perm``, whose states are ln-permeabilities). The means are of the exponentiated
        members.
    log
        Variables on a logarithmic colour scale (default: the exponentiated ones). ``diff``
        and the spreads are always linear.
    z_scale
        The vertical exaggeration (default: chosen from the grid's shape, 1 to 50).
    azimuth, elevation
        Where the ``3d`` view looks from, in degrees: 0 from the south, positive from the
        east; the height above the horizon.
    edges
        Draw the cells' edges.
    font_size
        The title's and the colour bar's.
    prefix
        The file prefix.
    """

    name = "resinsight"
    draws_every_active_cell = True

    def _missing_program(self, viewers: Viewers) -> str | None:
        if not viewers.resinsight:
            return "ResInsight is switched off in [agents.plotter]"
        for program, setting in ((viewers.resinsight, "resinsight"), (viewers.xvfb, "xvfb")):
            if _program(program) is None:
                return f"{Path(program).name} is not installed: see [agents.plotter] {setting}"
        if not _has_module(viewers.resinsight_python, "rips"):
            return ("ResInsight's Python client (rips) is not installed: see [agents.plotter] "
                    "resinsight_python")  # fmt: skip
        return None

    def _values(
        self, fields: dict[str, NDArray[np.float64]], cells: NDArray[np.int64],
        active: NDArray[np.bool_],
    ) -> dict[str, NDArray[np.float64]]:  # fmt: skip
        # Every active cell's, in the file's order; ResInsight reads inf as "no value".
        return {key: np.where(np.isfinite(values), values, np.inf)[active]
                for key, values in fields.items()}  # fmt: skip

    def _run(
        self, scene: dict[str, Any], geometry: GridGeometry, viewers: Viewers, work: Path
    ) -> None:
        # By a plain name in the work folder: ResInsight writes caches beside what it opens.
        egrid = work / "GRID.EGRID"
        egrid.symlink_to(geometry.source.resolve())
        # ResInsight's coordinates start at the middle of all cells, the scene's at the
        # middle of those drawn.
        low, high = np.full(3, np.inf), np.full(3, -np.inf)
        everything = np.arange(math.prod(geometry.dims))
        for some in np.array_split(everything, everything.size // 200_000 + 1):
            corners = geometry.corners(some) * [1.0, 1.0, -1.0]
            low = np.minimum(low, corners.min(axis=(0, 1)))
            high = np.maximum(high, corners.max(axis=(0, 1)))
        shift = np.asarray(scene["middle"]) - (low + high) / 2
        programs = {"resinsight": _program(viewers.resinsight), "xvfb": _program(viewers.xvfb)}
        script = str(_SCRIPTS / "resinsight_scene.py")
        self._start([_program(viewers.resinsight_python or sys.executable) or "", script],
                    {**scene, **programs, "egrid": str(egrid), "dims": list(geometry.dims),
                     "shift": shift.tolist(), "start_s": viewers.timeout_s * _START_SHARE},
                    viewers, work)  # fmt: skip
