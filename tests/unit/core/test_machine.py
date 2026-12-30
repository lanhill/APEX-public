"""The machine's settings file: read before NumPy, never over a variable already set."""

import os
import subprocess
import sys
from importlib.metadata import entry_points
from pathlib import Path

import pytest

from apex.core import machine

OFF = "[numpy]\nhuge_pages = false\n"

#: Every module of apex that is started as a process of its own.
ENTRY_POINTS = (
    "apex.cli.main",
    "apex.cli.worker",
    "apex.cli.service_daemon",
    "apex.api.server",
    "apex.services.figures",
    "apex.client",
    "apex.integrations.ert.observations",
    "apex.integrations.ert.parameters",
    "apex.integrations.ert.render",
    "apex.integrations.ert.transform_step",
)


def _config(folder: Path, text: str | None) -> dict[str, str]:
    if text is not None:
        (folder / "apex").mkdir()
        (folder / "apex" / "machine.toml").write_text(text, encoding="utf-8")
    return {"XDG_CONFIG_HOME": str(folder)}


def _process(code: str, folder: Path) -> str:
    """Run ``code`` in a fresh interpreter whose configuration folder is ``folder``."""
    env = {k: v for k, v in os.environ.items() if k != machine.HUGE_PAGES}
    done = subprocess.run(
        [sys.executable, "-c", code], env={**env, "XDG_CONFIG_HOME": str(folder)},
        capture_output=True, text=True, check=False, timeout=120,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


@pytest.mark.parametrize(
    ("text", "expected"),
    [(None, None), ("", None), ("[numpy]\nhuge_pages = true\n", None), (OFF, "0")],
)
def test_only_a_file_that_asks_for_it_turns_huge_pages_off(
    tmp_path: Path, text: str | None, expected: str | None
) -> None:
    environ = _config(tmp_path, text)
    machine.apply(environ)
    assert environ.get(machine.HUGE_PAGES) == expected


def test_a_variable_already_set_is_kept(tmp_path: Path) -> None:
    environ = {**_config(tmp_path, OFF), machine.HUGE_PAGES: "1"}
    machine.apply(environ)
    assert environ[machine.HUGE_PAGES] == "1"


@pytest.mark.parametrize(
    "text",
    ["[numpy]\nhuge_page = false\n", "[numpi]\nhuge_pages = false\n", "numpy = 0\n",
     "[numpy]\nhuge_pages = 0\n", "[numpy\n"],
)  # fmt: skip
def test_a_misspelt_file_is_refused_by_name(tmp_path: Path, text: str) -> None:
    with pytest.raises(ValueError, match=r"machine\.toml"):
        machine.apply(_config(tmp_path, text))


def test_an_unreadable_file_is_refused_by_name(tmp_path: Path) -> None:
    environ = _config(tmp_path, OFF)
    (tmp_path / "apex" / "machine.toml").write_bytes(b"\xff\xfe")
    with pytest.raises(ValueError, match=r"machine\.toml: cannot be read"):
        machine.apply(environ)
    (tmp_path / "apex" / "machine.toml").unlink()
    (tmp_path / "apex" / "machine.toml").mkdir()
    with pytest.raises(ValueError, match=r"machine\.toml: cannot be read"):
        machine.apply(environ)


def test_a_folder_this_user_may_not_enter_is_no_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # HOME of another user (a container, sudo): apex must still start.
    def closed(self: Path, **_: object) -> os.stat_result:
        raise PermissionError(13, "Permission denied", str(self))

    monkeypatch.setattr(Path, "stat", closed)
    environ = {"XDG_CONFIG_HOME": str(tmp_path)}
    machine.apply(environ)
    assert machine.HUGE_PAGES not in environ


def test_a_file_broken_since_does_not_stop_a_running_jobs_processes(tmp_path: Path) -> None:
    environ = {**_config(tmp_path, "[numpy"), machine.HUGE_PAGES: "0"}
    machine.apply(environ)
    assert environ[machine.HUGE_PAGES] == "0"


def test_a_relative_configuration_folder_is_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Path, "home", lambda: Path("/nowhere"))
    found = machine.machine_file({"XDG_CONFIG_HOME": "config"})
    assert found == Path("/nowhere/.config/apex/machine.toml")


def test_no_home_folder_is_no_file(monkeypatch: pytest.MonkeyPatch) -> None:
    def homeless() -> Path:
        raise RuntimeError("Could not determine home directory.")

    monkeypatch.setattr(Path, "home", homeless)
    environ: dict[str, str] = {}
    machine.apply(environ)
    assert environ == {}


@pytest.mark.parametrize("module", ENTRY_POINTS)
def test_every_entry_point_has_the_setting_before_numpy(tmp_path: Path, module: str) -> None:
    # A finder that finds nothing, asked before NumPy is imported: what is the variable then?
    code = f"""
import os, sys
seen = []
class Spy:
    def find_spec(self, name, path=None, target=None):
        if name == "numpy" and not seen:
            seen.append(os.environ.get({machine.HUGE_PAGES!r}))
sys.meta_path.insert(0, Spy())
import {module}
import numpy
print(seen)
"""
    _config(tmp_path, OFF)
    assert _process(code, tmp_path) == "['0']"


def test_every_package_built_on_apex_reads_the_settings_first(tmp_path: Path) -> None:
    # Any installed package that plugs in to APEX: its modules may import NumPy first.
    packages = {
        e.module.split(".")[0] for e in entry_points() if e.group.startswith("apex.")
    } - {"apex"}  # fmt: skip
    code = f"""
import os, sys
import {{}}
print("numpy" in sys.modules, os.environ.get({machine.HUGE_PAGES!r}))
"""
    if not packages:
        pytest.skip("no package built on APEX is installed")
    _config(tmp_path, OFF)
    for package in sorted(packages):
        assert _process(code.format(package), tmp_path) == "False 0", package


def test_an_update_is_the_same_bit_for_bit(tmp_path: Path) -> None:
    code = f"""
import hashlib, os, sys
import apex
import numpy as np
rng = np.random.default_rng(0)
state, predicted = rng.standard_normal((20000, 50)), rng.standard_normal((400, 50))
u, w, vt = np.linalg.svd(predicted, full_matrices=False)
out = state + state @ (vt.T @ (u.T @ predicted / (w[:, None] + 1)))
sys.stdout.write(str(os.environ.get({machine.HUGE_PAGES!r})) + " ")
sys.stdout.write(hashlib.sha256(out.tobytes()).hexdigest())
"""
    on, off = tmp_path / "on", tmp_path / "off"
    on.mkdir()
    off.mkdir()
    _config(off, OFF)
    first, second = _process(code, on).split(), _process(code, off).split()
    assert (first[0], second[0]) == ("None", "0")
    assert first[1] == second[1]


def _options(folder: Path, text: str | None) -> dict[str, str]:
    if text is not None:
        (folder / "apex").mkdir(exist_ok=True)
        (folder / "apex" / machine.OPTIONS_FILE).write_text(text, encoding="utf-8")
    return {"XDG_CONFIG_HOME": str(folder)}


@pytest.mark.parametrize(
    ("text", "kept"),
    [
        (None, None),
        ("", None),
        ("[localization]\n", None),
        ("[localization]\nkeep_taper = true\n", True),
        ("[localization]\nkeep_taper = false\n", False),
    ],
)
def test_the_machine_may_say_that_tapers_do_not_stay_in_memory(
    tmp_path: Path, text: str | None, kept: bool | None
) -> None:
    assert machine.keeps_taper(_options(tmp_path, text)) is kept


def test_an_unknown_default_is_ignored_aloud(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A newer version's entry must not stop this one."""
    text = "[later]\nx = 1\n[localization]\nkeep_taper = false\ny = 2\n"
    assert machine.keeps_taper(_options(tmp_path, text)) is False
    assert "later" in caplog.text
    assert "localization.y" in caplog.text


@pytest.mark.parametrize("text", ["localization = 1", "[localization]\nkeep_taper = 0", "x = ["])
def test_a_wrong_default_is_refused(tmp_path: Path, text: str) -> None:
    with pytest.raises(ValueError, match=machine.OPTIONS_FILE):
        machine.keeps_taper(_options(tmp_path, text))


def test_the_options_file_does_not_disturb_the_settings_file(tmp_path: Path) -> None:
    environ = _config(tmp_path, OFF)
    _options(tmp_path, "[localization]\nkeep_taper = false\n")
    machine.apply(environ)
    assert environ[machine.HUGE_PAGES] == "0"
