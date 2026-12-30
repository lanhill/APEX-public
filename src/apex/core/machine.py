"""Settings of the machine APEX runs on, applied before NumPy is imported.

An optional file, ``$XDG_CONFIG_HOME/apex/machine.toml`` (``~/.config/apex/machine.toml`` by
default), holds what is true of one machine and not of a case, a run or a user's work::

    [numpy]
    huge_pages = false

``huge_pages = false`` sets ``NUMPY_MADVISE_HUGEPAGE=0``: NumPy then stops asking Linux for
2 MB pages for its large arrays. Where the free memory is fragmented, the kernel stops the
process at each such request to look for one, mostly in vain, and the time lost counts as
memory pressure (``compact_fail`` close to ``compact_stall``, both large, in
``/proc/vmstat``). On any other machine the setting only costs time: ensemble updates were
measured 10 to 30 % slower and the filling of large arrays about twice as slow. So it is off
unless the file says so. The results are the same, bit for bit.

NumPy reads the variable once, when it is first imported. ``apex/__init__.py`` therefore
calls :func:`apply` first of all, and every package built on APEX imports ``apex`` in its own
``__init__.py``, so the commands, the service and the workers have the variable before NumPy;
the processes they start on the same machine inherit it. It is never sent to another machine,
which has a file of its own or none. A script that imports NumPy before ``apex`` is itself too
late; set the variable in its environment. A variable already set is never changed.

**Defaults of the machine** are in a file of their own beside it, ``machine-options.toml``::

    [localization]
    keep_taper = false

This is the default of the localization option of this name (:func:`keeps_taper`): with
``false`` a taper computed from the prior is computed again at every update instead of staying
in memory, with ``true`` it stays whatever its size. A configuration that gives the option
itself is followed. The file is
separate because ``machine.toml`` is strict: versions of APEX that know ``[numpy]`` alone
would refuse to start. For the same reason an entry this version does not know is ignored
here, with a warning.

This module uses the standard library alone: anything else could import NumPy.
"""

import functools
import logging
from collections.abc import MutableMapping
from pathlib import Path
from typing import Any

#: The variable NumPy reads at its import: ``0``, no huge pages; ``1``, its default on Linux.
HUGE_PAGES = "NUMPY_MADVISE_HUGEPAGE"

#: The machine's defaults of options, beside ``machine.toml``.
OPTIONS_FILE = "machine-options.toml"

_LOG = logging.getLogger(__name__)


def machine_file(environ: MutableMapping[str, str]) -> Path | None:
    """Return where this machine's settings are, or ``None`` without a home folder."""
    base = environ.get("XDG_CONFIG_HOME", "")
    if base and Path(base).is_absolute():  # the XDG specification: a relative one is ignored
        return Path(base) / "apex" / "machine.toml"
    try:
        return Path.home() / ".config" / "apex" / "machine.toml"
    except RuntimeError:  # no home folder: a container, a service without HOME
        return None


def _read(path: Path) -> dict[str, Any] | None:
    """Return a settings file's tables, or ``None`` if there is no such file.

    Raises
    ------
    ValueError
        If the file is there but cannot be read or is not valid TOML.
    """
    try:
        path.stat()
    except OSError:
        return None  # none, or in a folder this user may not enter (another's home): not asked for
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise ValueError(f"{path}: cannot be read: {error}") from error
    import tomllib  # only where there is a file to read: every import of apex comes here

    try:
        return tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        raise ValueError(f"{path}: not valid TOML: {error}") from error


@functools.cache  # once per process: a study builds many methods
def _warn_unknown(path: Path, names: tuple[str, ...]) -> None:
    _LOG.warning("%s: ignored, not known to this version of APEX: %s", path, ", ".join(names))


def keeps_taper(environ: MutableMapping[str, str]) -> bool | None:
    """Return whether this machine keeps a localization's taper in memory by default.

    ``[localization] keep_taper`` in ``machine-options.toml``; ``None`` if it does not say.

    Raises
    ------
    ValueError
        If the file is there but cannot be read, is not valid TOML, or ``keep_taper`` is not a
        boolean.
    """
    settings_file = machine_file(environ)
    if settings_file is None:
        return None
    path = settings_file.with_name(OPTIONS_FILE)
    settings = _read(path)
    if settings is None:
        return None
    localization = settings.pop("localization", {})
    keep = localization.pop("keep_taper", None) if isinstance(localization, dict) else 0
    if keep is not None and not isinstance(keep, bool):
        raise ValueError(f"{path}: [localization] keep_taper must be true or false")
    unknown = (*settings, *(f"localization.{name}" for name in localization))
    if unknown:
        _warn_unknown(path, unknown)
    return keep


def apply(environ: MutableMapping[str, str]) -> None:
    """Set in ``environ`` what the machine's settings file asks for, if there is one.

    The file is not read when the variable is set already: a process a running job starts
    keeps what the job started with, whatever has become of the file since.

    Raises
    ------
    ValueError
        If the file is there but cannot be read, is not valid TOML or holds anything but ``[numpy]
        huge_pages``, a boolean: a setting would otherwise be ignored in silence.
    """
    if HUGE_PAGES in environ:
        return
    path = machine_file(environ)
    if path is None:
        return
    settings = _read(path)
    if settings is None:
        return
    numpy = settings.pop("numpy", {})
    huge_pages = numpy.pop("huge_pages", True) if isinstance(numpy, dict) else None
    if settings or numpy or not isinstance(huge_pages, bool):
        raise ValueError(f"{path}: only [numpy] huge_pages = true or false may be given")
    if not huge_pages:
        environ[HUGE_PAGES] = "0"
