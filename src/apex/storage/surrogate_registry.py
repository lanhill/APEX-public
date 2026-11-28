"""The model registry: a surrogate's versions, never changed in place.

Layout, under the registry's root::

    <name>/
        registry.json      {"current": "v2", "versions": {"v1": {...}, "v2": {...}}}
        registry.lock      held while a version is added (flock: a local disk)
        versions/v<n>/     a complete build directory (model/surrogate.json, ...), plus
            lineage.json   its parent, the runs it added, their sources, its gate

A version is written into a temporary folder and renamed into place; ``registry.json`` is
replaced atomically. Workflows name a model by its version's ``model/surrogate.json``, so a
new version never changes a running workflow's model.
"""

import fcntl
import json
import os
import re
import shutil
import uuid
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

#: A model's name: a plain folder name.
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")

REGISTRY = "registry.json"
LOCK = "registry.lock"
VERSIONS = "versions"
LINEAGE = "lineage.json"


@dataclass(frozen=True)
class Version:
    """One registered version.

    Attributes
    ----------
    name
        ``v<n>``.
    path
        Its build directory.
    record
        Its entry in ``registry.json``: ``status`` (``promoted`` or ``failed``), ``created``,
        ``parent``, ``runs`` (its runs' count), ``added`` (runs new since the parent).
    """

    name: str
    path: Path
    record: Mapping[str, Any]

    @property
    def model_file(self) -> Path:
        """The version's surrogate manifest, for a workflow's ``[surrogate] model_file``."""
        return self.path / "model" / "surrogate.json"


class SurrogateRegistry:
    """The versions of one model under ``root/<name>/``.

    Raises
    ------
    ValueError
        If ``name`` is not a plain folder name.
    """

    def __init__(self, root: Path, name: str) -> None:
        if not _NAME.fullmatch(name):
            raise ValueError(f"a model's name is a plain folder name, got {name!r}")
        self.root = Path(root)
        self.name = name
        self.folder = self.root / name

    def _document(self) -> dict[str, Any]:
        path = self.folder / REGISTRY
        if not path.is_file():
            return {"current": None, "versions": {}}
        document: dict[str, Any] = json.loads(path.read_text())
        return document

    def versions(self) -> list[Version]:
        """Return every version, oldest first."""
        document = self._document()
        names = sorted(document["versions"], key=lambda v: int(v[1:]))
        return [Version(v, self.folder / VERSIONS / v, document["versions"][v]) for v in names]

    def current(self) -> Version | None:
        """Return the promoted version workflows take, or ``None`` before the first."""
        document = self._document()
        name = document.get("current")
        if name is None:
            return None
        return Version(name, self.folder / VERSIONS / name, document["versions"][name])

    @contextmanager
    def locked(self) -> Iterator[None]:
        """Hold the registry's lock (one update at a time; a local disk's flock)."""
        self.folder.mkdir(parents=True, exist_ok=True)
        with (self.folder / LOCK).open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    def add(self, build_dir: Path, lineage: Mapping[str, Any], *, promote: bool) -> Version:
        """Copy a finished build in as the next version; promote it to current if asked.

        Call under :meth:`locked`. A failed version is kept, marked ``failed``, and
        ``current`` does not move.
        """
        document = self._document()
        number = 1 + max((int(v[1:]) for v in document["versions"]), default=0)
        name = f"v{number}"
        versions = self.folder / VERSIONS
        versions.mkdir(parents=True, exist_ok=True)
        temporary = versions / f".{name}.{uuid.uuid4().hex}"
        shutil.copytree(build_dir, temporary, ignore=shutil.ignore_patterns(
            "simulations", "run.lock", "*.lock"))  # fmt: skip
        record = {
            "status": "promoted" if promote else "failed",
            "created": datetime.now(UTC).isoformat(timespec="seconds"),
            **{k: v for k, v in lineage.items() if k in ("parent", "runs", "added", "passed")},
        }
        (temporary / LINEAGE).write_text(json.dumps(dict(lineage), indent=1, sort_keys=True))
        os.rename(temporary, versions / name)
        document["versions"][name] = record
        if promote:
            document["current"] = name
        staged = self.folder / f".{REGISTRY}.{uuid.uuid4().hex}"
        staged.write_text(json.dumps(document, indent=1, sort_keys=True))
        os.replace(staged, self.folder / REGISTRY)
        return Version(name, versions / name, record)
