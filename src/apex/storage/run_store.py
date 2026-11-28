"""The run store: simulator runs of expensive models, kept for reuse.

Layout, under the store's root::

    <stack_id>/runs/<aa>/<input_digest>/
        meta.json      StoredRunMeta
        inputs.npz     the simulator's inputs: one array per state variable, as it got them
        files/         the run's stored files (the summary files: tier T1)

``stack_id`` names the simulator stack (computed by :func:`apex.services.run_store
.stack_identity`), ``input_digest`` the member's inputs (:func:`input_digest`), and ``aa``
is the digest's first two characters, so that no folder holds too many entries. A run is
written into a temporary folder beside the runs and then renamed into place, so readers
never see half a run, and concurrent writers of the same run need no lock: the first rename
wins, and the others are discarded. Runs are never rewritten, which is what lets two copies
of a store be mirrored without conflicts (§3).
"""

import hashlib
import io
import json
import os
import re
import shutil
import uuid
import zipfile
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from apex.domain.run_store import DIGEST as _DIGEST
from apex.domain.run_store import StoredRunMeta as StoredRunMeta  # re-exported
from apex.domain.run_store import input_digest as input_digest  # re-exported

#: A stored file's name: no folders, nothing hidden.
_FILE_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.+-]*")

#: The file marking a run store's root: deck digests skip such a folder.
STORE_MARKER = ".apex-runstore"

META = "meta.json"
INPUTS = "inputs.npz"
FILES = "files"


@dataclass(frozen=True)
class StoredRun:
    """A run in the store.

    Attributes
    ----------
    meta
        Its description.
    path
        Its folder.
    """

    meta: StoredRunMeta
    path: Path

    @property
    def case(self) -> Path:
        """The stored case path without extension, for a simulator's ``read``."""
        return self.path / FILES / self.meta.case_name

    def inputs(self) -> dict[str, NDArray[np.float64]]:
        """Return the simulator's inputs, ``{name: (size,)}``."""
        with np.load(self.path / INPUTS, allow_pickle=False) as arrays:
            return {name: np.asarray(arrays[name], dtype=np.float64) for name in arrays.files}


class HalfMirroredRun(OSError):
    """A run's folder holds part of the run without its ``meta.json``.

    A mirror into the store was interrupted, or is copying it now: running the mirror again
    completes it.
    """


class RunStore:
    """The runs kept under ``root``.

    Parameters
    ----------
    root
        The store's folder (created when the first run is put).
    """

    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def _folder(self, stack_id: str, digest: str) -> Path:
        for value, name in ((stack_id, "stack_id"), (digest, "input_digest")):
            if not _DIGEST.fullmatch(value):
                raise ValueError(f"{name} must be a SHA-256 in hexadecimal, got {value!r}")
        return self.root / stack_id / "runs" / digest[:2] / digest

    def has(self, stack_id: str, input_digest: str) -> bool:
        """Return whether the store holds this run."""
        return (self._folder(stack_id, input_digest) / META).is_file()

    def get(self, stack_id: str, input_digest: str) -> StoredRun | None:
        """Return the stored run, or ``None``."""
        folder = self._folder(stack_id, input_digest)
        if not (folder / META).is_file():
            return None
        return StoredRun(StoredRunMeta.model_validate_json((folder / META).read_text()), folder)

    def iter(self, stack_id: str) -> Iterator[StoredRun]:
        """Yield the stack's runs, in the order of their input digests."""
        if not _DIGEST.fullmatch(stack_id):
            raise ValueError(f"stack_id must be a SHA-256 in hexadecimal, got {stack_id!r}")
        runs = self.root / stack_id / "runs"
        if not runs.is_dir():
            return
        for meta in sorted(runs.glob(f"*/*/{META}")):
            yield StoredRun(StoredRunMeta.model_validate_json(meta.read_text()), meta.parent)

    def contents_digest(self) -> str:
        """Return a digest of the runs the store holds (their keys), every stack's.

        A build from the store (plan ``store``) is named by it, so a store that grew is
        another build's.
        """
        digest = hashlib.sha256(b"apex-run-store-contents-1\0")
        if self.root.is_dir():
            for meta in sorted(self.root.glob(f"*/runs/*/*/{META}")):
                stack = meta.parent.parent.parent.parent.name
                digest.update(f"{stack}/{meta.parent.name}\0".encode())
        return digest.hexdigest()

    def put(
        self,
        meta: StoredRunMeta,
        inputs: Mapping[str, NDArray[np.generic]],
        files: Sequence[Path],
    ) -> Path:
        """Store a run and return its folder; a run already stored is left as it is.

        ``files`` are copied into the run's ``files/``, under their own names, whose stem
        must be ``meta.case_name`` (the case's summary files, say). Each file and folder is
        flushed to disk before the rename, so a run that is there is whole after a crash.
        The inputs must be the ones ``meta.input_digest`` names.

        Raises
        ------
        ValueError
            If the inputs do not have the digest, a file is missing, a name is not a plain
            file name of the case, or two files share a name.
        """
        folder = self._folder(meta.stack_id, meta.input_digest)
        if (folder / META).is_file():
            return folder
        if input_digest(inputs, meta.stop_at) != meta.input_digest:
            raise ValueError("the inputs do not have the digest the run's meta names")
        names = [Path(f).name for f in files]
        if len(set(names)) != len(names):
            raise ValueError(f"two stored files share a name: {sorted(names)}")
        for path, name in zip(files, names, strict=True):
            if not Path(path).is_file():
                raise ValueError(f"no such file to store: {path}")
            if not _FILE_NAME.fullmatch(name) or Path(name).stem != meta.case_name:
                raise ValueError(f"{name!r} is not a file of the case {meta.case_name!r}")
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / STORE_MARKER).touch(exist_ok=True)
        temporary = self.root / meta.stack_id / "tmp" / uuid.uuid4().hex
        (temporary / FILES).mkdir(parents=True)
        try:
            _write_inputs(temporary / INPUTS, inputs)
            for path, name in zip(files, names, strict=True):
                shutil.copyfile(path, temporary / FILES / name)
                _flush(temporary / FILES / name)
            (temporary / META).write_text(json.dumps(meta.model_dump(mode="json"), indent=1))
            for written in (temporary / META, temporary / FILES, temporary):
                _flush(written)
            folder.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.rename(temporary, folder)
            except OSError as error:
                if not (folder / META).is_file():
                    if folder.is_dir():
                        raise HalfMirroredRun(
                            f"{folder} holds part of this run without its meta.json: a mirror "
                            "into the store is incomplete or copying it now; run the mirror "
                            "again (it completes the run)"
                        ) from error
                    raise  # not another writer's rename: a real failure
            else:
                _flush(folder.parent)
        finally:
            shutil.rmtree(temporary, ignore_errors=True)
        return folder


def _flush(path: Path) -> None:
    """Flush a file or folder to disk (``fsync``)."""
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _write_inputs(path: Path, inputs: Mapping[str, NDArray[np.generic]]) -> None:
    """Write the inputs as an ``.npz`` (deflated), any variable name allowed, then flush it.

    Not ``numpy.savez_compressed(path, **inputs)``: a variable named ``file`` would clash
    with its first argument.
    """
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, value in inputs.items():
            buffer = io.BytesIO()
            np.save(buffer, np.ascontiguousarray(value, dtype=np.float64), allow_pickle=False)
            # A fixed date: the same inputs give the same bytes, whoever stored them.
            entry = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            entry.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(entry, buffer.getvalue())
    _flush(path)
