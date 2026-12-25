"""On-disk layout of a surrogate build and of its checks.

::

    runs/<name>/
      config.json          the resolved SurrogateConfig
      state.json           the build's fingerprint, its streams' states, complete
      provenance.json      APEX version and commit, libraries, host, input hashes
      design.npz           the design: plan, member ids and inputs (state space) of the
                           held-out and the training runs (and, for plan "run", their outputs;
                           with [design] coarse_only, the coarse-only members')
      members/member_<id>.npz   one finished full run: values (n_keys,), seconds
      snapshots.jsonl      one line per finished member: ok, or failed with its message
      snapshots.npz        the assembled SnapshotSet (the surrogate's inputs, the outputs)
      fields_connectivity.npz   the first run's mesh and cell graph, for a plugin with
                           ``uses_connectivity`` when its simulator's reader gives them
                           (``apex.domain.cell_graph.cell_graph_arrays``)
      active_cells/        the active cells of the runs whose state fields were read, a file
                           per distinct set of them
      reference_pack/      what the runs whose state fields were read shared, for the model's
                           reference pack (``simulation.reference_pack``)
      simulations/member_<id>/   the simulator's work directories ([output] keep_simulations)
      coarse/              the coarse stack's runs ([coarse]; the coarse-only members too),
                           laid out as members/, snapshots.jsonl, simulations/
      model/surrogate.json, model/surrogate.npz   the fitted surrogate (storage/surrogate_files)
      model/surrogate.reference_pack.npz   its reference pack, when the runs gave one
      gate.json            the gate's verdict on the held-out runs (validated by folds: the
                           pooled verdict on every run's out-of-fold prediction)
      folds/fold_<k>.npz   validated by folds: fold k's out-of-fold
                           predictions, saved as it ends (a resume fits only the others)
      folds.json           validated by folds: K, the split's seed, each fold's runs and gate
      summary.json         what the build did (the summarizer reads it)
      events.jsonl         structured log
      run.lock             one process per directory
      checks/<id>/         apex surrogate check: check.json, gate.json, design.npz,
                           members/, snapshots.jsonl, simulations/, run.lock

Every file is written to a temporary name and renamed, so an interrupted build never leaves
a partial member that a resume would take as finished. A resume runs only the members
without a file in ``members/`` and not recorded as failed in ``snapshots.jsonl``. A
successful member is saved by the worker that ran it as soon as it finishes; failures are
journalled by the main process when the batch's ``run_all`` returns, so a member that failed
in a batch interrupted before then is run again on resume.
"""

import json
import os
import shutil
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from apex.core.errors import ConfigError
from apex.domain.case_state import CaseMesh
from apex.domain.cell_graph import CellGraph, cell_graph_from_arrays
from apex.domain.observations import DataKey
from apex.domain.state import StateLayout, StateVariable
from apex.domain.surrogate import (
    SnapshotProvenance,
    SnapshotSet,
    key_document,
    one_value_each,
)

MODEL = Path("model") / "surrogate.json"
SNAPSHOTS = "snapshots.npz"
JOURNAL = "snapshots.jsonl"
DESIGN = "design.npz"
GATE = "gate.json"
SUMMARY = "summary.json"
CHECK = "check.json"
FIELDS_CONNECTIVITY = "fields_connectivity.npz"
#: The active cells of the runs whose fields were read (``simulation.state_fields``).
ACTIVE_CELLS = "active_cells"
#: The record of those runs for the model's reference pack (``simulation.reference_pack``).
PACK_RECORD = "reference_pack"
FAILED_MARKER = "APEX_FAILED"
#: A build validated by folds: each fold's out-of-fold predictions
#: (``folds/fold_<k>.npz``, a resume reads them) and the folds' record (``folds.json``).
FOLDS = "folds"
FOLDS_RECORD = "folds.json"

#: What ``state.json`` names a build or a check by.
BUILD_FINGERPRINT = "surrogate_fingerprint"
CHECK_FINGERPRINT = "surrogate_check_fingerprint"


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


#: What reading a file that is not a whole ``.npz`` of ours raises (cut short, empty, a
#: ``.npy``: no context manager).
_UNREADABLE = (OSError, KeyError, ValueError, TypeError, EOFError, zipfile.BadZipFile)


def _save_npz(path: Path, arrays: Mapping[str, NDArray[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.npz")
    payload: dict[str, Any] = dict(arrays)
    np.savez(temporary, **payload)
    os.replace(temporary, path)


@dataclass(frozen=True)
class MemberRecord:
    """One finished member of a design, from the journal and ``members/``."""

    member_id: int
    ok: bool
    seconds: float | None = None
    message: str | None = None


@dataclass(frozen=True)
class StoredDesign:
    """A design as ``design.npz`` holds it.

    Attributes
    ----------
    plan
        ``prior``, ``lhs``, ``file`` or ``run`` (a check's: ``prior`` or ``posterior``).
    held_out_ids, training_ids
        The members of each set.
    held_out, training
        ``{variable: (size, n)}`` in state space.
    held_out_outputs, training_outputs
        For plan ``run``: the stored forecasts ``(n_keys, n)``; else ``None``.
    failed_ids
        For plan ``run``: the members whose stored forecasts are not finite (left out).
    coarse_only_ids, coarse_only
        The members run on the coarse stack only (``[design] coarse_only``) and their
        inputs ``{variable: (size, n)}``; ``()`` and ``None`` without them.
    calibration_ids, calibration, calibration_outputs
        The calibration runs of the surrogate's spread (``[design] calibration``): their
        members, inputs ``{variable: (size, n)}`` and, for plan ``run``, stored forecasts
        ``(n_keys, n)``; ``()`` and ``None`` without them.
    """

    plan: str
    held_out_ids: tuple[int, ...]
    training_ids: tuple[int, ...]
    held_out: Mapping[str, NDArray[np.float64]]
    training: Mapping[str, NDArray[np.float64]]
    held_out_outputs: NDArray[np.float64] | None = None
    training_outputs: NDArray[np.float64] | None = None
    failed_ids: tuple[int, ...] = ()
    coarse_only_ids: tuple[int, ...] = ()
    coarse_only: Mapping[str, NDArray[np.float64]] | None = None
    calibration_ids: tuple[int, ...] = ()
    calibration: Mapping[str, NDArray[np.float64]] | None = None
    calibration_outputs: NDArray[np.float64] | None = None


#: Where the job service places builds it is given without a folder
#: (decision 2): ``<root>/surrogates/<name>/<id>``.
SERVICE_FOLDER = "surrogates"


class SurrogateDirectory:
    """A surrogate build's (or check's) directory (module docstring)."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    @property
    def members(self) -> Path:
        """Where finished members are saved."""
        return self.path / "members"

    @property
    def model(self) -> Path:
        """The fitted surrogate's manifest."""
        return self.path / MODEL

    # ---------------------------------------------------------------- state

    def read_state(self) -> dict[str, Any]:
        """Return ``state.json`` (empty if there is none)."""
        path = self.path / "state.json"
        if not path.exists():
            return {}
        state: dict[str, Any] = json.loads(path.read_text())
        return state

    def write_state(self, **fields: Any) -> None:  # noqa: ANN401 (JSON values)
        """Merge ``fields`` into ``state.json``."""
        state = self.read_state()
        state.update(fields)
        _write_text(self.path / "state.json", json.dumps(state, indent=2, sort_keys=True))

    @staticmethod
    def holds_build(path: Path) -> bool:
        """Whether ``path`` holds a surrogate build."""
        state = Path(path) / "state.json"
        return state.is_file() and BUILD_FINGERPRINT in json.loads(state.read_text())

    def open(
        self,
        *,
        kind: str,
        config_text: str,
        fingerprint: str,
        parts: Mapping[str, str] | None = None,
    ) -> bool:
        """Create the directory, or check that an existing one is this build (or check).

        ``kind`` is :data:`BUILD_FINGERPRINT` or :data:`CHECK_FINGERPRINT`; ``parts`` what
        the fingerprint is made of, saved so that a refusal names what differs. Returns
        whether it existed (resumed).

        Raises
        ------
        ConfigError
            If it holds another build (or check), or anything else.
        """
        state = self.read_state()
        if state:
            if state.get(kind) != fingerprint:
                saved = state.get("fingerprint_parts") or {}
                differ = sorted(
                    name for name in set(saved) | set(parts or {})
                    if saved.get(name) != (parts or {}).get(name)
                )  # fmt: skip
                what = f" ({', '.join(differ)} differ)" if saved and parts and differ else ""
                raise ConfigError(
                    f"{self.path} holds a surrogate build or check of other runs{what}; "
                    "choose another name or output_dir, or delete it to start again: "
                    f"rm -r '{self.path}'"
                )
            return True
        if self.path.is_dir() and any(e.name != "run.lock" for e in self.path.iterdir()):
            raise ConfigError(f"{self.path} is not empty and holds no surrogate build")
        self.members.mkdir(parents=True, exist_ok=True)
        _write_text(self.path / "config.json", config_text)
        self.write_state(**{kind: fingerprint}, fingerprint_parts=dict(parts or {}))
        return False

    def write_config(self, text: str) -> None:
        """Replace ``config.json`` atomically."""
        _write_text(self.path / "config.json", text)

    def write_json(self, name: str, content: Mapping[str, Any]) -> Path:
        """Write ``<name>`` (a ``.json`` file name) in the directory."""
        path = self.path / name
        _write_text(path, json.dumps(content, indent=2, default=str) + "\n")
        return path

    def read_json(self, name: str) -> dict[str, Any] | None:
        """Return ``<name>``'s content, or ``None`` if it is missing."""
        path = self.path / name
        if not path.is_file():
            return None
        content: dict[str, Any] = json.loads(path.read_text())
        return content

    # ---------------------------------------------------------------- design

    def save_design(self, design: StoredDesign, layout: StateLayout) -> None:
        """Write ``design.npz`` (variables by their position in ``layout``)."""
        arrays: dict[str, NDArray[Any]] = {
            "plan": np.array(design.plan),
            "variables": np.array(layout.names),
            "held_out_ids": np.asarray(design.held_out_ids, dtype=np.int64),
            "training_ids": np.asarray(design.training_ids, dtype=np.int64),
            "failed_ids": np.asarray(design.failed_ids, dtype=np.int64),
        }
        for i, name in enumerate(layout.names):
            arrays[f"held_out_{i}"] = np.ascontiguousarray(design.held_out[name])
            arrays[f"training_{i}"] = np.ascontiguousarray(design.training[name])
        if design.held_out_outputs is not None and design.training_outputs is not None:
            arrays["held_out_outputs"] = design.held_out_outputs
            arrays["training_outputs"] = design.training_outputs
        if design.coarse_only_ids and design.coarse_only is not None:
            # Only when there are some: designs without them keep their files' bytes.
            arrays["coarse_only_ids"] = np.asarray(design.coarse_only_ids, dtype=np.int64)
            for i, name in enumerate(layout.names):
                arrays[f"coarse_only_{i}"] = np.ascontiguousarray(design.coarse_only[name])
        if design.calibration_ids and design.calibration is not None:
            # Likewise: designs without calibration runs keep their files' bytes.
            arrays["calibration_ids"] = np.asarray(design.calibration_ids, dtype=np.int64)
            for i, name in enumerate(layout.names):
                arrays[f"calibration_{i}"] = np.ascontiguousarray(design.calibration[name])
            if design.calibration_outputs is not None:
                arrays["calibration_outputs"] = design.calibration_outputs
        _save_npz(self.path / DESIGN, arrays)

    def load_connectivity(self) -> tuple[CaseMesh, CellGraph] | None:
        """Return the runs' mesh and cell graph (``fields_connectivity.npz``), or ``None``.

        Raises
        ------
        ConfigError
            If the file is there but not a cell graph's.
        """
        path = self.path / FIELDS_CONNECTIVITY
        if not path.is_file():
            return None
        try:
            with np.load(path, allow_pickle=False) as data:
                return cell_graph_from_arrays({name: data[name] for name in data.files})
        except (OSError, ValueError) as error:
            raise ConfigError(f"cannot read {path}: {error}") from error

    def load_design(self) -> StoredDesign | None:
        """Return the saved design, or ``None`` if it has not been drawn.

        Raises
        ------
        ConfigError
            If its file cannot be read.
        """
        path = self.path / DESIGN
        if not path.is_file():
            return None
        try:
            return self._read_design(path)
        except _UNREADABLE as error:
            raise ConfigError(
                f"cannot read the design {path}: {type(error).__name__}: {error}"
            ) from error

    @staticmethod
    def _read_design(path: Path) -> StoredDesign:
        with np.load(path, allow_pickle=False) as data:
            names = [str(n) for n in data["variables"]]
            outputs = "held_out_outputs" in data.files
            only = "coarse_only_ids" in data.files
            calibrated = "calibration_ids" in data.files
            return StoredDesign(
                plan=str(data["plan"]),
                held_out_ids=tuple(int(i) for i in data["held_out_ids"]),
                training_ids=tuple(int(i) for i in data["training_ids"]),
                held_out={
                    n: np.ascontiguousarray(data[f"held_out_{i}"]) for i, n in enumerate(names)
                },
                training={
                    n: np.ascontiguousarray(data[f"training_{i}"]) for i, n in enumerate(names)
                },
                held_out_outputs=np.ascontiguousarray(data["held_out_outputs"])
                if outputs
                else None,
                training_outputs=np.ascontiguousarray(data["training_outputs"])
                if outputs
                else None,
                failed_ids=tuple(int(i) for i in data["failed_ids"]),
                coarse_only_ids=tuple(int(i) for i in data["coarse_only_ids"]) if only else (),
                coarse_only={
                    n: np.ascontiguousarray(data[f"coarse_only_{i}"]) for i, n in enumerate(names)
                }
                if only
                else None,
                calibration_ids=tuple(int(i) for i in data["calibration_ids"])
                if calibrated
                else (),
                calibration={
                    n: np.ascontiguousarray(data[f"calibration_{i}"]) for i, n in enumerate(names)
                }
                if calibrated
                else None,
                calibration_outputs=np.ascontiguousarray(data["calibration_outputs"])
                if "calibration_outputs" in data.files
                else None,
            )

    # ---------------------------------------------------------------- members

    def member_file(self, member_id: int) -> Path:
        """File of one finished member."""
        return self.members / f"member_{member_id}.npz"

    def simulation_dir(self, member_id: int) -> Path:
        """Work directory of one member's run."""
        return self.path / "simulations" / f"member_{member_id}"

    def save_member(self, member_id: int, values: NDArray[np.float64], seconds: float) -> None:
        """Save one member's outputs ``(n_keys,)`` atomically."""
        _save_npz(
            self.member_file(member_id),
            {"values": np.asarray(values, dtype=np.float64), "seconds": np.array(seconds)},
        )

    def load_member(self, member_id: int) -> tuple[NDArray[np.float64], float] | None:
        """Return one member's outputs and run time, or ``None`` if it has not finished."""
        path = self.member_file(member_id)
        if not path.is_file():
            return None
        with np.load(path, allow_pickle=False) as data:
            return np.ascontiguousarray(data["values"], dtype=np.float64), float(data["seconds"])

    # ---------------------------------------------------------------- folds (rev. 6)

    def fold_file(self, fold: int) -> Path:
        """Return fold ``fold``'s file of out-of-fold predictions."""
        return self.path / FOLDS / f"fold_{fold}.npz"

    def save_fold(
        self,
        fold: int,
        key: str,
        predicted: NDArray[np.float64],
        fields: Mapping[str, NDArray[np.float64]],
        fit_seconds: float,
        prediction_seconds: float,
        residuals: NDArray[np.float64],
    ) -> None:
        """Save one fold's out-of-fold predictions atomically, under ``key``.

        ``residuals`` ``(n_fold,)``: the fold's runs' projection residuals under its model.

        ``key`` names what the predictions were made of (the plugin, its options, the
        snapshots, the fold's runs and generator): :meth:`load_fold` returns them only for
        the same key, so a changed plugin or split fits the fold again.
        """
        arrays: dict[str, NDArray[Any]] = {
            "key": np.array(key),
            "predicted": np.ascontiguousarray(predicted, dtype=np.float64),
            "field_names": np.array(json.dumps(sorted(fields))),
            "fit_seconds": np.array(fit_seconds),
            "prediction_seconds": np.array(prediction_seconds),
            "residuals": np.ascontiguousarray(residuals, dtype=np.float64),
        }
        for i, name in enumerate(sorted(fields)):
            arrays[f"field_{i}"] = np.ascontiguousarray(fields[name], dtype=np.float64)
        _save_npz(self.fold_file(fold), arrays)

    def load_fold(
        self, fold: int, key: str
    ) -> (
        tuple[
            NDArray[np.float64], dict[str, NDArray[np.float64]], float, float, NDArray[np.float64]
        ]
        | None
    ):
        """Return a fold's saved predictions, fields, times and residuals; ``None`` if absent.

        Returns ``None`` too for a fold saved under another ``key`` (:meth:`save_fold`).
        """
        path = self.fold_file(fold)
        if not path.is_file():
            return None
        with np.load(path, allow_pickle=False) as data:
            if str(data["key"]) != key:
                return None
            names = json.loads(str(data["field_names"]))
            return (
                np.ascontiguousarray(data["predicted"], dtype=np.float64),
                {n: np.ascontiguousarray(data[f"field_{i}"]) for i, n in enumerate(names)},
                float(data["fit_seconds"]),
                float(data["prediction_seconds"]),
                np.ascontiguousarray(data["residuals"], dtype=np.float64),
            )

    def prune_folds(self, folds: int) -> None:
        """Remove the fold files of folds ``folds`` and above (left by a larger K)."""
        folder = self.path / FOLDS
        if not folder.is_dir():
            return
        for path in folder.glob("fold_*.npz"):
            number = path.stem.removeprefix("fold_")
            if number.isdigit() and int(number) >= folds:
                path.unlink(missing_ok=True)

    def record(self, records: Sequence[MemberRecord]) -> None:
        """Append members' outcomes to ``snapshots.jsonl`` (one line each, flushed).

        A last line torn by an interruption is ended first, so the new lines stay whole
        (the torn one is skipped by :meth:`journal`).
        """
        if not records:
            return
        lines = "".join(
            json.dumps({"member": r.member_id, "ok": r.ok, "seconds": r.seconds,
                        "message": r.message}) + "\n"
            for r in records
        )  # fmt: skip
        path = self.path / JOURNAL
        if path.is_file() and path.stat().st_size:
            with path.open("rb") as existing:
                existing.seek(-1, os.SEEK_END)
                if existing.read(1) != b"\n":
                    lines = "\n" + lines
        with path.open("a", encoding="utf-8") as handle:
            handle.write(lines)
            handle.flush()
            os.fsync(handle.fileno())

    def journal(self) -> dict[int, MemberRecord]:
        """Return the journal's last record per member (a torn last line is left out)."""
        path = self.path / JOURNAL
        found: dict[int, MemberRecord] = {}
        if not path.is_file():
            return found
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue  # interrupted while writing: that member is run again
            member = int(row["member"])
            found[member] = MemberRecord(member, bool(row["ok"]), row.get("seconds"),
                                         row.get("message"))  # fmt: skip
        return found

    def mark_failed(self, member_id: int, message: str) -> None:
        """Mark a failed member's work directory, if it has one."""
        folder = self.simulation_dir(member_id)
        if folder.is_dir():
            (folder / FAILED_MARKER).write_text(message + "\n", encoding="utf-8")

    def prune_simulations(self, keep: str) -> None:
        """Remove work directories: every one (``none``), or those not failed (``failed``)."""
        root = self.path / "simulations"
        if keep == "all" or not root.is_dir():
            return
        for folder in root.iterdir():
            if keep == "none" or not (folder / FAILED_MARKER).exists():
                shutil.rmtree(folder, ignore_errors=True)

    # ---------------------------------------------------------------- snapshots

    def save_snapshots(self, snapshots: SnapshotSet) -> Path:
        """Write ``snapshots.npz``: everything :func:`load_snapshots` needs."""
        layout = [
            {"name": v.name, "size": v.size, "lower": v.lower, "upper": v.upper,
             "grid": None if v.grid is None else list(v.grid)}
            for v in snapshots.layout.variables
        ]  # fmt: skip
        arrays: dict[str, NDArray[Any]] = {
            "layout": np.array(json.dumps(layout)),
            "keys": np.array(json.dumps([key_document(k) for k in snapshots.keys])),
            "outputs": snapshots.outputs,
            "run_ids": np.asarray(snapshots.run_ids, dtype=np.int64),
            "failed": np.asarray(snapshots.failed, dtype=np.int64),
            "provenance": np.array(snapshots.provenance.model_dump_json()),
            "digest": np.array(snapshots.digest()),
        }
        for i, variable in enumerate(snapshots.layout.variables):
            arrays[f"input_{i}"] = snapshots.inputs[variable.name]
        if snapshots.coarse_outputs is not None:
            arrays["coarse_outputs"] = snapshots.coarse_outputs
        if snapshots.fit_only_outputs is not None:
            # Absent without [case] fit_only, as in the digest.
            arrays["fit_only_keys"] = np.array(
                json.dumps([key_document(k) for k in snapshots.fit_only_keys])
            )
            arrays["fit_only_outputs"] = snapshots.fit_only_outputs
        if snapshots.coarse_only_inputs is not None and snapshots.coarse_only_outputs is not None:
            # Absent without coarse-only members ([design] coarse_only), as in the digest.
            arrays["coarse_only_outputs"] = snapshots.coarse_only_outputs
            for i, variable in enumerate(snapshots.layout.variables):
                arrays[f"coarse_only_input_{i}"] = snapshots.coarse_only_inputs[variable.name]
        if snapshots.calibration_inputs is not None and snapshots.calibration_outputs is not None:
            # Absent without calibration runs ([design] calibration), as in the digest.
            arrays["calibration_ids"] = np.asarray(snapshots.calibration_ids, dtype=np.int64)
            arrays["calibration_outputs"] = snapshots.calibration_outputs
            for i, variable in enumerate(snapshots.layout.variables):
                arrays[f"calibration_input_{i}"] = snapshots.calibration_inputs[variable.name]
        if snapshots.gradients is not None:
            # Absent without gradients, as in the digest.
            arrays["gradients"] = snapshots.gradients
        if snapshots.fields:
            # State fields, in the same file: one digest covers them.
            arrays["field_names"] = np.array(json.dumps(sorted(snapshots.fields)))
            arrays["field_times"] = np.array(json.dumps(list(snapshots.field_times)))
            for i, name in enumerate(sorted(snapshots.fields)):
                arrays[f"field_{i}"] = snapshots.fields[name]
        path = self.path / SNAPSHOTS
        _save_npz(path, arrays)
        return path


def snapshots_digest(path: Path) -> str:
    """Return the digest a ``snapshots.npz`` records, without reading its arrays.

    :func:`load_snapshots` checks it against the content.

    Raises
    ------
    ConfigError
        If the file is not one.
    """
    try:
        with np.load(path, allow_pickle=False) as data:
            return str(data["digest"])
    except _UNREADABLE as error:
        raise ConfigError(
            f"cannot read the snapshots {path}: {type(error).__name__}: {error}"
        ) from error


@dataclass(frozen=True)
class SnapshotHeader:
    """What a ``snapshots.npz`` holds, without its values (:func:`read_snapshot_header`).

    ``coarse_only`` is the number of runs on the coarse stack only, and ``field_cells`` the
    cells of each state field.
    """

    sizes: Mapping[str, int]
    keys: tuple[DataKey, ...]
    fit_only_keys: tuple[DataKey, ...]
    run_ids: tuple[int, ...]
    failed: tuple[int, ...]
    calibration_ids: tuple[int, ...]
    coarse: bool
    coarse_only: int
    field_cells: Mapping[str, int]
    field_times: tuple[str | float, ...]
    provenance: SnapshotProvenance

    @classmethod
    def of(cls, snapshots: SnapshotSet) -> "SnapshotHeader":
        """Return the header of snapshots in memory."""
        only = snapshots.coarse_only_outputs
        return cls(
            sizes={v.name: v.size for v in snapshots.layout.variables},
            keys=snapshots.keys,
            fit_only_keys=snapshots.fit_only_keys,
            run_ids=snapshots.run_ids,
            failed=snapshots.failed,
            calibration_ids=snapshots.calibration_ids,
            coarse=snapshots.coarse_outputs is not None,
            coarse_only=0 if only is None else only.shape[1],
            field_cells={name: value.shape[0] for name, value in snapshots.fields.items()},
            field_times=tuple(snapshots.field_times),
            provenance=snapshots.provenance,
        )


def read_snapshot_header(path: Path) -> SnapshotHeader:
    """Read what a ``snapshots.npz`` holds without reading its values.

    For validation and plans, which a service makes of files that may be large: shapes come from
    the arrays' own headers. The content is not checked against its digest
    (:func:`load_snapshots` does, when the build reads it).

    Raises
    ------
    ConfigError
        If the file is not one.
    """

    def keys_of(text: object) -> tuple[DataKey, ...]:
        return tuple(DataKey(t, d, i) for t, d, i in json.loads(str(text)))

    try:
        with np.load(path, allow_pickle=False) as data, zipfile.ZipFile(path) as archive:
            held = set(data.files)
            names = json.loads(str(data["field_names"])) if "field_names" in held else []
            ids = {
                name: tuple(int(i) for i in data[name]) if name in held else ()
                for name in ("run_ids", "failed", "calibration_ids")
            }
            return SnapshotHeader(
                sizes={str(v["name"]): int(v["size"]) for v in json.loads(str(data["layout"]))},
                keys=keys_of(data["keys"]),
                fit_only_keys=keys_of(data["fit_only_keys"]) if "fit_only_keys" in held else (),
                **ids,
                coarse="coarse_outputs" in held,
                coarse_only=_stored_shape(archive, "coarse_only_outputs")[1]
                if "coarse_only_outputs" in held
                else 0,
                field_cells={
                    str(n): _stored_shape(archive, f"field_{i}")[0] for i, n in enumerate(names)
                },
                field_times=tuple(json.loads(str(data["field_times"]))) if names else (),
                provenance=SnapshotProvenance.model_validate_json(str(data["provenance"])),
            )
    except _UNREADABLE as error:
        raise ConfigError(
            f"cannot read the snapshots {path}: {type(error).__name__}: {error}"
        ) from error


def _stored_shape(archive: zipfile.ZipFile, name: str) -> tuple[int, ...]:
    """Return the shape of an ``.npz`` array from its header."""
    with archive.open(f"{name}.npy") as stream:
        version = np.lib.format.read_magic(stream)
        read = (
            np.lib.format.read_array_header_1_0
            if version == (1, 0)
            else np.lib.format.read_array_header_2_0
        )
        shape: tuple[int, ...] = read(stream)[0]
    return shape


def read_snapshot_inputs(
    path: Path, header: SnapshotHeader
) -> tuple[dict[str, NDArray[np.float64]], dict[str, NDArray[np.float64]]]:
    """Return the inputs of the file's runs and of its own calibration runs, and nothing else.

    Raises
    ------
    ConfigError
        If the file is not one.
    """
    try:
        with np.load(path, allow_pickle=False) as data:
            runs = {name: data[f"input_{i}"] for i, name in enumerate(header.sizes)}
            own = {
                name: data[f"calibration_input_{i}"]
                for i, name in enumerate(header.sizes if header.calibration_ids else ())
            }
    except _UNREADABLE as error:
        raise ConfigError(
            f"cannot read the snapshots {path}: {type(error).__name__}: {error}"
        ) from error
    return runs, own


#: Values of an input compared at a time (:func:`constant_snapshot_inputs`).
_CONSTANT_BLOCK = 1 << 20


def constant_snapshot_inputs(path: Path) -> dict[str, NDArray[np.float64]]:
    """Return the inputs with one value in every run of the file: ``{variable: (size,)}``.

    An input of several values is constant when each of them is, but for round-off
    (:func:`~apex.domain.surrogate.one_value_each`). Read a block of rows at a
    time, up to the first row that varies, so that a large varying input costs little.

    Raises
    ------
    ConfigError
        If the file is not one.
    """
    found: dict[str, NDArray[np.float64]] = {}
    try:
        with np.load(path, allow_pickle=False) as data, zipfile.ZipFile(path) as archive:
            for i, variable in enumerate(json.loads(str(data["layout"]))):
                values = _constant_rows(archive, f"input_{i}")
                if values is not None:
                    found[str(variable["name"])] = values
    except _UNREADABLE as error:
        raise ConfigError(
            f"cannot read the snapshots {path}: {type(error).__name__}: {error}"
        ) from error
    return found


def _constant_rows(archive: zipfile.ZipFile, name: str) -> NDArray[np.float64] | None:
    """Return the ``(n,)`` rows' values of an ``(n, runs)`` array, ``None`` if a row varies."""
    with archive.open(f"{name}.npy") as stream:
        version = np.lib.format.read_magic(stream)
        read = (
            np.lib.format.read_array_header_1_0
            if version == (1, 0)
            else np.lib.format.read_array_header_2_0
        )
        (n_rows, n_runs), fortran, dtype = read(stream)
        if n_runs == 0:
            raise ValueError(f"{name} holds no run")
        if fortran and n_runs > 1 and n_rows > 1:  # column by column: read whole
            whole = np.frombuffer(stream.read(), dtype=dtype).reshape(n_runs, n_rows).T
            return whole[:, 0].astype(np.float64) if one_value_each(whole) else None
        firsts = []
        step = max(1, _CONSTANT_BLOCK // max(n_runs, 1))
        for start in range(0, n_rows, step):
            rows = min(step, n_rows - start)
            size = rows * n_runs * dtype.itemsize
            block = np.frombuffer(stream.read(size), dtype=dtype).reshape(rows, n_runs)
            if not one_value_each(block):
                return None
            firsts.append(block[:, 0].astype(np.float64))
    return np.concatenate(firsts) if firsts else None


def load_snapshots(path: Path) -> SnapshotSet:
    """Read a ``snapshots.npz`` written by :meth:`SurrogateDirectory.save_snapshots`.

    Raises
    ------
    ConfigError
        If the file is not one, or its content does not match its recorded digest.
    """
    try:
        with np.load(path, allow_pickle=False) as data:
            layout = StateLayout([
                StateVariable(str(v["name"]), int(v["size"]), float(v["lower"]),
                              float(v["upper"]), None if v["grid"] is None else tuple(v["grid"]))
                for v in json.loads(str(data["layout"]))
            ])  # fmt: skip
            keys = tuple(DataKey(t, d, i) for t, d, i in json.loads(str(data["keys"])))
            names = json.loads(str(data["field_names"])) if "field_names" in data.files else []
            snapshots = SnapshotSet(
                layout=layout,
                inputs={v.name: data[f"input_{i}"] for i, v in enumerate(layout.variables)},
                keys=keys,
                outputs=data["outputs"],
                run_ids=tuple(int(i) for i in data["run_ids"]),
                failed=tuple(int(i) for i in data["failed"]),
                provenance=SnapshotProvenance.model_validate_json(str(data["provenance"])),
                coarse_outputs=data["coarse_outputs"] if "coarse_outputs" in data.files else None,
                fit_only_keys=tuple(
                    DataKey(t, d, i) for t, d, i in json.loads(str(data["fit_only_keys"]))
                )
                if "fit_only_keys" in data.files
                else (),
                fit_only_outputs=data["fit_only_outputs"]
                if "fit_only_outputs" in data.files
                else None,
                coarse_only_inputs={
                    v.name: data[f"coarse_only_input_{i}"] for i, v in enumerate(layout.variables)
                }
                if "coarse_only_outputs" in data.files
                else None,
                coarse_only_outputs=data["coarse_only_outputs"]
                if "coarse_only_outputs" in data.files
                else None,
                fields={str(n): data[f"field_{i}"] for i, n in enumerate(names)},
                field_times=tuple(json.loads(str(data["field_times"]))) if names else (),
                calibration_inputs={
                    v.name: data[f"calibration_input_{i}"] for i, v in enumerate(layout.variables)
                }
                if "calibration_ids" in data.files
                else None,
                calibration_outputs=data["calibration_outputs"]
                if "calibration_ids" in data.files
                else None,
                calibration_ids=tuple(int(i) for i in data["calibration_ids"])
                if "calibration_ids" in data.files
                else (),
                gradients=data["gradients"] if "gradients" in data.files else None,
            )
            recorded = str(data["digest"])
    except _UNREADABLE as error:
        raise ConfigError(
            f"cannot read the snapshots {path}: {type(error).__name__}: {error}"
        ) from error
    if snapshots.digest() != recorded:
        raise ConfigError(f"the snapshots {path} do not match their recorded digest")
    return snapshots
