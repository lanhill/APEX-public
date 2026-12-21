"""Chosen runs of a snapshot file: the design plan ``snapshots``.

A build's ``snapshots.npz`` holds its runs after the parameterizations: the inputs the
simulator received, its values at every key, the state fields and the coarse outputs. This plan
builds a surrogate from runs named in it by id (:class:`~apex.domain.surrogate.ChosenRuns`), so
that several models learn from and are gated on exactly the same runs. Nothing is simulated,
and nothing is chosen here: an id that cannot be used is refused, never replaced.
"""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
from pydantic import ValidationError

from apex.algorithms.surrogates.designs import repeated_columns
from apex.core.errors import ConfigError, validation_problems
from apex.domain.observations import DataKey
from apex.domain.surrogate import ChosenRuns, DesignSection, SnapshotProvenance, SnapshotSet
from apex.storage.surrogate_directory import (
    SnapshotHeader,
    StoredDesign,
    SurrogateDirectory,
    load_snapshots,
    read_snapshot_header,
    read_snapshot_inputs,
    snapshots_digest,
)

if TYPE_CHECKING:
    from apex.services.surrogates import SurrogateCase

#: The plan's name.
SNAPSHOTS_PLAN = "snapshots"


def read_chosen(section: DesignSection) -> ChosenRuns:
    """Read ``[design] runs_file`` and check it against ``[design]``'s counts.

    Raises
    ------
    ConfigError
        If it cannot be read, names a run twice, or names another number of runs than
        ``training``, ``held_out``, ``coarse_only`` or ``calibration`` (when given).
    """
    assert section.runs_file is not None
    path = section.runs_file
    try:
        document = json.loads(path.read_text())
        chosen = ChosenRuns.model_validate_json(json.dumps(document))
    except ValidationError as error:
        raise ConfigError(f"[design] runs_file {path}: {validation_problems(error)}") from None
    except (OSError, ValueError) as error:
        raise ConfigError(f"cannot read [design] runs_file {path}: {error}") from None
    for name, ids, count in (
        ("training", chosen.training, section.training),
        ("held_out", chosen.held_out, section.held_out),
        ("coarse_only", chosen.coarse_only, section.coarse_only),
        ("calibration", chosen.calibration, section.calibration),
    ):
        if count is not None and len(ids) != count:
            raise ConfigError(
                f"[design] {name} = {count}, but runs_file {path} names {len(ids)} {name} runs"
            )
    return chosen


@dataclass(frozen=True, eq=False)
class ChosenSnapshots:
    """The runs a build takes from a snapshot file, checked against its case.

    Attributes
    ----------
    snapshots
        The held-out, then the training runs, at the case's keys and fields, with the calibration
        and coarse-only runs.
    chosen
        The runs named, by id.
    calibration
        ``({variable: (size, n)}, (n_keys, n))`` of the calibration runs, or ``None``.
    coarse_only
        The same of the runs on the coarse stack only, or ``None``.
    digest
        The file's content digest.
    controls
        The runs' controls before the parameterizations, ``{variable: (size, n)}``, held-out
        runs first, for an optimization that has some: they give the model the range its
        checks draw within. ``None`` otherwise.
    """

    snapshots: SnapshotSet
    chosen: ChosenRuns
    calibration: tuple[dict[str, NDArray[np.float64]], NDArray[np.float64]] | None
    coarse_only: tuple[dict[str, NDArray[np.float64]], NDArray[np.float64]] | None
    digest: str
    controls: dict[str, NDArray[np.float64]] | None = None

    def design(self) -> StoredDesign:
        """Return the runs as a build's saved design (inputs after the parameterizations)."""
        held, train = self._columns(self.chosen.held_out), self._columns(self.chosen.training)
        inputs = self.snapshots.inputs
        return StoredDesign(
            plan=SNAPSHOTS_PLAN,
            held_out_ids=self.chosen.held_out,
            training_ids=self.chosen.training,
            held_out={k: np.ascontiguousarray(v[:, held]) for k, v in inputs.items()},
            training={k: np.ascontiguousarray(v[:, train]) for k, v in inputs.items()},
            coarse_only_ids=self.chosen.coarse_only,
            coarse_only=None if self.coarse_only is None else self.coarse_only[0],
            calibration_ids=self.chosen.calibration,
            calibration=None if self.calibration is None else self.calibration[0],
        )

    def control_design(self) -> StoredDesign:
        """Return the design whose values are the controls an optimization gives."""
        design = self.design()
        if self.controls is None:
            return design
        n = len(self.chosen.held_out)
        return replace(
            design,
            held_out={k: v[:, :n] for k, v in self.controls.items()},
            training={k: v[:, n:] for k, v in self.controls.items()},
        )

    def runs(self, ids: Sequence[int], provenance: SnapshotProvenance) -> SnapshotSet:
        """Return the runs ``ids`` in that order, with the calibration and coarse-only runs."""
        if tuple(ids) == self.snapshots.run_ids:
            return replace(self.snapshots, provenance=provenance)
        return replace(self.snapshots.columns(self._columns(ids)), provenance=provenance)

    def _columns(self, ids: Sequence[int]) -> list[int]:
        column = {m: j for j, m in enumerate(self.snapshots.run_ids)}
        return [column[m] for m in ids]


def check_chosen(section: DesignSection, case: "SurrogateCase") -> None:
    """Refuse what :func:`choose` would refuse, reading the file's inputs but no results.

    For validation and plans: the state fields and outputs, most of a file, stay on disk. Only
    the content's digest is left for the build to check.

    Raises
    ------
    ConfigError
        As :func:`choose`.
    """
    assert section.snapshots_file is not None
    path = section.snapshots_file
    chosen = read_chosen(section)
    header = read_snapshot_header(path)
    _refuse_file(path, header, case, chosen)
    inputs, own = read_snapshot_inputs(path, header)
    names = case.input_layout.names
    _refuse_repeats(
        chosen,
        _inputs_of(chosen.held_out, header, inputs, own, names),
        _inputs_of(chosen.training, header, inputs, own, names),
        _inputs_of(chosen.calibration, header, inputs, own, names),
    )
    if case.optimization and not case.properties.identity:
        ids = (*chosen.held_out, *chosen.training)
        _controls(path, ids, _inputs_of(ids, header, inputs, own, names), case)


def choose(section: DesignSection, case: "SurrogateCase") -> ChosenSnapshots:
    """Return the runs ``[design] runs_file`` names, read from ``snapshots_file`` for ``case``.

    Raises
    ------
    ConfigError
        If the file is another stack's, lacks the case's inputs, keys, fields or coarse
        outputs, or a run named is missing from it, failed, or equal to another role's.
    """
    assert section.snapshots_file is not None
    path = section.snapshots_file
    chosen = read_chosen(section)
    source = load_snapshots(path)
    header = SnapshotHeader.of(source)
    _refuse_file(path, header, case, chosen)
    keys = [source.keys.index(k) for k in case.keys if k in source.keys]
    column = {m: j for j, m in enumerate(source.run_ids)}
    columns = [column[m] for m in (*chosen.held_out, *chosen.training)]
    narrowed = _narrowed(source, case, columns)
    names = case.input_layout.names
    calibration = None
    if chosen.calibration:
        calibration = (
            _inputs_of(chosen.calibration, header, source.inputs,
                       source.calibration_inputs or {}, names),
            _calibration_outputs(source, chosen.calibration, keys),
        )  # fmt: skip
    coarse_only = None
    if chosen.coarse_only:
        inputs, outputs = source.coarse_only_inputs, source.coarse_only_outputs
        assert inputs is not None  # _refuse_file: every position is there
        assert outputs is not None
        at = list(chosen.coarse_only)
        coarse_only = (
            {k: np.ascontiguousarray(inputs[k][:, at]) for k in names},
            np.ascontiguousarray(outputs[np.ix_(keys, at)]),
        )
    result = ChosenSnapshots(
        snapshots=replace(
            narrowed,
            calibration_inputs=None if calibration is None else calibration[0],
            calibration_outputs=None if calibration is None else calibration[1],
            calibration_ids=chosen.calibration,
            coarse_only_inputs=None if coarse_only is None else coarse_only[0],
            coarse_only_outputs=None if coarse_only is None else coarse_only[1],
        ),
        chosen=chosen,
        calibration=calibration,
        coarse_only=coarse_only,
        digest=snapshots_digest(path),  # load_snapshots has checked it
        controls=_controls(path, narrowed.run_ids, narrowed.inputs, case)
        if case.optimization and not case.properties.identity
        else None,
    )
    design = result.design()
    _refuse_repeats(chosen, design.held_out, design.training, design.calibration or {})
    return result


def _refuse_repeats(
    chosen: ChosenRuns,
    held_out: Mapping[str, NDArray[np.float64]],
    training: Mapping[str, NDArray[np.float64]],
    calibration: Mapping[str, NDArray[np.float64]],
) -> None:
    """Refuse a held-out run with the inputs of a training or calibration run."""
    for what, block, ids in (
        ("training", training, chosen.training),
        ("calibration", calibration, chosen.calibration),
    ):
        pairs = repeated_columns(held_out, block) if ids else []
        if pairs:
            i, j = pairs[0]
            raise ConfigError(
                f"held-out run {chosen.held_out[i]} has the inputs of {what} run {ids[j]}: "
                "the gate would see what the model learned from"
            )


def _refuse_file(
    path: Path, source: SnapshotHeader, case: "SurrogateCase", chosen: ChosenRuns
) -> None:
    """Refuse a file of another stack, or one that lacks what the case or the list needs."""
    mismatches = case.provenance.stack_mismatches(source.provenance, require_coarse=True)
    if case.fields and case.provenance.field_region != source.provenance.field_region:
        mismatches.append("field_region")
    if mismatches:
        raise ConfigError(
            f"{path} holds runs of another simulator stack than the case "
            f"({', '.join(mismatches)} differ)"
        )
    sizes = dict(source.sizes)
    wanted = {v.name: v.size for v in case.input_layout.variables}
    if sizes != wanted:
        raise ConfigError(f"{path} holds the inputs {sizes}, the case has {wanted}")
    _refuse_ids(path, source, chosen)
    if case.coarse_simulator is not None and not source.coarse:
        raise ConfigError(f"{path} holds no coarse outputs, which the case's [coarse] needs")
    held = set(source.keys)
    for what, keys, known in (
        ("keys", case.keys, held),
        ("fit-only keys", case.fit_only_keys, held | set(source.fit_only_keys)),
    ):
        missing = [str(k) for k in keys if k not in known]
        if missing:
            raise ConfigError(
                f"{path} lacks {len(missing)} of the case's {what}, e.g. {missing[0]}"
            )
    absent = sorted(set(case.fields) - set(source.field_cells))
    late = [t for t in case.field_times if t not in source.field_times]
    if absent or late:
        raise ConfigError(f"{path} lacks the fields {absent or list(case.fields)}"
                          + (f" at {late}" if late else ""))  # fmt: skip
    for name in case.fields:
        if source.field_cells[name] != case.field_cells:
            raise ConfigError(
                f"{path}: the field {name} has {source.field_cells[name]} cells, the case "
                f"{case.field_cells}"
            )


def _refuse_ids(path: Path, source: SnapshotHeader, chosen: ChosenRuns) -> None:
    """Refuse ids the file does not hold, naming them and why."""
    held, failed = set(source.run_ids), set(source.failed)
    spare = held | set(source.calibration_ids)
    for what, ids, known in (
        ("training", chosen.training, held),
        ("held_out", chosen.held_out, held),
        ("calibration", chosen.calibration, spare),
    ):
        lost = [i for i in ids if i in failed]
        if lost:
            raise ConfigError(f"{path}: the {what} runs {lost} failed")
        absent = [i for i in ids if i not in known]
        if absent:
            raise ConfigError(f"{path} holds no {what} runs {absent}")
    n_only = source.coarse_only
    beyond = [i for i in chosen.coarse_only if i >= n_only]
    if beyond:
        raise ConfigError(
            f"{path} holds {n_only} coarse-only runs: there are none at the positions {beyond}"
        )


def _controls(
    path: Path,
    run_ids: Sequence[int],
    inputs: Mapping[str, NDArray[np.float64]],
    case: "SurrogateCase",
) -> dict[str, NDArray[np.float64]]:
    """Return the runs' controls, from the design saved beside the snapshot file.

    ``inputs`` are the runs' inputs, in the order of ``run_ids``.
    The file holds what the parameterizations made of them. The design is used only if the
    case's parameterizations give exactly the file's inputs from it, so it is not part of the
    build's identity. Two designs can give the same inputs only where a parameterization is not
    one-to-one (it clips); they would differ in the controls' recorded range, never in the fit.
    """
    design = SurrogateDirectory(path.parent).load_design()
    if design is not None and design.plan == SNAPSHOTS_PLAN:
        raise ConfigError(
            f"{path} is of a build that took its own runs from another snapshot file, so the "
            "controls an optimization with [[parameterizations]] needs are not beside it: name "
            "the file of the build that made the runs"
        )
    held: dict[int, dict[str, NDArray[np.float64]]] = {}
    for ids, block in (
        () if design is None
        else ((design.held_out_ids, design.held_out), (design.training_ids, design.training),
              (design.calibration_ids, design.calibration or {}))
    ):  # fmt: skip
        held |= {m: {k: v[:, j] for k, v in block.items()} for j, m in enumerate(ids)}
    names = case.layout.names
    if all(set(names) <= set(held.get(m, {})) for m in run_ids):
        controls = {k: np.stack([held[m][k] for m in run_ids], axis=1) for k in names}
        made = case.properties.ensemble(controls)
        if all(np.allclose(made[k], v, rtol=1e-12, atol=0.0) for k, v in inputs.items()):
            return controls
    raise ConfigError(
        f"the case is an optimization with [[parameterizations]], and {path} holds what they "
        "made of the controls: the controls themselves are read from the design.npz of the "
        "build that made the runs, beside it, which is missing or of other runs. Keep the two "
        "files together"
    )


def _narrowed(source: SnapshotSet, case: "SurrogateCase", columns: Sequence[int]) -> SnapshotSet:
    """Return runs of the file at the case's inputs, keys and fields, in the case's order."""
    at = [source.field_times.index(t) for t in case.field_times]
    chosen = np.ix_([source.keys.index(k) for k in case.keys], columns)
    return SnapshotSet(
        layout=case.input_layout,
        inputs={k: source.inputs[k][:, columns] for k in case.input_layout.names},
        keys=case.keys,
        outputs=source.outputs[chosen],
        run_ids=tuple(source.run_ids[j] for j in columns),
        provenance=source.provenance,
        fields={
            name: source.fields[name][np.ix_(range(case.field_cells or 0), at, columns)]
            for name in case.fields
        },
        field_times=case.field_times,
        coarse_outputs=source.coarse_outputs[chosen]
        if case.coarse_simulator is not None and source.coarse_outputs is not None
        else None,
        fit_only_keys=case.fit_only_keys,
        fit_only_outputs=np.stack([_row(source, k)[columns] for k in case.fit_only_keys])
        if case.fit_only_keys
        else None,
    )


def _row(source: SnapshotSet, key: DataKey) -> NDArray[np.float64]:
    """Return the runs' values at ``key``, one of the file's keys or of its fit-only keys."""
    table, keys = source.outputs, source.keys
    if key not in keys:
        assert source.fit_only_outputs is not None
        table, keys = source.fit_only_outputs, source.fit_only_keys
    row: NDArray[np.float64] = table[keys.index(key)]
    return row


def _inputs_of(
    ids: Sequence[int],
    source: SnapshotHeader,
    inputs: Mapping[str, NDArray[np.float64]],
    own_inputs: Mapping[str, NDArray[np.float64]],
    names: Sequence[str],
) -> dict[str, NDArray[np.float64]]:
    """Return the inputs of runs of the file, or of its own calibration runs, by id."""
    if not ids:
        return {}
    ordinary = {m: j for j, m in enumerate(source.run_ids)}
    own = {m: j for j, m in enumerate(source.calibration_ids)}
    return {
        k: np.ascontiguousarray(np.stack([
            inputs[k][:, ordinary[m]] if m in ordinary else own_inputs[k][:, own[m]] for m in ids
        ], axis=1))
        for k in names
    }  # fmt: skip


def _calibration_outputs(
    source: SnapshotSet, ids: Sequence[int], keys: Sequence[int]
) -> NDArray[np.float64]:
    """Return the values at ``keys`` (rows) of the calibration runs, by id."""
    ordinary = {m: j for j, m in enumerate(source.run_ids)}
    own = {m: j for j, m in enumerate(source.calibration_ids)}
    rows, columns = list(keys), []
    for m in ids:
        if m in ordinary:
            columns.append(source.outputs[rows, ordinary[m]])
        else:
            assert source.calibration_outputs is not None  # it holds the id
            columns.append(source.calibration_outputs[rows, own[m]])
    return np.ascontiguousarray(np.stack(columns, axis=1))
