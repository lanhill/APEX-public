"""The statistics file of ``pg_lstm``'s scaled controls.

``inputs = "noise"``, ``"time"`` and ``"own"`` read an ``.npz`` written from a run of the
prior with ``save_inputs`` (the MEC revision's P0): each well's physics-slot mean and std
(:func:`apex.workflows.model_error.physics_input_statistics`) and its simulated outputs'
mean and std (``<well>:own_mean``, ``<well>:own_std``, each ``(n_outputs,)``): the run's
forecasts of the well's data less the model's residuals, i.e. ``g``, over the observed
times (all roles) and the members, zeros (a shut well's rates) included: unlike a physics
slot's 0 (an unperforated block, which the physics statistics leave out), a zero rate is a
value the output takes.
"""

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from apex.core.errors import ConfigError
from apex.core.plugins import model_error_models
from apex.domain.observations import DataKey
from apex.services import composition
from apex.simulation.model_error import RESIDUAL_PREFIX
from apex.storage.run_directory import RunDirectory
from apex.workflows.model_error import (
    INJECTOR_DATA,
    PRODUCER_DATA,
    PGLSTMModel,
    aggregate_input_statistics,
    physics_input_statistics,
)


def write_input_statistics(run_dir: Path, output: Path, iteration: int = 0) -> list[str]:
    """Write the statistics file from a run of the prior with ``save_inputs``; return its wells.

    Raises
    ------
    ConfigError
        If the run has no ``pg_lstm`` model, ran it with ``inputs`` other than ``"physics"``
        or ``"shuffled"``, has no saved inputs, or has no forecast of a well's output.
    """
    config = composition.snapshot_config(RunDirectory(run_dir))
    if config.model_error is None or config.model_error.name != "pg_lstm":
        raise ConfigError(f"{run_dir} ran without [model_error] pg_lstm")
    options = config.model_error.options
    inputs = str(options.get("inputs", "physics"))
    if inputs not in ("physics", "shuffled"):
        # The saved inputs are what the networks saw: statistics of another mode's inputs
        # (standardized, noise, ...) are not the physics slots' and would scale every
        # control, and "standardized" itself, wrongly. Shuffled inputs are the physics ones
        # with the report times permuted, so their per-slot statistics are the same.
        raise ConfigError(
            f"{run_dir} ran pg_lstm with inputs = {inputs!r}: the statistics are the raw "
            "physics inputs', so write them from a run of the prior with inputs = 'physics'"
        )
    arrays = physics_input_statistics(run_dir, iteration)
    outputs = {
        str(w): [str(o) for o in options.get("producer_data", PRODUCER_DATA)]
        for w in options.get("producers", ())
    } | {str(w): [str(o) for o in options.get("injector_data", INJECTOR_DATA)]
         for w in options.get("injectors", ())}  # fmt: skip
    workflow = composition.build_run(config, surrogate=False).workflow
    observations = workflow.analysis_observations
    iterate = composition.load_results(run_dir).iterate(iteration)
    predicted = composition.all_roles(iterate, workflow.role_rows(), observations.n_data)
    g = predicted - _residuals(iterate.auxiliary_keys, iterate.auxiliary_predicted,
                               observations.keys, predicted.shape)  # fmt: skip
    for well, names in outputs.items():
        means, stds = [], []
        for name in names:
            rows = [i for i, k in enumerate(observations.keys)
                    if k.index is None and k.datatype == f"{name}:{well}"]  # fmt: skip
            if not rows:
                raise ConfigError(f"{run_dir}: no forecast of {name}:{well}")
            values = g[rows]
            if not np.all(np.isfinite(values)):
                raise ConfigError(
                    f"{run_dir}: iterate {iteration}'s forecasts of {name}:{well} are not all "
                    "finite (a held-out role without its forecasts?)"
                )
            means.append(float(values.mean()))
            stds.append(float(values.std()))
        arrays[f"{well}:own_mean"] = np.array(means)
        arrays[f"{well}:own_std"] = np.array(stds)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, **arrays)  # type: ignore[arg-type]
    return sorted(outputs)


def write_aggregate_input_statistics(
    run_dir: Path, output: Path, iteration: int = 0, until: str | None = None
) -> dict[str, list[float]]:
    """Write the shared networks' statistics file from a run of the prior (revision 13).

    The run is one with ``pg_lstm``, ``save_inputs`` and ``inputs = "physics"`` (its saved
    inputs the raw per-block ones) on an oil-water deck; the layout is its own model's (its
    schedule and report dates). The file holds ``aggregate:<kind>:mean`` and ``:std``
    (:func:`apex.workflows.model_error.aggregate_input_statistics`) over the report dates up
    to ``until``.

    Returns
    -------
    dict
        The arrays written, as lists.

    Raises
    ------
    ConfigError
        If the run has no ``pg_lstm`` model, ran it with other inputs or without
        ``save_inputs`` or ``report_dates``, or its checkpoint lacks the saved inputs.
    """
    config = composition.snapshot_config(RunDirectory(run_dir))
    if config.model_error is None or config.model_error.name != "pg_lstm":
        raise ConfigError(f"{run_dir} ran without [model_error] pg_lstm")
    options = dict(config.model_error.options)
    if str(options.get("inputs", "physics")) != "physics" or not options.get("save_inputs"):
        raise ConfigError(
            f"{run_dir}: the aggregate statistics are of the raw per-block inputs: write them "
            "from a run of the prior with save_inputs = true and inputs = 'physics'"
        )
    model = model_error_models.create("pg_lstm", **options)
    assert isinstance(model, PGLSTMModel)
    if not model.wells or not model.report_dates:
        raise ConfigError(f"{run_dir}: the run's pg_lstm has no schedule_file or report_dates")
    if sorted(model.phases) != ["oil", "water"]:
        raise ConfigError(f"{run_dir}: the aggregates need an oil-water deck, not {model.phases}")
    arrays = aggregate_input_statistics(run_dir, model.wells, model.report_dates, iteration, until)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, **arrays)  # type: ignore[arg-type]
    return {k: [float(x) for x in v] for k, v in arrays.items()}


def _residuals(
    keys: tuple[str, ...],
    values: NDArray[np.float64] | None,
    data_keys: tuple[DataKey, ...] | list[DataKey],
    shape: tuple[int, ...],
) -> NDArray[np.float64]:
    """Return the stored residuals at ``data_keys`` (0 where none), ``shape``."""
    residual = np.zeros(shape)
    if values is None:
        return residual
    rows = {key: i for i, key in enumerate(keys)}
    for i, key in enumerate(data_keys):
        row = rows.get(str(DataKey(key.time, RESIDUAL_PREFIX + key.datatype, key.index)))
        if row is not None:
            residual[i] = values[row]
    return residual
