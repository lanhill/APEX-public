"""Pre-train ``pg_lstm``'s networks on a run of the prior.

:func:`read_pretraining_data` reads a finished run with ``[model_error] name = "pg_lstm"``
and ``save_inputs`` (a run of the prior, e.g. ``apex run --max-steps 0``): from its iterate
``k`` (0, the prior, by default) each member's saved network inputs ``MEC:X<j>:<well>``, its
forecasts ``g + r`` and the residuals ``r`` (so ``g``), and from its configuration the
observations, their variances (``C_d``), the roles (held-out ``cv``/``test`` data are left
out) and the model (wells, networks, scales, the shut-well rule). :func:`pretrain_run`
fits ``theta*`` with :func:`apex.algorithms.model_error.pretraining.pretrain` and writes it
as an ``.npz`` (one array named after the model's state variable, ready for a ``gaussian``
prior's ``mean_file``) with a JSON record beside it: the seed, the epochs, the losses, the
SHA-256 of ``theta*``, the wall clock and the host.
"""

import hashlib
import json
import os
import platform
import socket
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from apex.algorithms.model_error.pretraining import (
    Initialization,
    PretrainingResult,
    PretrainingWell,
    pretrain,
    require_torch,
)
from apex.core.errors import ConfigError
from apex.domain.observations import DataKey
from apex.services import composition
from apex.simulation.model_error import INPUT_PREFIX, RESIDUAL_PREFIX
from apex.storage.inputs import read_observation_section
from apex.storage.provenance import collect, file_hash
from apex.storage.run_directory import RunDirectory
from apex.workflows.model_error import PGLSTMModel

__all__ = ["PretrainingData", "Weighting", "pretrain_run", "read_pretraining_data"]

#: The loss's weights: ``C_d^-1`` (default) or 1 (the method author's unweighted MSE).
Weighting = Literal["inverse_variance", "unit"]


@dataclass(frozen=True, eq=False)
class PretrainingData:
    """What pre-training needs from a run.

    Attributes
    ----------
    wells
        Each well's network and data, in ``theta``'s order (producers, then injectors).
    well_names
        The wells' names, in that order.
    state_variable
        The model's state variable (``nn_params``).
    member_ids
        The iterate's members, the columns of every array.
    used_data
        Data in the loss, per well.
    """

    wells: tuple[PretrainingWell, ...]
    well_names: tuple[str, ...]
    state_variable: str
    member_ids: NDArray[np.int64]
    used_data: tuple[int, ...]

    @property
    def n_params(self) -> int:
        """Parameters of every network."""
        return sum(w.network.n_params for w in self.wells)


def read_pretraining_data(
    run_dir: Path, iteration: int = 0, weighting: Weighting = "inverse_variance"
) -> PretrainingData:
    """Read a run's iterate ``iteration`` as pre-training data (module docstring).

    ``weighting``: ``"inverse_variance"`` (default) weighs each datum by ``1 / sigma^2``
    (the manuscript's ``C_d^-1``); ``"unit"`` by 1, the method author's unweighted fit.

    Per well and member: the inputs ``(L, I, N)`` from the saved inputs; the target
    ``d_o - g`` ``(L, O, N)`` with ``g`` the forecast less the stored residual; the weights
    ``1 / sigma^2`` ``(L, O)``, 0 for data the run held out or did not observe and for
    outputs the shut-well rule zeroes.

    Raises
    ------
    ConfigError
        If the run has no ``pg_lstm`` with ``save_inputs``, the iterate lacks its saved inputs
        or residuals, a covered datum is transformed or off the report dates, or a forecast
        is not finite.
    """
    config = composition.snapshot_config(RunDirectory(run_dir))
    section = config.model_error
    if section is None or section.name != "pg_lstm":
        raise ConfigError(f'{run_dir} ran without [model_error] name = "pg_lstm"')
    if section.options.get("architecture", "per_well") != "per_well":
        # Pre-training fits one network per well with one output layer
        # per report time; the shared networks and the latents have neither.
        raise ConfigError(
            f"{run_dir}: pre-training fits pg_lstm's per-well networks; this run used "
            f"architecture = {section.options['architecture']!r}"
        )
    if section.options.get("correction", "additive") != "additive":
        # Pre-training fits the additive residual u (2 s - 1) to
        # targets; the control-aware correction's bounded shifts have no such targets yet.
        raise ConfigError(
            f"{run_dir}: pre-training fits pg_lstm's additive correction; this run used "
            "correction = 'control_aware'"
        )
    if not section.options.get("save_inputs"):
        raise ConfigError(
            f"{run_dir}: pre-training reads the networks' saved inputs; run the prior with "
            "[model_error] options save_inputs = true"
        )
    layout = composition.build_layout(config)
    raw = read_observation_section(config.observations)
    model = composition.build_model_error(config, layout, raw)
    assert isinstance(model, PGLSTMModel)  # pg_lstm, checked above
    workflow = composition.build_run(config, surrogate=False).workflow
    observations = workflow.analysis_observations
    hm_rows = workflow.role_rows()["history_matching"]
    try:
        iterate = composition.load_results(run_dir).iterate(iteration)
    except (OSError, KeyError, ValueError) as error:
        raise ConfigError(f"{run_dir} has no iterate {iteration}: {error}") from error
    if iterate.auxiliary_predicted is None:
        raise ConfigError(f"{run_dir}: iterate {iteration} holds no model-error outputs")
    auxiliary = {key: row for row, key in enumerate(iterate.auxiliary_keys)}
    stored = np.asarray(iterate.auxiliary_predicted, dtype=np.float64)
    predicted = np.asarray(iterate.predicted, dtype=np.float64)
    n = predicted.shape[-1]
    position = {date: t for t, date in enumerate(model.report_dates)}
    raw_index = {key: i for i, key in enumerate(raw.keys)}

    wells, names, used = [], [], []
    for well, network in zip(model.wells, model.networks, strict=True):
        steps, outputs = network.n_steps, network.output_size
        features = np.empty((steps, network.input_size, n))
        for t, date in enumerate(model.report_dates):
            for j in range(network.input_size):
                key = str(DataKey(date, f"{RESIDUAL_PREFIX}{INPUT_PREFIX}{j}:{well.name}"))
                if key not in auxiliary:
                    raise ConfigError(f"{run_dir}: iterate {iteration} lacks the saved input {key}")
                features[t, j] = stored[auxiliary[key]]
        open_mask = model.open_mask(well)
        target = np.zeros((steps, outputs, n))
        weights = np.zeros((steps, outputs))
        for row, i in enumerate(hm_rows):
            key = observations.keys[i]
            output, _, name = key.datatype.partition(":")
            if key.index is not None or name != well.name or output not in well.outputs:
                continue
            step = position.get(key.time[:10])
            if step is None:
                raise ConfigError(
                    f"{run_dir}: {key} is not at one of pg_lstm's report dates "
                    f"{list(model.report_dates)}"
                )
            k = well.outputs.index(output)
            j_raw = raw_index.get(key)
            if (
                j_raw is None
                or raw.values[j_raw] != observations.values[i]
                or raw.variances[j_raw] != observations.variances[i]
            ):
                # A data transform (or anything else) changed the datum between the
                # observations and the analysis: d_o - g would not be in r's units.
                found = (
                    "absent from the raw observations"
                    if j_raw is None
                    else f"raw value {raw.values[j_raw]!r} and variance {raw.variances[j_raw]!r}"
                )
                raise ConfigError(
                    f"{run_dir}: {key} has value {observations.values[i]!r} and variance "
                    f"{observations.variances[i]!r} in the analysis, {found}; pg_lstm's data "
                    "must be untransformed"
                )
            residual_key = str(DataKey(key.time, RESIDUAL_PREFIX + key.datatype))
            if residual_key not in auxiliary:
                raise ConfigError(
                    f"{run_dir}: iterate {iteration} lacks the residual {residual_key}"
                )
            # Data the shut-well rule zeroes are r = 0 whatever theta: out of the loss, so
            # their forecasts need not be finite (their target stays 0).
            if not open_mask[step, k]:
                continue
            g = predicted[row] - stored[auxiliary[residual_key]]
            if not np.all(np.isfinite(g)):
                raise ConfigError(
                    f"{run_dir}: iterate {iteration}'s forecasts of {key} are not finite"
                )
            target[step, k] = observations.values[i] - g
            weights[step, k] = (
                1.0 / observations.variances[i] if weighting == "inverse_variance" else 1.0
            )
        wells.append(
            PretrainingWell(network, features, target, weights, model.output_scale(well), open_mask)
        )
        names.append(well.name)
        used.append(int(np.count_nonzero(weights)))
    return PretrainingData(
        wells=tuple(wells),
        well_names=tuple(names),
        state_variable=model.state_variable,
        member_ids=np.asarray(iterate.member_ids, dtype=np.int64),
        used_data=tuple(used),
    )


def pretrain_run(
    run_dir: Path,
    output: Path,
    *,
    epochs: int,
    seed: int,
    iteration: int = 0,
    learning_rate: float = 1e-3,
    initialization: Initialization = "torch",
    prior_std: float = 1e-3,
    threads: int = 1,
    weighting: Weighting = "inverse_variance",
) -> dict[str, object]:
    """Pre-train a run's networks; write ``theta*`` to ``output`` and its record beside it.

    The record is ``output`` with the suffix ``.json``. Returns the record.

    Raises
    ------
    ConfigError
        As :func:`read_pretraining_data`, or if an option is invalid.
    ImportError
        Without PyTorch, naming the extra.
    """
    torch = require_torch()  # before reading anything: refuse at once without the extra
    if weighting not in ("inverse_variance", "unit"):
        raise ConfigError(f"weighting must be 'inverse_variance' or 'unit', got {weighting!r}")
    data = read_pretraining_data(run_dir, iteration, weighting)
    started = time.perf_counter()
    try:
        result: PretrainingResult = pretrain(
            data.wells, epochs=epochs, seed=seed, learning_rate=learning_rate,
            initialization=initialization, prior_std=prior_std, threads=threads,
            rng=np.random.default_rng(seed),
        )  # fmt: skip
    except ValueError as error:
        raise ConfigError(f"pre-training: {error}") from error
    wall_clock = time.perf_counter() - started
    output.parent.mkdir(parents=True, exist_ok=True)
    theta = np.ascontiguousarray(result.theta, dtype=np.float64)
    with output.open("wb") as handle:
        np.savez(handle, **{data.state_variable: theta})  # type: ignore[arg-type]
    host = collect({})
    # What the networks saw: theta* fits one input mode (and its statistics), so a run that
    # uses it as its prior must use the same (a theta* fitted to raw physics inputs is not one
    # for standardized inputs).
    section = composition.snapshot_config(RunDirectory(run_dir)).model_error
    assert section is not None  # pg_lstm, checked by read_pretraining_data
    statistics = section.options.get("inputs_statistics_file")
    record: dict[str, object] = {
        "kind": "pg_lstm_pretraining",
        "run": str(run_dir),
        "iteration": iteration,
        # The training data's identity: a run folder recreated at the same path differs here.
        "iterate_sha256": file_hash(run_dir / "checkpoints" / f"iter_{iteration}.npz"),
        "config_sha256": file_hash(run_dir / "config.json"),
        "weighting": weighting,
        "inputs": str(section.options.get("inputs", "physics")),
        "inputs_statistics_sha256": (
            file_hash(Path(str(statistics))) if statistics is not None else None
        ),
        "theta_file": output.name,
        "state_variable": data.state_variable,
        "theta_sha256": hashlib.sha256(theta.tobytes()).hexdigest(),
        "theta_dtype": "float64 (float32 values)",
        "n_params": data.n_params,
        "wells": list(data.well_names),
        "data_in_loss": dict(zip(data.well_names, data.used_data, strict=True)),
        "members": int(data.member_ids.size),
        "seed": seed,
        "epochs": epochs,
        "learning_rate": learning_rate,
        "optimizer": "Adam (betas 0.9, 0.999; eps 1e-8; full batch)",
        "initialization": initialization,
        "prior_std": prior_std if initialization == "prior" else None,
        "initial_loss": float(result.loss_history[0]),
        "final_loss": result.final_loss,
        "well_losses": dict(zip(data.well_names, result.well_losses, strict=True)),
        "loss_history": [float(v) for v in result.loss_history],
        "wall_clock_s": wall_clock,
        "host": socket.gethostname(),
        "cpu_model": _cpu_model(),
        "threads": threads,
        # Bit-identical reruns need one thread too: deterministic algorithms alone do not
        # fix the order of a multi-threaded reduction.
        "deterministic": threads == 1,
        "deterministic_algorithms": True,
        "dtype": "float32",
        "torch_default_dtype": str(torch.get_default_dtype()),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "python": platform.python_version(),
        "apex": host["apex"],
        "created": host["created"],
    }
    record_path = output.with_suffix(".json")
    temporary = record_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(record, indent=2) + "\n")
    os.replace(temporary, record_path)
    return record


def _cpu_model() -> str:
    """Return the CPU's model name (``/proc/cpuinfo``), else what the platform says."""
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()
