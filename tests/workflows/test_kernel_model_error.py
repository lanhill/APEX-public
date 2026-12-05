"""``kernel_rbf`` through the history-matching workflow: ``inputs = "state"``.

The toys are paper 1's (Luo 2019, doi:10.1371/journal.pone.0219247) definitions on the
analytic ``pointwise`` simulator: ``g = x^2`` per datum, data from ``f = sqrt(|x|^3 + 1)``.
The model is initialized after the iteration-0 forecast (``InitializedModel``): its
centres, standardization and initial parameters are the run's
``model_error_initialization.npz``, never redone on resume, read by the workers.
"""

from pathlib import Path

import numpy as np
import pytest

from apex.algorithms.model_error.kernel import kernel_matrix
from apex.core.simulation import INITIALIZATION_FILE, MemberInput
from apex.domain.observations import DataKey
from apex.services import composition
from apex.simulation.analytic import PointwiseModel
from apex.simulation.model_error import RESIDUAL_PREFIX


def f(x: np.ndarray) -> np.ndarray:
    return np.sqrt(np.abs(x) ** 3 + 1.0)


def _slp_case(
    directory: Path,
    *,
    n: int = 60,
    members: int = 30,
    centres: int = 20,
    seed: int = 7,
    method: str = 'name = "gies"\nstrategy = { name = "rlmmac", options = { energy = 1.0 } }\n'
    "max_iterations = 3",
    execution: str = "",
    extra_options: str = "",
    mec: bool = True,
) -> Path:
    """Paper 1's supervised-learning toy, reduced: x ~ N(-5, 1), labels f(x) + 10 % noise."""
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    x = rng.normal(-5.0, 1.0, n)
    sd = np.maximum(1e-6, 0.1 * np.abs(f(x)))
    observed = f(x) + sd * rng.standard_normal(n)
    np.savez(directory / "points.npz", points=x)
    rows = ["time,datatype,value,variance"] + [
        f"c{i},y,{float(observed[i])!r},{float(sd[i]) ** 2!r}" for i in range(n)
    ]
    (directory / "observations.csv").write_text("\n".join(rows) + "\n")
    model_error = f"""[model_error]
name = "kernel_rbf"
options = {{ inputs = "state", datatypes = ["y"], input_size = 1, n_centres = {centres}, \
mask = false, output_scale = "none"{extra_options} }}
"""
    config = directory / "config.toml"
    config.write_text(
        f"""
[run]
name = "run"
seed = {seed}

[[state.variables]]
name = "kernel_params"
size = {2 * centres}

[prior]
ensemble_size = {members}
generator = {{ name = "gaussian", options = {{ mean = 0.0, std = 1.0 }} }}

[observations]
file = "observations.csv"

[case]
kind = "real"

[simulator]
name = "pointwise"
options = {{ points_file = "points.npz", function = "square" }}
{execution}
{model_error if mec else ""}

[method]
{method}
"""
    )
    return config


def test_the_pointwise_toy_gives_its_inputs() -> None:
    model = PointwiseModel(points=[1.0, -2.0, 3.0], function="luo2019")
    member = MemberInput(member_id=0, state={})
    keys = [DataKey("c2", "y"), DataKey("c0", "y")]
    np.testing.assert_allclose(model.run(member, keys), f(np.array([3.0, 1.0])))
    np.testing.assert_array_equal(model.datum_inputs(member, keys), [[3.0], [1.0]])


def test_iteration_0_is_g_plus_the_initialized_residuals(tmp_path: Path) -> None:
    """No simulator run re-forecasts it: the record holds g + r(eta0), r saved beside it."""
    result = composition.start(_slp_case(tmp_path), max_steps=1)
    run = tmp_path / "runs" / "run"
    with np.load(run / INITIALIZATION_FILE) as stored:
        parameters = stored["_parameters"]
        centres = stored["0:centres"][0]
        mean, scale = stored["0:mean"], stored["0:scale"]
        record = str(stored["_record"])
    assert '"host"' in record
    assert '"sha256"' in record
    saved = np.load(run / "checkpoints" / "iter_0.npz")
    np.testing.assert_array_equal(saved["state"], parameters)
    x = np.load(tmp_path / "points.npz")["points"]
    z = (x[:, None] - mean) / scale
    beta = parameters[20:].T  # (members, Ncp): one axis
    r = np.column_stack(
        [kernel_matrix(z, centres, beta[j][:, None]) @ parameters[:20, j] for j in range(30)]
    )
    np.testing.assert_allclose(saved["predicted"], x[:, None] ** 2 + r, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(saved["auxiliary_predicted"], r, rtol=1e-12, atol=1e-12)
    assert str(saved["auxiliary_keys"][0]).startswith(f"{RESIDUAL_PREFIX}y")
    # The anchors: every member has weights (its anchor fit).
    assert np.all(np.abs(parameters[:20]).sum(axis=0) > 0)
    assert result.history[0].iteration == 0


def test_a_resume_reads_the_initialization_and_equals_an_uninterrupted_run(
    tmp_path: Path,
) -> None:
    whole = composition.start(_slp_case(tmp_path / "whole"), max_steps=3)
    composition.start(_slp_case(tmp_path / "parts"), max_steps=1)
    path = tmp_path / "parts" / "runs" / "run" / INITIALIZATION_FILE
    written = path.stat().st_mtime_ns
    resumed = composition.resume(tmp_path / "parts" / "runs" / "run", max_steps=2)
    assert path.stat().st_mtime_ns == written  # never initialized again
    np.testing.assert_array_equal(resumed.posterior, whole.posterior)


def test_the_workers_of_a_process_executor_read_the_initialization(tmp_path: Path) -> None:
    serial = composition.start(_slp_case(tmp_path / "serial"), max_steps=2)
    execution = '[execution]\nname = "process"\noptions = { workers = 2 }\n'
    parallel = composition.start(_slp_case(tmp_path / "process", execution=execution), max_steps=2)
    np.testing.assert_array_equal(parallel.posterior, serial.posterior)


def test_a_resume_without_the_initialization_is_refused(tmp_path: Path) -> None:
    from apex.core.errors import WorkflowError

    composition.start(_slp_case(tmp_path), max_steps=1)
    run = tmp_path / "runs" / "run"
    (run / INITIALIZATION_FILE).unlink()
    with pytest.raises(WorkflowError, match="never initializes again"):
        composition.resume(run, max_steps=1)


@pytest.mark.parametrize("method", ["es", "gies"])
def test_the_second_start_draws_what_a_plain_start_draws(tmp_path: Path, method: str) -> None:
    """The rewind: every stream but ``kernel`` is back where it was before the first start.

    The perturbed observations equal those of the same run without the model, and with
    GIES the mean model's forecast (``reference_prediction``) is ``g + r`` at the
    initialized parameters' mean, run after the initialization.
    """
    text = {
        "es": 'name = "es"\nstrategy = { name = "approx", options = { energy = 1.0 } }',
        "gies": 'name = "gies"\nstrategy = { name = "rlmmac", options = { energy = 1.0 } }\n'
        "max_iterations = 1",
    }[method]
    composition.start(_slp_case(tmp_path / "kernel", method=text), max_steps=1)
    plain = _slp_case(tmp_path / "plain", method=text, mec=False)
    if method == "es":
        composition.start(plain, max_steps=1)
    else:
        # Without the model nothing reads the state, so GIES's first update has no data
        # anomalies; its perturbations are saved at its start, before that.
        with pytest.raises(Exception, match="data anomalies are all zero"):
            composition.start(plain, max_steps=1)
    perturbed = [
        np.load(tmp_path / arm / "runs" / "run" / "checkpoints" / "perturbed_observations.npz")[
            "perturbed_observations"
        ]
        for arm in ("kernel", "plain")
    ]
    np.testing.assert_array_equal(perturbed[0], perturbed[1])
    if method == "gies":
        run = tmp_path / "kernel" / "runs" / "run"
        saved = np.load(run / "checkpoints" / "iter_0.npz")
        with np.load(run / INITIALIZATION_FILE) as stored:
            mean_eta = stored["_parameters"].mean(axis=1)
            z = np.load(tmp_path / "kernel" / "points.npz")["points"][:, None] - stored["0:mean"]
            z = z / stored["0:scale"]
            r = kernel_matrix(z, stored["0:centres"][0], mean_eta[20:, None]) @ mean_eta[:20]
        x = np.load(tmp_path / "kernel" / "points.npz")["points"]
        np.testing.assert_allclose(saved["reference_prediction"], x**2 + r, rtol=1e-12, atol=1e-12)


def test_analytic_linear_in_c_through_the_workflow(tmp_path: Path) -> None:
    """Validation 1: fix_beta, initial = "prior", ES approx, energy = 1, N = 2000.

    g~ = x + Phi c with Phi from the run's own initialization (centres, standardization,
    the shared fixed beta); the prior of c an exact-moment Gaussian ensemble (whitened
    draws, a stored prior), so the comparison measures the update and the wiring. The
    posterior mean within 3 Monte Carlo standard errors (posterior sd / sqrt(N)) in every
    component, the covariance's Frobenius norm within 10 %.
    """
    n_e, n_cp, n = 2000, 20, 40
    rng = np.random.default_rng(2026)
    x = rng.uniform(-3.0, 3.0, n)
    np.savez(tmp_path / "points.npz", points=x)
    np.savez(tmp_path / "centres.npz", y=np.linspace(-3.3, 3.3, n_cp)[:, None])
    draws = rng.standard_normal((n_cp, n_e))
    draws -= draws.mean(axis=1, keepdims=True)
    draws = np.linalg.solve(np.linalg.cholesky(np.cov(draws)), draws)
    np.savez(tmp_path / "prior.npz", kernel_params=draws)
    noise = 0.05
    truth = rng.standard_normal(n_cp)
    # Phi needs the run's beta, drawn at the initialization: run once with zero data to
    # read it, then build the observations from the same seed's beta.
    config = tmp_path / "config.toml"

    def write(observed: np.ndarray) -> None:
        rows = ["time,datatype,value,variance"] + [
            f"c{i},y,{float(observed[i])!r},{noise**2!r}" for i in range(n)
        ]
        (tmp_path / "observations.csv").write_text("\n".join(rows) + "\n")
        config.write_text(
            f"""
[run]
name = "run"
seed = 11

[[state.variables]]
name = "kernel_params"
size = {n_cp}

[prior]
generator = {{ name = "file", options = {{ ensemble_file = "prior.npz" }} }}

[observations]
file = "observations.csv"

[case]
kind = "real"

[simulator]
name = "pointwise"
options = {{ points_file = "points.npz", function = "identity" }}

[model_error]
name = "kernel_rbf"
options = {{ inputs = "state", datatypes = ["y"], input_size = 1, n_centres = {n_cp}, \
mask = false, output_scale = "none", fix_beta = true, initial = "prior", \
centres_file = "centres.npz" }}

[method]
name = "es"
strategy = {{ name = "approx", options = {{ energy = 1.0 }} }}
"""
        )

    write(x + 1.0)
    composition.start(config, max_steps=0)
    with np.load(tmp_path / "runs" / "run" / INITIALIZATION_FILE) as stored:
        z = (x[:, None] - stored["0:mean"]) / stored["0:scale"]
        phi = kernel_matrix(z, stored["0:centres"][0], stored["0:beta"])
    import shutil

    shutil.rmtree(tmp_path / "runs")
    observed = x + phi @ truth + noise * rng.standard_normal(n)
    write(observed)
    result = composition.start(config)
    posterior = result.posterior
    precision = np.eye(n_cp) + phi.T @ phi / noise**2
    covariance = np.linalg.inv(precision)
    mean = covariance @ (phi.T @ (observed - x) / noise**2)
    standard_error = np.sqrt(np.diag(covariance) / n_e)
    assert np.all(np.abs(posterior.mean(axis=1) - mean) < 3 * standard_error)
    found = np.linalg.norm(np.cov(posterior))
    assert found == pytest.approx(np.linalg.norm(covariance), rel=0.10)
