"""GIES's first step against PET-fork's Brugge MEC run, replayed from its seed.

Opt-in twice (``-m integration`` and ``APEX_MEC_REPLAY``). The inputs are not in this
repository: about 8 GB, and about 30 GB of memory to run.

    APEX_MEC_REPLAY=/path/to/replay uv run pytest -m integration \\
        tests/parity/test_gies_mec_brugge_replay.py

``APEX_MEC_REPLAY`` holds two files:

- ``increment.npz``: written by ``tools/pet_reference/mec_brugge_increment.py``, which
  re-runs the reference's loop from ``np.random.seed(10)`` with its stored prior forecast
  and stops after its first analysis. It holds the prior, the forecast with its mean-model
  column, the perturbed observations, AdaLoc's shuffle, λ and the reference's step.
- ``tapering_mtx.npz``: the reference run's own stored taper.

The reference is PET-fork @ 1348861, its Brugge example's run with AutoAdaLoc,
20 iterations and no pre-training. Its settings: GIES RLM-MAC (energy 0.98, unscaled data
anomalies), AutoAdaLoc soft ``ini_only`` over the first 60,048 rows of each variable, and
PG-LSTM MEC.

What is checked:

1. The replay is the reference run. Its taper equals the stored one and its first iterate
   equals ``debug_analysis_step_1.npz``; both were checked when the file was written.
2. Replicas of the reference's formulas (``cov_regularization.get_corr_mtx`` and
   ``tapering_function``; ``rlmmac_update``'s ``ini_only`` step) reproduce its taper and
   step to rounding. They keep two float32 operations of the reference's: the forecast is
   float32 there, so the data means and standard deviations of the correlations, and the
   data anomalies ``g(x_j) - g(x_mean)``, are computed in float32.
3. APEX equals the same formulas in float64, at the reference's SVD rank.

The remaining differences are documented in ``docs/migration/pet_parity.md`` (GIES notes):

- the float32 operations above, not reproduced: 1.6e-7 in the taper and 2.4e-9 in the
  step (3.7e-9 of its largest entry);
- the truncation rule. At energy 0.98 the reference keeps 93 of 103 components and APEX 94,
  which changes this step by 1 % for perm, 3 % for poro and 4 % for θ.
"""

import os
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from apex.algorithms.data_assimilation import (
    GIES,
    DataErrorCovariance,
    PriorAdaptiveLocalization,
    RLMMACUpdate,
)

REPLAY = os.environ.get("APEX_MEC_REPLAY")
ENERGY = 0.98
TAPERED_ROWS = 60_048  # the reference's ACTIVE size for every variable

pytestmark = [
    pytest.mark.integration,
    pytest.mark.pet_parity,
    pytest.mark.skipif(not REPLAY, reason="set APEX_MEC_REPLAY to the replay's folder"),
]

type Arrays = dict[str, NDArray[np.generic]]
type Float = NDArray[np.float64]


@pytest.fixture(scope="module")
def replay() -> Arrays:
    assert REPLAY is not None
    with np.load(Path(REPLAY) / "increment.npz") as data:
        return {key: data[key] for key in data.files}


@pytest.fixture(scope="module")
def stored_taper() -> Float:
    assert REPLAY is not None
    with np.load(Path(REPLAY) / "tapering_mtx.npz") as data:
        return np.ascontiguousarray(data["tapering_mtx"], dtype=np.float64)


def reference_shuffle(raw: NDArray[np.int64]) -> NDArray[np.int64]:
    """Return AutoAdaLoc's shuffle from its raw ``np.random.permutation`` draw.

    ``auto_ada_loc`` moves the draw's fixed points. Several are rotated among themselves; a
    single one is swapped with the last position (the first if it is the last), which
    overwrites that slot, so the result need not be a permutation.
    """
    index = np.array(raw)
    n = index.size
    unchanged = np.where(np.arange(n) == index)[0]
    if len(unchanged) > 1:
        rotated = index[[*unchanged[1:], unchanged[0]]]
        index[unchanged] = rotated
    if len(unchanged) == 1:
        pick = n - 1 if unchanged[0] < n - 1 else 0
        index[unchanged[0]] = pick
        index[pick] = unchanged[0]
    return index


class InjectedShuffle:
    """Generator stand-in that returns the reference's shuffle."""

    def __init__(self, shuffle: NDArray[np.int64]) -> None:
        self._shuffle = shuffle

    def permutation(self, n: int) -> NDArray[np.int64]:
        assert n == self._shuffle.size
        return self._shuffle.copy()


def _correlation(state: Float, data: Float, data_dtype: type[np.floating]) -> Float:
    """Return ``get_corr_mtx(state, data)`` ``(n_rows, n_data)``.

    ``data_dtype`` is the precision of the data's mean and std; ``np.outer`` promotes both.
    """
    n = state.shape[1]
    std_state = np.std(state, axis=1)
    std_state[std_state < 1e-6] = 1e-6
    low = data.astype(data_dtype)
    std_low = np.std(low, axis=1)
    std_low[std_low < 1e-6] = 1e-6  # floored in the data's own precision, as get_corr_mtx
    std_data = std_low.astype(np.float64)
    mean_data = low.mean(axis=1).astype(np.float64)
    normalized_state = (state - state.mean(axis=1)[:, None]) / std_state[:, None]
    normalized_data = (data - mean_data[:, None]) / std_data[:, None]
    # get_corr_mtx then zeroes the rows and columns whose std is below 1e-6, testing the
    # floored stds, so it never does; a row without spread correlates 0 anyway.
    return np.asarray(normalized_state @ normalized_data.T / n, dtype=np.float64)


def _rational(distance: Float, length: Float) -> Float:
    """Return ``rational_function``, the Gaspari-Cohn taper, of ``distance / length``."""
    z = np.abs(distance) / np.abs(length)
    y = np.zeros_like(z)
    near = z <= 1
    far = (z <= 2) & ~near
    a = z[near]
    y[near] = 1 - a**5 / 4 + a**4 / 2 + 5 * a**3 / 8 - 5 * a**2 / 3
    b = z[far]
    y[far] = b**5 / 12 - b**4 / 2 + 5 * b**3 / 8 + 5 * b**2 / 3 - 5 * b - 2 / (3 * b) + 4
    return np.asarray(y, dtype=np.float64)


def reference_taper(
    ref: Arrays, shuffle: NDArray[np.int64], data_dtype: type[np.floating]
) -> Float:
    """Return ``auto_ada_loc``'s soft taper ``(n_state, n_data)``, nstd 1.

    ``auto_ada_loc`` tapers ``num_active`` rows per variable from a running count of
    ``num_active`` (``cov_regularization.py``), 60,048 for every variable of this run, all
    declared with a 3-D ``GRID`` (``pet_parity.md``, GIES notes). This equals the row
    offsets of the state only while every variable before the last has exactly that many
    rows, as here (poro, permx, permy, permz, then nn_params; asserted in the tests). The
    rest of the last variable's rows keep 1.
    """
    state = np.asarray(ref["in_state"], dtype=np.float64)
    data = np.asarray(ref["in_predicted"], dtype=np.float64)
    taper = np.ones((state.shape[0], data.shape[0]))
    start = 0
    for size in (int(s) for s in ref["in_sizes"]):
        rows = slice(start, start + min(size, TAPERED_ROWS))
        corr = _correlation(state[rows], data, data_dtype)
        shuffled = _correlation(state[rows][:, shuffle], data, data_dtype)
        # The universal threshold on the shuffled correlations' noise (median / 0.6745).
        cutoff = np.sqrt(2 * np.log(corr.shape[0])) * np.median(np.abs(shuffled), axis=0) / 0.6745
        taper[rows] = _rational(1 - np.abs(corr), (1 - cutoff)[None, :])
        start += size
    return taper


def kept_components(ref: Arrays) -> tuple[int, int, float]:
    """Return the ranks the reference and APEX keep at ``ENERGY``, and an energy for APEX.

    The reference keeps the singular values whose cumulative fraction is ``<= ENERGY``; APEX
    keeps the first rank reaching it. The energy returned lies midway between the fractions
    at the reference's rank and the one before it, so APEX keeps the reference's rank
    whatever the rounding of its own fractions.
    """
    predicted = np.asarray(ref["in_predicted"], dtype=np.float64)
    mean_model = np.asarray(ref["in_reference_prediction"], dtype=np.float64)
    scale = np.asarray(ref["in_scale_data"], dtype=np.float64)
    anomalies = (predicted - mean_model[:, None]) / scale[:, None]
    s = np.linalg.svd(anomalies, compute_uv=False)
    fraction = np.cumsum(s) / s.sum()
    pet = int(np.sum(fraction <= ENERGY))
    midway = 0.5 * (float(fraction[pet - 2]) + float(fraction[pet - 1]))
    return pet, int(np.searchsorted(fraction, ENERGY)) + 1, midway


def reference_step(ref: Arrays, taper: Float, anomaly_dtype: type[np.floating]) -> Float:
    """Return ``rlmmac_update``'s ``ini_only`` step ``(n_state, n_ensemble)`` at the replay's λ.

    ``anomaly_dtype`` is the precision of the data anomalies ``g(x_j) - g(x_mean)``. The
    reference's state scaling is left out: the run has ``SCALING NO``, so it is 1 (with
    scaling, the ``ini_only`` step would carry the factor of ``pet_parity.md``'s note on it).
    """
    state = np.asarray(ref["in_state"], dtype=np.float64)
    data = np.asarray(ref["in_predicted"], dtype=np.float64)
    mean_model = np.asarray(ref["in_reference_prediction"], dtype=np.float64)
    scale = np.asarray(ref["in_scale_data"], dtype=np.float64)
    n = data.shape[1]
    anomalies = (data.astype(anomaly_dtype) - mean_model.astype(anomaly_dtype)[:, None]).astype(
        np.float64
    )
    u, s, vt = np.linalg.svd(anomalies / scale[:, None], full_matrices=False)
    keep = (np.cumsum(s) / s.sum()) <= ENERGY
    u, s, vt = u[:, keep], s[keep], vt[keep]
    gamma = float(ref["in_damping"]) * np.sum(s**2) / len(s)
    x = vt.T @ np.diag(s / (s**2 + gamma)) @ u.T
    projection = (np.eye(n) - np.ones((n, n)) / n) / np.sqrt(n - 1)
    misfit = (np.asarray(ref["out_perturbed_observations"], dtype=np.float64) - data) / scale[
        :, None
    ]
    return np.asarray((taper * ((state @ projection) @ x)) @ misfit)


def test_the_replay_is_the_reference_run(replay: Arrays) -> None:
    # Checked by the generator against the run's stored files: its taper bit for bit, and
    # its first accepted iterate (first trial, λ = 1) to rounding.
    assert float(replay["out_taper_vs_stored_max_abs"]) == 0.0
    assert float(replay["out_state_vs_stored_max_abs"]) <= 1e-12
    assert int(replay["in_rejections"]) == 0
    assert int(replay["in_permutations_drawn"]) == 1
    assert np.all(np.asarray(replay["in_state_scaling"]) == 1.0)  # SCALING NO
    # The taper's row offsets (reference_taper): every variable before the last has
    # TAPERED_ROWS rows.
    sizes = [int(s) for s in replay["in_sizes"]]
    assert sizes[:-1] == [TAPERED_ROWS] * (len(sizes) - 1)
    assert str(replay["in_names"][-1]).lower() == "nn_params"
    # The draw had exactly one fixed point, so the reference's fix-up overwrote a slot and
    # its shuffle repeats one member and drops another (pet_parity.md).
    raw = np.asarray(replay["in_permutation"], dtype=np.int64)
    assert int(np.sum(raw == np.arange(raw.size))) == 1
    assert np.unique(reference_shuffle(raw)).size == raw.size - 1


def test_the_replicas_reproduce_the_reference(replay: Arrays, stored_taper: Float) -> None:
    shuffle = reference_shuffle(np.asarray(replay["in_permutation"], dtype=np.int64))
    taper = reference_taper(replay, shuffle, np.float32)
    assert np.abs(taper - stored_taper).max() <= 1e-12  # measured 5e-15
    del taper
    step = reference_step(replay, stored_taper, np.float32)
    expected = np.asarray(replay["out_step"], dtype=np.float64)
    assert np.abs(step - expected).max() <= 1e-12 * np.abs(expected).max()  # measured 1e-15


def test_apex_equals_the_reference_formulas_in_float64(replay: Arrays) -> None:
    names = [str(n).lower() for n in replay["in_names"]]
    sizes = [int(s) for s in replay["in_sizes"]]
    state = np.ascontiguousarray(replay["in_state"], dtype=np.float64)
    predicted = np.ascontiguousarray(replay["in_predicted"], dtype=np.float64)
    shuffle = reference_shuffle(np.asarray(replay["in_permutation"], dtype=np.int64))
    pet_rank, apex_rank, energy = kept_components(replay)
    # The documented truncation difference (pet_parity.md, GIES notes).
    assert (pet_rank, apex_rank) == (93, 94)

    local = PriorAdaptiveLocalization(
        sizes,
        1.0,
        "soft",
        variable_names=names,
        tapered_rows={"nn_params": TAPERED_ROWS},
        taper_storage="dense",
        block_rows=0,
        noise_rows="all",  # the reference's 60,048 rows are its grid's, without an actnum
    )
    # An energy that selects the reference's rank, so that APEX keeps the same components.
    method = GIES(RLMMACUpdate(energy=energy, localization=local, scale_data_anomalies=False))
    rng = InjectedShuffle(shuffle)
    method.prepare(state, predicted, [], rng)  # type: ignore[arg-type]
    updated = method.update(
        state,
        predicted,
        np.asarray(replay["out_perturbed_observations"], dtype=np.float64),
        DataErrorCovariance.diagonal(np.asarray(replay["in_cov_data"], dtype=np.float64)),
        damping=float(replay["in_damping"]),
        reference_prediction=np.asarray(replay["in_reference_prediction"], dtype=np.float64),
        rng=rng,  # type: ignore[arg-type]
    )

    taper = reference_taper(replay, shuffle, np.float64)
    assert np.abs(local.dense_taper() - taper).max() <= 1e-12  # measured 6e-15
    expected = reference_step(replay, taper, np.float64)
    del taper
    # Measured 9.4e-16 of max|step| (0.668).
    assert np.abs((updated - state) - expected).max() <= 1e-10 * np.abs(expected).max()
    # And against the reference's own step: within its float32 effects (measured 2.4e-9,
    # 3.7e-9 of max|step|),
    # far below the truncation rule's 1e-2.
    pet_step = np.asarray(replay["out_step"], dtype=np.float64)
    assert np.abs((updated - state) - pet_step).max() <= 1e-8 * np.abs(pet_step).max()
