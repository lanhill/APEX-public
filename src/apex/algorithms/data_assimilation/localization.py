"""Localization of ensemble updates: three methods behind one interface.

Ported from PET
---------------
PET module : pipt/misc_tools/cov_regularization.py (localization.auto_ada_loc,
             tapering_function, rational_function, rational_function_sigmoid,
             get_corr_mtx, _gen_loc_mask, _repos_mask), pipt/update_schemes/gies/
             rlmmac_update.py (localized branches), pipt/loop/assimilation.py (ini_only)
PET commit : 1348861b08314b8b3f3e1ccf886c7c095273e202 (not public)
Reference  : Luo, X. & Bhakta, T. (2020). Automatic and adaptive localization for
             ensemble-based history matching. J. Petroleum Sci. Eng., 184, 106559.
             doi:10.1016/j.petrol.2019.106559.
             Luo, X., Bhakta, T. & Naevdal, G. (2018). Correlation-based adaptive
             localization with applications to ensemble-based 4D-seismic history
             matching. SPE Journal, 23(2), 396-427. doi:10.2118/185936-PA.
             Gaspari, G. & Cohn, S. E. (1999), Q. J. R. Meteorol. Soc., 125, 723-757.
             Furrer, R. & Bengtsson, T. (2007), J. Multivariate Anal., 98, 227-255.
Differences: see each class; randomness comes from an explicit Generator.

Ported from PET (upstream)
--------------------------
PET module : src/pipt/localization/auto_ada_loc.py (AutoAdaptiveLocalization: corr_matrix,
             tapering_function, rational_function, rational_function_sigmoid) and its use in
             src/pipt/update_schemes/analysis/approx.py (``projection = "rank-r"``)
PET commit : e65fb1058411c8dad7ca70a09d501e0b18075e75
Reference  : Luo, X. & Bhakta, T. (2020), as above.
Differences: see :class:`ProjectedAdaptiveLocalization` (``"adaptive_projected"``).

A localization turns the unlocalized increment ``dX (X r)`` of a strategy into a
localized one. ``X`` is the strategy's gain factor ``(n_ensemble, n_data)`` acting on the
whitened innovations ``r`` ``(n_data, n_ensemble)``:

- **ensemble-space** tapering (``AdaptiveLocalization``, ``"adaptive_per_update"``):
  ``(T o dX) (X r)`` with ``T`` ``(n_state, n_ensemble)`` recomputed at every update;
- **gain-space** tapering (``PriorAdaptiveLocalization``, ``"adaptive"`` = the default, alias
  ``"adaptive_prior"``; ``DistanceLocalization``, ``"distance"``): ``(T o (dX X)) r`` with a
  fixed ``T`` ``(n_state, n_data)`` set up once by ``prepare``;
- **projected-data** tapering (``ProjectedAdaptiveLocalization``, ``"adaptive_projected"``,
  upstream PET's ``autoadaloc``): the approx update's ``T o (dX (S V^T)^T)`` in the space of
  the rank-``r`` projected data ``S V^T``, recomputed at every update. Only ``ApproxUpdate``
  can apply it (:class:`ProjectedLocalization`).

Until 2026-09-28 ``"adaptive"`` named the per-update method; run snapshots written before
then are read with ``"adaptive_per_update"`` (``services.composition.snapshot_config``).
"""

import logging
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Annotated, Any, ClassVar, Literal, Protocol, runtime_checkable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from apex.algorithms.data_assimilation.registries import localizations
from apex.core.diagnostics import EmitsDiagnostics
from apex.core.options import TEXT, TextList
from apex.domain.observations import DataKey

logger = logging.getLogger(__name__)

Taper = Literal["hard", "soft", "sigmoid"]
NoiseRows = Literal["varying", "all"]
#: Upstream PET's ``threshold`` rules (``auto_ada_loc.py``).
Threshold = Literal["adaptive", "fixed", "universal"]


class Localization(Protocol):
    """Localizes the increment of an update strategy."""

    def prepare(
        self,
        prior_state: NDArray[np.float64],
        prior_predicted: NDArray[np.float64],
        keys: Sequence[DataKey],
        rng: np.random.Generator,
    ) -> None:
        """Set up from the prior ensemble and its forecast, once, before the first update."""
        ...

    def localized_step(
        self,
        state_anomalies: NDArray[np.float64],
        gain_factor: NDArray[np.float64],
        whitened_innovations: NDArray[np.float64],
        rng: np.random.Generator | None,
    ) -> NDArray[np.float64]:
        """Return the localized increment ``(n_state, n_ensemble)``."""
        ...

    def export_state(self) -> dict[str, NDArray[np.float64]]:
        """Arrays that :meth:`prepare` computed, for checkpoints."""
        ...

    def restore_state(self, arrays: Mapping[str, NDArray[np.float64]]) -> None:
        """Restore what :meth:`export_state` returned (on resume)."""
        ...


#: A model's mask of which data each of its parameters can affect:
#: ``keys -> (n_rows, len(keys))`` booleans.
ParameterMask = Callable[[Sequence[DataKey]], NDArray[np.bool_]]


@runtime_checkable
class RestrictableLocalization(Protocol):
    """A localization that multiplies its taper's rows by a fixed structural mask.

    A model whose parameters can affect only some data (a model-error network's per-step
    blocks: their own step's data, or the later steps') declares the mask; composition
    hands it here. The mask is exact (zero where the true sensitivity
    is zero), so the product loses nothing. It is a deterministic function of the data
    keys; the taper it shapes is saved and restored as before.
    """

    def restrict(self, rows: slice, mask: ParameterMask) -> None:
        """Multiply the taper's ``rows`` by ``mask(keys)`` when it is built."""
        ...


@runtime_checkable
class LocalizedMethod(Protocol):
    """A method that can say which localization its updates use (``None``: none).

    Composition asks it, not the method's internals, e.g. to hand the localization a
    model's parameter mask.
    """

    def current_localization(self) -> Localization | None:
        """Return the localization the method's updates apply, if any."""
        ...


@runtime_checkable
class MemberLocalization(Protocol):
    """A localization that can also taper per-member gains.

    Strategies whose gain differs per member (GMAC with a member-dependent metric) give
    each member's gain factor ``G_j`` ``(n_ensemble, n_data)``, one at a time, and the
    localization returns the increments ``(n_state, n_ensemble)``. With every ``G_j``
    equal it is :meth:`Localization.localized_step`.
    """

    def localized_member_steps(
        self,
        state_anomalies: NDArray[np.float64],
        member_gains: Iterable[NDArray[np.float64]],
        whitened_innovations: NDArray[np.float64],
        rng: np.random.Generator | None,
    ) -> NDArray[np.float64]:
        """Return the localized increments ``(n_state, n_ensemble)``, column ``j`` by ``G_j``.

        It must draw every gain (the strategy records diagnostics as they are drawn) and
        raise ``ValueError`` if there are not ``n_ensemble`` of them.
        """
        ...


@runtime_checkable
class SourceLocalization(Protocol):
    """A localization with one taper per source of a constrained update.

    ``projected`` holds each source's projected innovations ``(n_ensemble, n_ensemble)``
    (data, then each constraint), column ``j`` for member ``j``.
    """

    def localized_source_steps(
        self,
        state_anomalies: NDArray[np.float64],
        projected: Sequence[NDArray[np.float64]],
        rng: np.random.Generator | None,
    ) -> NDArray[np.float64]:
        """Return ``sum_s (T_s o dX) P_s`` ``(n_state, n_ensemble)``."""
        ...


# ---------------------------------------------------------------------- kernels


def correlation(a: NDArray[np.float64], b: NDArray[np.float64]) -> NDArray[np.float64]:
    """Sample correlations between the rows of ``a`` ``(n_a, n)`` and ``b`` ``(n_b, n)``.

    PET's ``get_corr_mtx``: population standard deviations floored at an absolute 1e-6 (in
    the variables' units), so constant rows correlate as 0 and rows with a tiny spread have
    their correlations shrunk by ``std / 1e-6``.
    """
    n = a.shape[-1]
    corr: NDArray[np.float64] = _normalised(a) @ _normalised(b).T / n
    return corr


def _normalised(m: NDArray[np.float64]) -> NDArray[np.float64]:
    """Rows of ``m`` ``(n_rows, n)`` centred and divided by their std floored at 1e-6.

    Row by row: the rows of ``_normalised(m[rows])`` are those of ``_normalised(m)`` (each
    row's mean and std are reduced along its own contiguous axis).
    """
    std = np.maximum(m.std(axis=-1), 1e-6)
    result: NDArray[np.float64] = (m - m.mean(axis=-1, keepdims=True)) / std[:, None]
    return result


def derangement(rng: np.random.Generator, n: int) -> NDArray[np.int64]:
    """Return a permutation of ``range(n)`` with no fixed points.

    Draws a permutation, then moves any member left in place: several fixed points are
    rotated among themselves (as PET does); a single one is swapped with the last (or
    first) position. PET-fork overwrites instead of swapping in that case, which can
    duplicate one member and drop another; APEX swaps.
    """
    return _fix_fixed_points(rng.permutation(n))


def _fix_fixed_points(permutation: NDArray[np.int64]) -> NDArray[np.int64]:
    perm = permutation.copy()
    n = perm.size
    fixed = np.flatnonzero(perm == np.arange(n))
    if fixed.size > 1:
        # Rotate the fixed positions' values one step left (PET's index shuffle).
        perm[fixed] = perm[np.roll(fixed, -1)]
    elif fixed.size == 1:
        position = int(fixed[0])
        other = n - 1 if position < n - 1 else 0
        perm[position], perm[other] = perm[other], position
    return perm


def gaspari_cohn(z: NDArray[np.float64]) -> NDArray[np.float64]:
    """Gaspari-Cohn fifth-order piecewise rational function of ``z = distance / c``."""
    z = np.abs(z)
    y = np.zeros_like(z)
    inner, outer = z <= 1, (z > 1) & (z <= 2)
    zi, zo = z[inner], z[outer]
    y[inner] = 1 - zi**5 / 4 + zi**4 / 2 + 5 * zi**3 / 8 - 5 * zi**2 / 3
    y[outer] = zo**5 / 12 - zo**4 / 2 + 5 * zo**3 / 8 + 5 * zo**2 / 3 - 5 * zo - 2 / (3 * zo) + 4
    return y


#: A row whose range is below this share of its block's largest is constant: rounding in the
#: updates leaves differences of about 1e-16 of a constant row's values.
_CONSTANT_RANGE = 1e-10


def varying_rows(values: NDArray[np.float64], block_sizes: Sequence[int]) -> NDArray[np.bool_]:
    """Return which rows of ``values`` ``(n_rows, n)`` vary over the ensemble, ``(n_rows,)``.

    A grid's inactive cells hold one value in every member. They correlate as 0 with anything,
    so counting them in a noise level lowers it. The range ``max - min`` is exactly 0 for
    them, whatever their value (1e20 too, where a standard deviation is not 0 because the mean
    rounds). "Constant" is relative to the largest range of the row's block, so a variable
    with small values is not taken for constant.

    Raises
    ------
    ValueError
        If a value is not finite: the noise level would be undefined for the whole variable.
    """
    spread = np.ptp(values, axis=-1)
    if not np.all(np.isfinite(spread)):
        rows = np.flatnonzero(~np.isfinite(spread))
        raise ValueError(
            f"{rows.size} state rows hold values that are not finite (the first: row {rows[0]}), "
            "so no correlation threshold can be estimated"
        )
    result = np.empty(spread.shape, dtype=np.bool_)
    start = 0
    for size in block_sizes:
        block = spread[start : start + size]
        result[start : start + size] = block > _CONSTANT_RANGE * block.max()
        start += size
    return result


def _noise_level(
    shuffled: NDArray[np.float64], counted: NDArray[np.bool_] | None
) -> tuple[NDArray[np.float64], int]:
    """Return ``sigma = median|rho_s| / 0.6745`` per column, and the number of rows it counts.

    ``shuffled``: a block's correlations with a shuffled ensemble ``(n_rows, n_columns)``;
    ``counted``: its rows to count (``None``: all). With none to count, ``sigma`` is 0.
    """
    if counted is not None and not counted.all():
        shuffled = shuffled[counted]
    if shuffled.shape[0] == 0:
        return np.zeros(shuffled.shape[1]), 0
    noise: NDArray[np.float64] = np.median(np.abs(shuffled), axis=0) / 0.6745
    return noise, shuffled.shape[0]


def universal_levels(
    state: NDArray[np.float64],
    predicted: NDArray[np.float64],
    block_sizes: Sequence[int],
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    """Return the universal threshold per state variable and datum, ``(n_blocks, n_data)``.

    For the strategies that select data per row (``adaptive_rows``, ``ert_adaptive``) when
    fewer than 10 members are left: ``sqrt(2 ln n) sigma``, ``sigma`` from the plain sample
    correlations of ``predicted`` ``(n_data, N)`` with the shuffled ``state``
    ``(n_state, N)``, counting the ``n`` rows of the variable that vary.
    """
    if sum(block_sizes) != state.shape[0]:
        raise ValueError(f"block sizes {list(block_sizes)} do not add up to {state.shape[0]} rows")

    def normalised(m: NDArray[np.float64]) -> NDArray[np.float64]:
        centred = m - m.mean(axis=-1, keepdims=True)
        norm = np.sqrt((centred * centred).sum(axis=-1, keepdims=True))
        return np.divide(centred, norm, out=np.zeros_like(centred), where=norm > 0)

    order = derangement(rng, state.shape[-1])
    data = normalised(predicted)
    varies = varying_rows(state, block_sizes)
    levels = np.zeros((len(block_sizes), data.shape[0]))
    start = 0
    for index, size in enumerate(block_sizes):
        rows = start + np.flatnonzero(varies[start : start + size])
        start += size
        if rows.size == 0:
            continue
        shuffled = normalised(state[rows][:, order])
        width = max(1, _CORRELATION_ELEMENTS // rows.size)
        for c in range(0, data.shape[0], width):
            noise, count = _noise_level(shuffled @ data[c : c + width].T, None)
            levels[index, c : c + width] = _universal_cutoff(noise, count, 1.0)
    return levels


def block_of_rows(
    block_sizes: Sequence[int] | None, rows: NDArray[np.intp] | NDArray[np.int64]
) -> NDArray[np.intp]:
    """Return the index of the block each of ``rows`` lies in (``None``: one block)."""
    if block_sizes is None:
        return np.zeros(rows.shape, dtype=np.intp)
    return np.searchsorted(np.cumsum(block_sizes), rows, side="right")


def adaptive_taper(
    corr: NDArray[np.float64],
    corr_shuffled: NDArray[np.float64] | None,
    block_sizes: Sequence[int],
    threshold_scale: float,
    taper: Taper,
    fixed: float | None = None,
    exempt: Sequence[bool] = (),
    counted: NDArray[np.bool_] | None = None,
) -> NDArray[np.float64]:
    """Taper correlations against their noise level, per state block and column.

    For each state variable (row block) and column, the noise level is estimated from the
    correlations with a shuffled ensemble, ``sigma = median|rho_s| / 0.6745``, and the
    threshold is ``threshold_scale * sqrt(2 ln n_block) * sigma`` (universal threshold);
    with ``fixed`` the threshold is that value everywhere and ``corr_shuffled`` is not
    needed (e.g. ``3/sqrt(N)``: three standard deviations of a sample correlation with
    ``N`` members when there is none; Vossepoel, Evensen & van Leeuwen 2025, eq. 6, as
    ``adaptive_rows``). ``hard`` keeps correlations above it; ``soft`` applies
    Gaspari-Cohn to ``(1 - |rho|) / (1 - threshold)``; ``sigmoid`` is PET's
    ``expit(50 (|rho| - (1 - threshold_scale)))``, which does not use the universal
    threshold (with ``fixed``: ``expit(50 (|rho| - fixed))``). The blocks flagged in
    ``exempt`` (one flag per block, or none) are not localized: their rows are 1. Only the
    rows flagged in ``counted`` ``(n_rows,)`` count in ``sigma`` and ``n_block`` (``None``:
    all; :func:`varying_rows` leaves out inactive cells).
    """
    if sum(block_sizes) != corr.shape[0]:
        raise ValueError(f"block sizes {list(block_sizes)} do not add up to {corr.shape[0]} rows")
    if exempt and len(exempt) != len(block_sizes):
        raise ValueError(f"{len(exempt)} exemption flags for {len(block_sizes)} blocks")
    result = np.empty_like(corr)
    start = 0
    for index, size in enumerate(block_sizes):
        rows = slice(start, start + size)
        if exempt and exempt[index]:
            result[rows] = 1.0  # no threshold, and no warning about one
            start += size
            continue
        magnitude = np.abs(corr[rows])
        if fixed is not None:
            n_counted = size
            cutoff = np.full(corr.shape[1], float(fixed))
        else:
            if corr_shuffled is None:
                raise ValueError("the universal threshold needs the shuffled correlations")
            noise, n_counted = _noise_level(
                corr_shuffled[rows], None if counted is None else counted[rows]
            )
            cutoff = _universal_cutoff(noise, n_counted, threshold_scale)
        hopeless = _hopeless(cutoff, n_counted)
        result[rows] = _taper_values(magnitude, cutoff, taper, fixed, threshold_scale)
        result[rows][:, hopeless] = 0.0
        start += size
    return result


#: A default threshold 3/sqrt(N) above this (fewer than 36 members) is warned about.
_HIGH_THRESHOLD = 0.5


def _log_threshold(
    name: str, threshold: str, members: int, default: float | None = None, taper: Taper = "hard"
) -> None:
    """Log the chosen threshold; ``default`` is ``3/sqrt(N)`` when that is the one used."""
    logger.info("%s: correlation threshold %s, %d members", name, threshold, members)
    if default is not None and default >= 1.0:
        warn_few_members(name, members, taper)
    elif default is not None and default > _HIGH_THRESHOLD:
        logger.warning(
            "%s: with %d members the default threshold 3/sqrt(N) = %.2g keeps only strong "
            "correlations, so most of the state is hardly updated; give a lower cutoff to keep "
            "more (and more noise)", name, members, default,
        )  # fmt: skip


def few_members_taper(taper: Taper) -> Taper:
    """Return the taper used with the universal threshold when fewer than 10 members are left.

    ``soft`` for ``sigmoid`` (the user's decision, 2026-12-16): PET's sigmoid does not use the
    universal threshold, and would keep at least half of every correlation.
    """
    return "soft" if taper == "sigmoid" else taper


def warn_few_members(name: str, members: int, taper: Taper = "hard") -> None:
    """Warn that the universal threshold replaces ``3/sqrt(N)`` for ``members`` (below 10)."""
    logger.warning(
        "%s: %d members are left, for which the default threshold 3/sqrt(N) keeps nothing; "
        "updates with them use the universal threshold, estimated from a shuffled ensemble. For "
        "a large variable it often keeps nothing either; for one with a single varying value it "
        "is 0, so every correlation counts (a hard taper does not localize that variable)%s",
        name, members,
        "; the soft taper (Gaspari-Cohn) replaces the sigmoid" if taper == "sigmoid" else "",
    )  # fmt: skip


def too_few(members: int) -> bool:
    """Whether ``3/sqrt(N)`` would keep nothing (fewer than 10 members).

    A run starts with at least 10 (``check_members``), but failed members can leave fewer.
    Stopping there would lose the simulations made, and every resume would stop again, so the
    update uses the universal threshold (the user's decision, 2026-12-16).
    """
    return 3.0 / math.sqrt(members) >= 1.0


def _noise_bound(members: int) -> float:
    """Return ``3/sqrt(N)``, three standard deviations of a sample correlation where there is none.

    Raises
    ------
    ValueError
        If it is 1 or more (fewer than 10 members): nothing would be kept.
    """
    value = 3.0 / math.sqrt(members)
    if value >= 1.0:
        raise ValueError(
            f"the fixed threshold 3/sqrt(N) = {value:.3g} keeps nothing with {members} "
            "members: give cutoff below 1, or threshold = 'universal'"
        )
    return value


def _universal_cutoff(
    noise: NDArray[np.float64], size: int, threshold_scale: float
) -> NDArray[np.float64]:
    """Return the universal threshold ``scale sqrt(2 ln n) sigma`` of a block of ``size`` rows."""
    cutoff: NDArray[np.float64] = (
        threshold_scale * math.sqrt(2 * math.log(size)) * noise if size > 1 else noise * 0
    )
    return cutoff


def _hopeless(cutoff: NDArray[np.float64], counted: int) -> NDArray[np.bool_]:
    """Return the columns whose cutoff is 1 or more, with a warning if there are any.

    A correlation magnitude never exceeds 1, so a cutoff >= 1 means nothing in the column is
    distinguishable from noise. PET-fork's soft taper uses |1 - cutoff| there and reverses
    (more noise, less localization); APEX sets such columns to 0.
    """
    hopeless: NDArray[np.bool_] = cutoff >= 1
    if np.any(hopeless):
        logger.warning(
            "adaptive localization: %d of %d columns have a noise cutoff >= 1 "
            "(ensemble too small for a block of %d counted rows); their updates are zeroed",
            int(hopeless.sum()),
            hopeless.size,
            counted,
        )
    return hopeless


def _taper_values(
    magnitude: NDArray[np.float64],
    cutoff: NDArray[np.float64],
    taper: Taper,
    fixed: float | None,
    threshold_scale: float,
) -> NDArray[np.float64]:
    """Return the taper of correlation magnitudes ``(n_rows, n_columns)`` against ``cutoff``."""
    if taper == "hard":
        return (magnitude > cutoff[None, :]).astype(np.float64)
    if taper == "soft":
        return gaspari_cohn((1 - magnitude) / (1 - cutoff[None, :]))
    if taper == "sigmoid":
        centre = fixed if fixed is not None else 1 - threshold_scale
        values: NDArray[np.float64] = 1 / (1 + np.exp(-50 * (magnitude - centre)))
        return values
    raise ValueError(f"taper must be 'hard', 'soft' or 'sigmoid', got {taper!r}")


def pearson_correlation(
    a: NDArray[np.float64], b: NDArray[np.float64], eps: float = 1e-6
) -> NDArray[np.float64]:
    """Sample correlations of the rows of ``a`` ``(n_a, n)`` and ``b`` ``(n_b, n)``, ``(n_a, n_b)``.

    Upstream PET's ``corr_matrix``: ``np.corrcoef``, with the rows (of ``a``) and columns
    (of ``b``) whose population standard deviation is below ``eps`` set to 0. Unlike
    :func:`correlation`, nearly constant rows are not shrunk.
    """
    std_a, std_b = a.std(axis=-1), b.std(axis=-1)
    centred_a = a - a.mean(axis=-1, keepdims=True)
    centred_b = b - b.mean(axis=-1, keepdims=True)
    # Dividing by the std only where it clears eps leaves the others' rows at 0 (PET zeroes
    # them after np.corrcoef, which gives NaN or noise there).
    scale_a = np.divide(1.0, std_a, out=np.zeros_like(std_a), where=std_a >= eps)
    scale_b = np.divide(1.0, std_b, out=np.zeros_like(std_b), where=std_b >= eps)
    corr: NDArray[np.float64] = (
        (centred_a * scale_a[:, None]) @ (centred_b * scale_b[:, None]).T / a.shape[-1]
    )
    return corr


def threshold_taper(
    corr: NDArray[np.float64],
    corr_shuffled: NDArray[np.float64],
    block_sizes: Sequence[int],
    threshold: Threshold,
    cutoff: float,
    taper: Taper,
    counted: NDArray[np.bool_] | None = None,
) -> NDArray[np.float64]:
    """Taper correlations against their noise level, per state block and column (upstream PET).

    Upstream PET's ``tapering_function``. For each state block and column the noise level is
    ``sigma = median|rho_s| / 0.6745`` over the block's shuffled correlations, and the
    threshold is ``cutoff * sigma`` (``"adaptive"``), ``cutoff`` (``"fixed"``) or
    ``sqrt(2 ln n_block) * sigma`` (``"universal"``). ``hard`` keeps ``|rho| > threshold``;
    ``soft`` is Gaspari-Cohn of ``(1 - |rho|) / (1 - threshold)``; ``sigmoid`` is
    ``expit(50 (|rho| - threshold))``.

    Parameters
    ----------
    corr, corr_shuffled
        Correlations with the ensemble and with a shuffled one, ``(n_state, n_columns)``.
    block_sizes
        State block sizes; they add up to ``n_state``.
    counted
        The rows that count in ``sigma`` and ``n_block``, ``(n_state,)`` (``None``: all).

    Returns
    -------
    NDArray
        The taper, ``(n_state, n_columns)``, in ``[0, 1]``.
    """
    if corr.shape != corr_shuffled.shape:
        raise ValueError(f"correlation shapes differ: {corr.shape} and {corr_shuffled.shape}")
    if sum(block_sizes) != corr.shape[0]:
        raise ValueError(f"block sizes {list(block_sizes)} do not add up to {corr.shape[0]} rows")
    result = np.empty_like(corr)
    start = 0
    for size in block_sizes:
        rows = slice(start, start + size)
        magnitude = np.abs(corr[rows])
        noise, n_counted = _noise_level(
            corr_shuffled[rows], None if counted is None else counted[rows]
        )  # (n_columns,)
        if threshold == "fixed":
            level = np.full(noise.shape, cutoff)
        elif threshold == "universal":
            level = math.sqrt(2 * math.log(max(n_counted, 1))) * noise
        elif threshold == "adaptive":
            level = cutoff * noise
        else:
            raise ValueError(
                f"threshold must be 'adaptive', 'fixed' or 'universal', got {threshold!r}"
            )
        # |rho| <= 1, so a threshold >= 1 keeps nothing distinguishable from noise. Upstream's
        # soft taper then takes Gaspari-Cohn's inner branch at z <= 0, giving values above 1
        # (it amplifies), and its sigmoid up to 0.5; APEX zeroes the column. The universal
        # threshold reaches this at ordinary sizes (field blocks of 1e5 cells, N <~ 25).
        hopeless = level >= 1
        if np.any(hopeless):
            # Only the universal threshold depends on the block's rows (sqrt(2 ln n) sigma):
            # a fixed one is its value, an adaptive one its cutoff times the noise level.
            if threshold == "fixed":
                cause = f"the fixed threshold {cutoff:.3g}"
            elif threshold == "adaptive":
                cause = f"the adaptive cutoff {cutoff:.3g} times the noise level"
            else:
                cause = f"ensemble too small for a block of {n_counted} counted rows"
            logger.warning(
                "adaptive_projected localization: %d of %d columns of the state block at "
                "rows %d-%d have a threshold >= 1 (%s); their updates are zeroed",
                int(hopeless.sum()),
                hopeless.size,
                start,
                start + size - 1,
                cause,
            )
        block = result[rows]
        if taper == "hard":
            block[:] = magnitude > level[None, :]
        elif taper == "soft":
            with np.errstate(divide="ignore", invalid="ignore"):
                block[:] = gaspari_cohn((1 - magnitude) / (1 - level[None, :]))
        elif taper == "sigmoid":
            block[:] = 1 / (1 + np.exp(-50 * (magnitude - level[None, :])))
        else:
            raise ValueError(f"taper must be 'hard', 'soft' or 'sigmoid', got {taper!r}")
        block[:, hopeless] = 0.0
        start += size
    return result


# ---------------------------------------------------------------------- methods


def _unlocalized_blocks(
    unlocalized: Sequence[str], variable_names: Sequence[str] | None, block_sizes: Sequence[int]
) -> tuple[bool, ...]:
    """Return per state block whether it is named in ``unlocalized`` (``()`` for none).

    Raises
    ------
    ValueError
        If a name is not a state variable, or the variables' names are not known.
    """
    if isinstance(unlocalized, str):
        raise ValueError(f"unlocalized must be a list of state variables, got {unlocalized!r}")
    if not unlocalized:
        return ()
    if variable_names is None or len(variable_names) != len(block_sizes):
        raise ValueError(
            "unlocalized needs the variables' names, which only a history-matching "
            "[method.localization] supplies (from [state])"
        )
    # Matched in any case, as distance_entries' parameters (entry_localization).
    lowered = {name.lower() for name in unlocalized}
    unknown = sorted(n for n in unlocalized if n.lower() not in {v.lower() for v in variable_names})
    if unknown:
        raise ValueError(
            f"unlocalized names {unknown}, which are not state variables ({list(variable_names)})"
        )
    flags = tuple(name.lower() in lowered for name in variable_names)
    if all(flags):
        logger.warning("every state variable is unlocalized (%s): the localization changes "
                       "nothing; leave it out instead", ", ".join(variable_names))  # fmt: skip
    return flags


class _Frozen:
    """A parameter mask of zeros: the rows of a frozen variable (``frozen``)."""

    def __init__(self, rows: int) -> None:
        self.rows = rows

    def __call__(self, keys: Sequence[DataKey]) -> NDArray[np.bool_]:
        """Return ``(rows, len(keys))`` falses."""
        return np.zeros((self.rows, len(keys)), dtype=bool)


def _split_tapered_rows(
    tapered_rows: Mapping[str, int],
    variable_names: Sequence[str] | None,
    block_sizes: Sequence[int],
    exempt: Sequence[bool],
) -> tuple[tuple[int, ...], tuple[bool, ...]]:
    """Split each named variable's block into its first ``n`` rows and an unlocalized rest.

    Returns the new block sizes and exemption flags (one per block); the rows keep their
    order, so a taper over the new blocks has the original row layout.

    Raises
    ------
    ValueError
        If a name is not a state variable or is unlocalized, or ``n`` is not in
        ``1..size``.
    """
    if variable_names is None:
        raise ValueError("tapered_rows needs the variables' names (set from the state layout)")
    flags = list(exempt) if exempt else [False] * len(block_sizes)
    for name, count in tapered_rows.items():
        if isinstance(count, bool) or not isinstance(count, (int, np.integer)):
            raise ValueError(f"tapered_rows[{name!r}] must be a whole number, got {count!r}")
    lowered = {name.lower(): int(n) for name, n in tapered_rows.items()}
    unknown = sorted(
        n for n in tapered_rows if n.lower() not in {v.lower() for v in variable_names}
    )
    if unknown:
        raise ValueError(
            f"tapered_rows names {unknown}, which are not state variables ({list(variable_names)})"
        )
    sizes: list[int] = []
    flagged: list[bool] = []
    for name, size, exempted in zip(variable_names, block_sizes, flags, strict=True):
        n = lowered.get(name.lower())
        if n is None:
            sizes.append(size)
            flagged.append(exempted)
            continue
        if exempted:
            raise ValueError(f"{name!r} is in both unlocalized and tapered_rows")
        if not 1 <= n <= size:
            raise ValueError(f"tapered_rows[{name!r}] must be in 1..{size}, got {n}")
        sizes.append(n)
        flagged.append(False)
        if n < size:
            sizes.append(size - n)
            flagged.append(True)
    return tuple(sizes), tuple(flagged)


class _AdaptiveBase(EmitsDiagnostics):
    def __init__(
        self,
        block_sizes: Sequence[int],
        threshold_scale: float | None = None,
        taper: Taper = "hard",
        threshold: Literal["universal", "fixed"] | None = None,
        cutoff: float | None = None,
        unlocalized: TextList = (),
        variable_names: Sequence[str] | None = None,
        noise_rows: NoiseRows = "varying",
    ) -> None:
        if noise_rows not in ("varying", "all"):
            raise ValueError(f"noise_rows must be 'varying' or 'all', got {noise_rows!r}")
        self.noise_rows: NoiseRows = noise_rows
        if not block_sizes or any(size < 1 for size in block_sizes):
            raise ValueError(
                f"block_sizes must be positive state-variable sizes, got {block_sizes}"
            )
        self._exempt = _unlocalized_blocks(unlocalized, variable_names, block_sizes)
        if threshold_scale is not None and threshold_scale <= 0:
            raise ValueError(f"threshold_scale must be positive, got {threshold_scale}")
        if threshold is None:
            # A configuration that scales the universal threshold asks for it: it keeps what it
            # computed when that threshold was the default (until 2026-12-16).
            threshold = "fixed" if threshold_scale is None else "universal"
        if taper not in ("hard", "soft", "sigmoid"):
            raise ValueError(f"taper must be 'hard', 'soft' or 'sigmoid', got {taper!r}")
        if threshold not in ("universal", "fixed"):
            raise ValueError(f"threshold must be 'universal' or 'fixed', got {threshold!r}")
        if threshold == "universal" and cutoff is not None:
            raise ValueError(
                "cutoff is the fixed threshold: give it with threshold = 'fixed' (the default "
                "without threshold_scale)"
            )
        if threshold == "fixed" and threshold_scale not in (None, 1.0):
            raise ValueError(
                "threshold_scale scales the universal threshold: with threshold = 'fixed' give "
                "the threshold itself as cutoff"
            )
        if cutoff is not None and not 0 < cutoff < 1:
            raise ValueError(f"cutoff must be in (0, 1), got {cutoff}")
        self.block_sizes = tuple(int(size) for size in block_sizes)
        self.threshold_scale = 1.0 if threshold_scale is None else threshold_scale
        self.taper: Taper = taper
        self.threshold: Literal["universal", "fixed"] = threshold
        self.cutoff = cutoff
        self._announced: int | None = None
        self._restrictions: list[tuple[slice, ParameterMask]] = []

    def _taper(
        self, a: NDArray[np.float64], b: NDArray[np.float64], rng: np.random.Generator
    ) -> NDArray[np.float64]:
        # The shuffle is drawn either way, so the localization stream is the same (the
        # fixed threshold does not need the shuffled copy itself).
        order = derangement(rng, a.shape[-1])
        self._announce(a.shape[-1])
        # Unlocalized variables (``exempt``) keep their whole step (rows of ones): their
        # correlations with the data may be real but weak per entry (a network's weights),
        # and are not computed (a large network's would be two dense (n_rows, n_columns)
        # temporaries). Without exemptions the path is the plain one, bit for bit.
        if any(self._exempt):
            keep = np.repeat(~np.asarray(self._exempt), self.block_sizes)
            sizes = [n for n, e in zip(self.block_sizes, self._exempt, strict=True) if not e]
            taper = np.ones((a.shape[0], b.shape[0]))
            if sizes:
                taper[keep] = self._tapered(a[keep], b, order, sizes)
            return taper
        return self._tapered(a, b, order, self.block_sizes)

    def _tapered(
        self,
        a: NDArray[np.float64],
        b: NDArray[np.float64],
        order: NDArray[np.int64],
        sizes: Sequence[int],
    ) -> NDArray[np.float64]:
        """Return the taper of ``a``'s rows (blocks ``sizes``) against ``b``'s."""
        fixed = self._fixed_or_none(a.shape[-1])
        if fixed is not None:
            taper = adaptive_taper(correlation(a, b), None, sizes, 1.0, self.taper, fixed=fixed)
        else:
            taper = adaptive_taper(
                correlation(a, b),
                correlation(a[:, order], b),
                sizes,
                self.threshold_scale,
                self._taper_rule(a.shape[-1]),
                counted=self._counted(a, sizes),
            )
        return taper

    def _counted(self, a: NDArray[np.float64], sizes: Sequence[int]) -> NDArray[np.bool_] | None:
        """Return the rows the noise level counts (``None``: all)."""
        return varying_rows(a, sizes) if self.noise_rows == "varying" else None

    def check_members(self, n: int) -> None:
        """Refuse an ensemble of ``n`` members a fixed ``3/sqrt(N)`` threshold keeps nothing with.

        Called when a run is validated, so the refusal comes before any simulation (as
        ``adaptive_rows``', #216). A run whose failed members leave fewer than 10 goes on
        with the universal threshold (:func:`too_few`).

        Raises
        ------
        ValueError
            If ``threshold = "fixed"`` without ``cutoff`` and ``3/sqrt(n)`` is 1 or more, and
            some variable is localized.
        """
        if self._uses_default():
            _noise_bound(n)

    def _announce(self, members: int) -> None:
        """Log which threshold the options chose, again when the members' number changes."""
        if self._announced == members or (self._exempt and all(self._exempt)):
            return
        self._announced = members
        default = 3.0 / math.sqrt(members) if self._uses_default() else None
        if self.threshold != "fixed" or (default is not None and default >= 1.0):
            found = f"estimated (universal, threshold_scale = {self.threshold_scale:g})"
        elif default is not None:
            found = f"fixed, {default:.3g} (3/sqrt(N))"
        else:
            found = f"fixed, {self.cutoff:.3g} (cutoff)"
        _log_threshold(type(self).__name__, found, members, default, self.taper)

    def _uses_default(self) -> bool:
        """Whether the threshold is ``3/sqrt(N)`` and some variable is localized."""
        exempt = bool(self._exempt) and all(self._exempt)
        return self.threshold == "fixed" and self.cutoff is None and not exempt

    def _taper_rule(self, members: int) -> Taper:
        """Return the taper used with ``members`` (:func:`few_members_taper` below 10)."""
        if self._uses_default() and too_few(members):
            return few_members_taper(self.taper)
        return self.taper

    def _fixed_or_none(self, members: int) -> float | None:
        """Return the fixed threshold; ``None``: estimate it, or nothing is localized.

        ``cutoff``, or ``3/sqrt(N)`` for ``N`` members; below 10, where that keeps nothing,
        the universal threshold is estimated instead (:meth:`_announce` warns).
        """
        if self.threshold != "fixed" or (self._exempt and all(self._exempt)):
            return None
        if self.cutoff is not None:
            return self.cutoff
        if too_few(members):
            return None
        return _noise_bound(members)


@localizations.register("adaptive_per_update")
class AdaptiveLocalization(_AdaptiveBase):
    """Automatic and adaptive localization, recomputed at every update (PET ``autoadaloc``).

    Correlates the state anomalies with the ensemble-projected innovations ``X r``
    ``(n_ensemble, n_ensemble)`` and applies ``(T o dX) (X r)``.

    Parameters
    ----------
    block_sizes
        Sizes of the state variables (set from the state layout).
    threshold_scale
        Multiplier of the universal threshold (PET ``autoadaloc`` value, ``nstd``), default 1.
        Giving it selects ``threshold = "universal"``.
    taper
        ``"hard"`` (default), ``"soft"`` or ``"sigmoid"`` (PET ``type``).
    threshold
        ``"fixed"`` (default since 2026-12-16, unless ``threshold_scale`` is given):
        ``cutoff`` for every datum and cell; ``"universal"``: ``threshold_scale *
        sqrt(2 ln n_block) * sigma`` from the shuffled correlations, over the ``n_block`` rows
        of the variable that ``noise_rows`` counts. The universal threshold
        grows with the block's size, so with many cells and few members it can keep almost
        nothing (0.45 for 18,000 cells and 100 members); a fixed one does not.
    cutoff
        The fixed threshold, in ``(0, 1)``; by default ``3/sqrt(N)`` for ``N`` members, three
        standard deviations of a sample correlation where there is none (Vossepoel, Evensen &
        van Leeuwen 2025, eq. 6; 0.3 at 100), which needs at least 10 members
        to start (if failed members leave fewer, the universal one is used). Only with
        ``threshold = "fixed"``, which also takes no ``threshold_scale``. The ``hard`` taper
        keeps exactly ``|rho| > cutoff``;
        ``soft`` (Gaspari-Cohn of ``(1 - |rho|) / (1 - cutoff)``) reaches 0 only at
        ``|rho| = 2 cutoff - 1``, so below 0.5 it keeps a little of every correlation.
    unlocalized
        State variables updated without localization (their taper rows are 1), e.g. a
        model-error network's parameters ``nn_params``, whose single weights correlate too
        weakly with the data for the threshold and are all switched off otherwise (5Spots,
        2026-11-07: 0.0025% kept). Default none.
    variable_names
        Names of the state variables (set from the state layout).
    noise_rows
        Which rows an estimated threshold counts: ``"varying"`` (default) leaves out rows
        constant over the ensemble, such as a grid's inactive cells; ``"all"`` counts them
        too, which lowers the threshold and lets noise through (the rule until 2026-12-16;
        runs started before resume with it). Unused by a fixed threshold.

    Differences from PET: the shuffle comes from the run's ``localization`` stream (a
    true derangement); thresholds are per state variable of the layout (PET: per
    ``prod(FIELD)`` rows); columns whose cutoff is >= 1 are zeroed rather than reversed; the
    default threshold is ``3/sqrt(N)`` (PET: the universal one).
    """

    available_diagnostics: ClassVar[Mapping[str, str]] = {
        "taper": (
            "ensemble-space taper of dX, (n_state, N), per update; with constraints one per "
            "source, (n_sources, n_state, N)"
        )
    }

    def prepare(
        self,
        prior_state: NDArray[np.float64],
        prior_predicted: NDArray[np.float64],
        keys: Sequence[DataKey],
        rng: np.random.Generator,
    ) -> None:
        """Nothing to set up: the taper is recomputed at every update."""

    def localized_step(
        self,
        state_anomalies: NDArray[np.float64],
        gain_factor: NDArray[np.float64],
        whitened_innovations: NDArray[np.float64],
        rng: np.random.Generator | None,
    ) -> NDArray[np.float64]:
        """Return ``(T o dX) (X r)`` with ``T`` from correlations of ``dX`` and ``X r``."""
        if rng is None:
            raise ValueError("AdaptiveLocalization needs a random generator for its shuffle")
        projected = gain_factor @ whitened_innovations  # X r, (n_ensemble, n_ensemble)
        taper = self._taper(state_anomalies, projected, rng)
        self.last_taper = taper  # for diagnostics and plots, not checkpointed
        self._diagnostics.add("localization", "taper", taper)
        step: NDArray[np.float64] = (taper * state_anomalies) @ projected
        return step

    def localized_member_steps(
        self,
        state_anomalies: NDArray[np.float64],
        member_gains: Iterable[NDArray[np.float64]],
        whitened_innovations: NDArray[np.float64],
        rng: np.random.Generator | None,
    ) -> NDArray[np.float64]:
        """Return ``(T o dX) P`` with ``P[:, j] = G_j r_j`` and ``T`` from ``dX`` and ``P``.

        The per-member form of :meth:`localized_step` (whose ``X r`` has columns ``X r_j``).
        """
        if rng is None:
            raise ValueError("AdaptiveLocalization needs a random generator for its shuffle")
        columns = [g @ whitened_innovations[:, j] for j, g in enumerate(member_gains)]
        if len(columns) != whitened_innovations.shape[1]:
            raise ValueError(
                f"{len(columns)} member gains for {whitened_innovations.shape[1]} members"
            )
        projected = np.stack(columns, axis=-1)  # (n_ensemble, n_ensemble)
        taper = self._taper(state_anomalies, projected, rng)
        self.last_taper = taper
        self._diagnostics.add("localization", "taper", taper)
        step: NDArray[np.float64] = (taper * state_anomalies) @ projected
        return step

    def localized_source_steps(
        self,
        state_anomalies: NDArray[np.float64],
        projected: Sequence[NDArray[np.float64]],
        rng: np.random.Generator | None,
    ) -> NDArray[np.float64]:
        """Return ``sum_s (T_s o dX) P_s``, one taper per source.

        C-GIES's localization (Luo & Cruz 2022; manuscript eq.
        ``GMAC_constrained_update_formula_corrLoc``):
        ``P_s`` ``(n_ensemble, n_ensemble)`` holds source ``s``'s projected innovations
        (data, each constraint), column ``j`` for member ``j``, and ``T_s`` comes from the
        correlations of ``dX`` with ``P_s``, as :meth:`localized_step`'s.
        """
        if rng is None:
            raise ValueError("AdaptiveLocalization needs a random generator for its shuffle")
        step = np.zeros_like(state_anomalies)
        tapers = []
        for source in projected:
            taper = self._taper(state_anomalies, source, rng)
            tapers.append(taper)
            step += (taper * state_anomalies) @ source
        if tapers:
            self.last_taper = tapers[0]
        # One taper per source (data, then each constraint): (n_sources, n_state, N).
        self._diagnostics.add("localization", "taper", lambda: np.stack(tapers))
        return step

    def export_state(self) -> dict[str, NDArray[np.float64]]:
        """No state to checkpoint."""
        return {}

    def restore_state(self, arrays: Mapping[str, NDArray[np.float64]]) -> None:
        """No state to restore."""


#: The largest taper kept in memory unasked (``keep_taper`` left out), in bytes: 8 GB.
KEPT_TAPER_BYTES = 8 * 10**9

#: Rows of a taper packed or unpacked at a time (bounds the temporaries).
_TAPER_CHUNK = 4096


def pack_taper(taper: NDArray[np.float64]) -> dict[str, NDArray[Any]]:
    """Return a fixed gain taper ``(n_state, n_data)`` encoded exactly for a checkpoint.

    A dense taper is ``n_state x n_data`` doubles: 24 GB for 418,539 unknowns (a model-error
    network's weights among them) against 7,260 data (Norne, 2026-11-26), written at every
    checkpoint. Two exact savings:

    - rows that are all exactly ``1.0`` (unlocalized variables, :func:`_unlocalized_blocks`)
      are recorded as a bitmask (``taper_ones``) and rebuilt;
    - when every other entry is exactly ``+0.0`` or ``1.0`` (the ``hard`` adaptive taper, the
      default), those rows are stored as bits, each row packed to whole bytes
      (``taper_bits``), else as doubles (``taper_rows``; ``soft``, ``sigmoid`` and distance
      tapers).

    ``-0.0`` is not binary here (its bits differ from ``+0.0``), so :func:`unpack_taper`
    returns the same bits and a resume stays bit-identical. The masks and bits are computed in
    chunks of :data:`_TAPER_CHUNK` rows (no full-size temporaries); the doubles path copies the
    localized rows, an array of the size it stores.

    Parameters
    ----------
    taper
        The taper, ``(n_state, n_data)``.

    Returns
    -------
    dict
        ``taper_shape`` ``(2,)`` int64, ``taper_ones`` packed ``(n_state,)`` bits, and
        ``taper_bits`` ``(n_rows, ceil(n_data / 8))`` uint8 or ``taper_rows``
        ``(n_rows, n_data)`` float64, ``n_rows`` the rows not all ones.
    """
    if taper.ndim != 2:
        raise ValueError(f"a taper is (n_state, n_data), got shape {taper.shape}")
    taper = np.ascontiguousarray(taper, dtype=np.float64)
    n_state = taper.shape[0]
    chunks = range(0, n_state, _TAPER_CHUNK)
    ones = np.concatenate(
        [np.all(taper[k : k + _TAPER_CHUNK] == 1.0, axis=1) for k in chunks]
    ) if n_state else np.zeros(0, dtype=bool)  # fmt: skip
    # Exactly +0.0 (all bits zero) or 1.0: then the bits rebuild the same doubles.
    binary = all(
        bool(np.all((block.view(np.uint64) == 0) | (block == 1.0)))
        for block in (taper[k : k + _TAPER_CHUNK] for k in chunks)
    )
    packed: dict[str, NDArray[Any]] = {
        "taper_shape": np.array(taper.shape, dtype=np.int64),
        "taper_ones": np.packbits(ones),
    }
    rows = np.flatnonzero(~ones)
    if binary:
        packed["taper_bits"] = np.concatenate(
            [np.packbits(taper[rows[k : k + _TAPER_CHUNK]] == 1.0, axis=1)
             for k in range(0, rows.size, _TAPER_CHUNK)]
        ) if rows.size else np.zeros((0, (taper.shape[1] + 7) // 8), dtype=np.uint8)  # fmt: skip
    else:
        packed["taper_rows"] = np.ascontiguousarray(taper[rows])
    return packed


def unpack_taper(arrays: Mapping[str, NDArray[Any]]) -> NDArray[np.float64] | None:
    """Return the taper of :func:`pack_taper`'s arrays, an older dense ``taper``, or ``None``.

    Raises
    ------
    ValueError
        If the packed arrays do not fit their shape.
    """
    if "taper" in arrays:  # a checkpoint written before the taper was packed (2026-11-26)
        return np.ascontiguousarray(arrays["taper"], dtype=np.float64)
    if "taper_shape" not in arrays:
        return None
    n_state, n_data = (int(n) for n in np.asarray(arrays["taper_shape"]))
    mask = np.asarray(arrays["taper_ones"], dtype=np.uint8)
    if mask.size != (n_state + 7) // 8:
        raise ValueError(f"packed taper's row mask has {mask.size} bytes, {n_state} rows need "
                         f"{(n_state + 7) // 8}")  # fmt: skip
    ones = np.unpackbits(mask, count=n_state)
    rows = np.flatnonzero(ones == 0)
    taper = np.ones((n_state, n_data))
    if "taper_bits" in arrays:
        bits = np.asarray(arrays["taper_bits"], dtype=np.uint8)
        if bits.shape != (rows.size, (n_data + 7) // 8):
            raise ValueError(
                f"packed taper bits {bits.shape} do not fit the shape {(n_state, n_data)}"
            )
        for k in range(0, rows.size, _TAPER_CHUNK):
            taper[rows[k : k + _TAPER_CHUNK]] = np.unpackbits(
                bits[k : k + _TAPER_CHUNK], axis=1, count=n_data
            )
    else:
        values = np.asarray(arrays["taper_rows"], dtype=np.float64)
        if values.shape != (rows.size, n_data):
            raise ValueError(f"packed taper rows {values.shape}, expected {(rows.size, n_data)}")
        taper[rows] = values
    return taper


class _GainTaper(EmitsDiagnostics):
    """A fixed gain taper ``T`` ``(n_state, n_data)``, applied as ``(T o (dX X)) r``.

    With ``block_rows = 0`` (the subclasses' default unless they say otherwise) the gain
    ``dX X`` and its product with ``T`` are formed whole: three ``(n_state, n_data)`` arrays
    at once, 42 GB each for 602,156 unknowns against 8,736 data. With ``block_rows > 0``
    they are formed for that many state rows at a time, and each block's rows of the step
    are written as they are done. Row ``i`` of the step depends only on row ``i`` of ``dX``
    and ``T``, so the blocks compute the same quantity; BLAS may round a product of fewer
    rows differently, so the step equals the unblocked one up to rounding (about 1e-15
    relative; ``test_da_localization_memory.py``), not bit for bit. Subclasses keep the
    taper in ``taper_matrix`` (dense) or override :meth:`_taper_rows` and
    :meth:`_taper_shape`.
    """

    taper_matrix: NDArray[np.float64] | None = None
    #: State rows per block of the gain (0: all at once, the original computation).
    block_rows: int = 0

    def _taper_shape(self) -> tuple[int, int] | None:
        """Return the taper's shape, or ``None`` before :meth:`prepare`."""
        return None if self.taper_matrix is None else self.taper_matrix.shape

    def _taper_rows(self, start: int, stop: int) -> NDArray[np.float64]:
        """Return the taper's rows ``start:stop`` ``(stop - start, n_data)``."""
        if self.taper_matrix is None:  # pragma: no cover - guarded by _check_shape
            raise ValueError(f"{type(self).__name__}.prepare() must run before the first update")
        return self.taper_matrix[start:stop]

    def _step_rows(self, start: int, stop: int) -> NDArray[np.float64]:
        """Return the taper's rows for a block of the step; a subclass may keep them."""
        return self._taper_rows(start, stop)

    def _add_taper_diagnostic(self) -> None:
        """Offer the dense taper to the diagnostics (built only if wanted and within size).

        A packed or recomputed taper is built whole only when the diagnostic is due and its
        size, given up front, is within ``max_mb``: never as a side effect otherwise.
        """
        if self.taper_matrix is not None:
            self._diagnostics.add("localization", "taper", self.taper_matrix)
            return
        n_state, n_data = self._prepared_shape()
        self._diagnostics.add(
            "localization", "taper", lambda: self._taper_rows(0, n_state),
            nbytes=n_state * n_data * 8,
        )  # fmt: skip

    def _prepared_shape(self) -> tuple[int, int]:
        shape = self._taper_shape()
        if shape is None:
            raise ValueError(f"{type(self).__name__}.prepare() must run before the first update")
        return shape

    def _check_shape(self, n_state: int, n_data: int) -> None:
        shape = self._prepared_shape()
        if shape != (n_state, n_data):
            raise ValueError(f"taper shape {shape} does not match gain {(n_state, n_data)}")

    def _blocks(self, n_state: int) -> Iterable[tuple[int, int]]:
        size = self.block_rows if self.block_rows > 0 else max(n_state, 1)
        return ((k, min(k + size, n_state)) for k in range(0, n_state, size))

    def localized_step(
        self,
        state_anomalies: NDArray[np.float64],
        gain_factor: NDArray[np.float64],
        whitened_innovations: NDArray[np.float64],
        rng: np.random.Generator | None,
    ) -> NDArray[np.float64]:
        """Return ``(T o (dX X)) r`` with the fixed taper ``T`` ``(n_state, n_data)``."""
        n_state, n_data = state_anomalies.shape[0], gain_factor.shape[1]
        self._check_shape(n_state, n_data)
        self._add_taper_diagnostic()
        if self.block_rows <= 0 and self.taper_matrix is not None:
            # The original computation, whole: kept as written.
            gain = state_anomalies @ gain_factor  # Kalman-gain-like, (n_state, n_data)
            whole: NDArray[np.float64] = (self.taper_matrix * gain) @ whitened_innovations
            return whole
        step = np.empty((n_state, whitened_innovations.shape[1]))
        for start, stop in self._blocks(n_state):
            gain = state_anomalies[start:stop] @ gain_factor  # (rows, n_data)
            step[start:stop] = (self._step_rows(start, stop) * gain) @ whitened_innovations
        return step

    def localized_member_steps(
        self,
        state_anomalies: NDArray[np.float64],
        member_gains: Iterable[NDArray[np.float64]],
        whitened_innovations: NDArray[np.float64],
        rng: np.random.Generator | None,
    ) -> NDArray[np.float64]:
        """Return column ``j`` as ``(T o (dX G_j)) r_j`` with the fixed taper ``T``.

        One ``(n_state, n_data)`` gain at a time; with ``block_rows``, one block of rows of
        one member's gain at a time. The members' gains ``(n_ensemble, n_data)`` each are then
        held together (``n_ensemble**2 n_data`` doubles: 0.7 GB for 100 members against 8,736
        data, 17 GB for 500), so that each block of the taper is built once.
        """
        n_members = whitened_innovations.shape[1]
        n_state = state_anomalies.shape[0]
        step = np.empty((n_state, n_members))
        if self.block_rows <= 0 and self.taper_matrix is not None:
            given = 0
            for j, gain_factor in enumerate(member_gains):
                given += 1
                self._check_shape(n_state, gain_factor.shape[1])
                gain = state_anomalies @ gain_factor
                step[:, j] = (self.taper_matrix * gain) @ whitened_innovations[:, j]
            if given != n_members:
                raise ValueError(f"{given} member gains for {n_members} members")
        else:
            gains = list(member_gains)
            if len(gains) != n_members:
                raise ValueError(f"{len(gains)} member gains for {n_members} members")
            for gain_factor in gains:
                self._check_shape(n_state, gain_factor.shape[1])
            for start, stop in self._blocks(n_state):
                rows = state_anomalies[start:stop]
                taper = self._step_rows(start, stop)
                for j, gain_factor in enumerate(gains):
                    step[start:stop, j] = (taper * (rows @ gain_factor)) @ whitened_innovations[
                        :, j
                    ]
        self._add_taper_diagnostic()
        return step

    def export_state(self) -> dict[str, NDArray[Any]]:
        """Return the fixed taper matrix, encoded exactly (:func:`pack_taper`)."""
        return {} if self.taper_matrix is None else pack_taper(self.taper_matrix)

    def restore_state(self, arrays: Mapping[str, NDArray[Any]]) -> None:
        """Restore the fixed taper matrix (packed, or a dense ``taper`` of older runs)."""
        taper = unpack_taper(arrays)
        if taper is not None:
            self.taper_matrix = taper


#: How :class:`PriorAdaptiveLocalization` keeps its taper between updates.
TaperStorage = Literal["auto", "dense", "packed", "recompute"]

#: Elements of a correlation block formed at a time when the universal threshold's noise is
#: estimated (``2**24`` doubles: 134 MB, about three such arrays at once).
_CORRELATION_ELEMENTS = 2**24


class _PackedTaper:
    """A taper held in :func:`pack_taper`'s encoding, its rows unpacked on request.

    Exactly the doubles :func:`unpack_taper` would give, without the dense array: for a
    ``hard`` taper one bit per entry (0.66 GB for 602,156 x 8,736 instead of 42 GB).
    """

    def __init__(self, arrays: Mapping[str, NDArray[Any]]) -> None:
        self.arrays = dict(arrays)
        n_state, n_data = (int(n) for n in np.asarray(arrays["taper_shape"]))
        self.shape = (n_state, n_data)
        mask = np.asarray(arrays["taper_ones"], dtype=np.uint8)
        if mask.size != (n_state + 7) // 8:
            raise ValueError(f"packed taper's row mask has {mask.size} bytes, {n_state} rows "
                             f"need {(n_state + 7) // 8}")  # fmt: skip
        self.ones = np.unpackbits(mask, count=n_state).astype(bool)
        # before[i]: how many rows before row i are stored (not all ones).
        self.before = np.concatenate([[0], np.cumsum(~self.ones)])
        n_rows = int(self.before[-1])
        self.bits = arrays.get("taper_bits")
        self.values = arrays.get("taper_rows")
        if self.bits is not None:
            if self.bits.shape != (n_rows, (n_data + 7) // 8):
                raise ValueError(
                    f"packed taper bits {self.bits.shape} do not fit the shape {self.shape}"
                )
        elif self.values is None or self.values.shape != (n_rows, n_data):
            found = None if self.values is None else self.values.shape
            raise ValueError(f"packed taper rows {found}, expected {(n_rows, n_data)}")

    def rows(self, start: int, stop: int) -> NDArray[np.float64]:
        """Return the taper's rows ``start:stop``, as :func:`unpack_taper` would."""
        out = np.ones((stop - start, self.shape[1]))
        first, last = int(self.before[start]), int(self.before[stop])
        stored = ~self.ones[start:stop]
        if self.bits is not None:
            out[stored] = np.unpackbits(self.bits[first:last], axis=1, count=self.shape[1])
        else:
            assert self.values is not None
            out[stored] = self.values[first:last]
        return out


def _pack_blocks(
    shape: tuple[int, int], blocks: Iterable[NDArray[np.float64]]
) -> dict[str, NDArray[Any]]:
    """Return :func:`pack_taper` of the taper whose consecutive row blocks are ``blocks``.

    The arrays :func:`pack_taper` would give for the concatenated blocks, bit for bit,
    without forming it: each block is packed as it comes (bits if every block is binary,
    else doubles).
    """
    n_state, n_data = shape
    ones_parts: list[NDArray[np.bool_]] = []
    stored: list[tuple[bool, NDArray[Any]]] = []  # (as bits, rows) per block
    binary = True
    rows_seen = 0
    for block in blocks:
        block = np.ascontiguousarray(block, dtype=np.float64)
        rows_seen += block.shape[0]
        ones = np.all(block == 1.0, axis=1)
        ones_parts.append(ones)
        kept = block[~ones]
        block_binary = bool(np.all((kept.view(np.uint64) == 0) | (kept == 1.0)))
        binary = binary and block_binary
        stored.append((True, np.packbits(kept == 1.0, axis=1)) if block_binary else (False, kept))
    if rows_seen != n_state:
        raise ValueError(f"taper blocks have {rows_seen} rows, expected {n_state}")
    ones_all = np.concatenate(ones_parts) if ones_parts else np.zeros(0, dtype=bool)
    packed: dict[str, NDArray[Any]] = {
        "taper_shape": np.array(shape, dtype=np.int64),
        "taper_ones": np.packbits(ones_all),
    }
    if binary:
        parts = [rows for _, rows in stored]
        packed["taper_bits"] = (
            np.concatenate(parts) if parts else np.zeros((0, (n_data + 7) // 8), dtype=np.uint8)
        )
        return packed
    # Doubles (a soft or sigmoid taper): filled block by block, each block's copy released
    # as it goes, so that at most one copy of the stored rows exists at a time.
    rows_out = np.empty((sum(rows.shape[0] for _, rows in stored), n_data))
    start = 0
    stored.reverse()
    while stored:
        bits, rows = stored.pop()
        values = np.unpackbits(rows, axis=1, count=n_data) if bits else rows
        rows_out[start : start + rows.shape[0]] = values
        start += rows.shape[0]
        del rows, values
    packed["taper_rows"] = rows_out
    return packed


class _TaperBuilder:
    """What :class:`PriorAdaptiveLocalization`'s taper is made of; its rows built on request.

    The prior's state and data rows normalised as :func:`correlation` does (``(n_state,
    n_ensemble)``, ``(n_data, n_ensemble)``), each state variable's threshold per datum, and
    the parameter masks. Rows ``start:stop`` of the taper are those of the dense
    :meth:`PriorAdaptiveLocalization.prepare` up to rounding: the same row-wise
    normalisation, threshold and taper, and the same products per row, which BLAS may round
    differently for fewer rows (about 1e-15). A ``hard`` taper's entries are equal unless a
    correlation lies within that rounding of its threshold.

    Parameters
    ----------
    state, data
        The normalised prior state ``(n_state, n_ensemble)`` and forecast
        ``(n_data, n_ensemble)``.
    blocks
        Per state variable: ``(start, stop, exempt, cutoff)``, ``cutoff`` ``(n_data,)`` (``None``
        for an unlocalized variable).
    restrictions
        ``(start, stop, mask)``: the taper's rows ``start:stop`` are multiplied by ``mask``
        ``(stop - start, n_data)`` (booleans).
    """

    def __init__(
        self,
        state: NDArray[np.float64],
        data: NDArray[np.float64],
        blocks: Sequence[tuple[int, int, bool, NDArray[np.float64] | None]],
        restrictions: Sequence[tuple[int, int, NDArray[np.bool_]]],
        taper: Taper,
        fixed: float | None,
        threshold_scale: float,
    ) -> None:
        self.state, self.data = state, data
        self.blocks = list(blocks)
        self.restrictions = list(restrictions)
        self.taper: Taper = taper
        self.fixed = fixed
        self.threshold_scale = threshold_scale
        self.shape = (state.shape[0], data.shape[0])

    def rows(self, start: int, stop: int) -> NDArray[np.float64]:
        """Return the taper's rows ``start:stop`` ``(stop - start, n_data)``."""
        n = self.state.shape[-1]
        out = np.empty((stop - start, self.shape[1]))
        for first, last, exempt, cutoff in self.blocks:
            lo, hi = max(first, start), min(last, stop)
            if lo >= hi:
                continue
            target = out[lo - start : hi - start]
            if exempt or cutoff is None:
                target[...] = 1.0
                continue
            corr = self.state[lo:hi] @ self.data.T / n
            target[...] = _taper_values(
                np.abs(corr), cutoff, self.taper, self.fixed, self.threshold_scale
            )
            target[:, cutoff >= 1] = 0.0
        for first, last, mask in self.restrictions:
            lo, hi = max(first, start), min(last, stop)
            if lo < hi:
                out[lo - start : hi - start] *= mask[lo - first : hi - first]
        return out

    def export(self) -> dict[str, NDArray[Any]]:
        """Return the arrays that rebuild this builder exactly (:meth:`restore`)."""
        cutoffs = [c for _, _, exempt, c in self.blocks if not exempt and c is not None]
        arrays: dict[str, NDArray[Any]] = {
            "recompute_state": self.state,
            "recompute_data": self.data,
            "recompute_cutoffs": (np.stack(cutoffs) if cutoffs else np.zeros((0, self.shape[1]))),
            "recompute_restricted": np.array(
                [(first, last) for first, last, _ in self.restrictions], dtype=np.int64
            ).reshape(-1, 2),
        }
        for k, (_, _, mask) in enumerate(self.restrictions):
            arrays[f"recompute_mask_{k}"] = np.packbits(mask, axis=1)
        return arrays


@localizations.register("adaptive")
class PriorAdaptiveLocalization(_AdaptiveBase, _GainTaper):
    """Adaptive localization with the taper built once from the prior (PET ``ini_only``).

    APEX's default adaptive localization (``"adaptive"``,
    ``"adaptive_prior"`` is the same plugin). The per-update variant is
    ``"adaptive_per_update"`` (:class:`AdaptiveLocalization`).

    ``T`` ``(n_state, n_data)`` tapers the prior's state-data correlations against their
    noise level; every update applies ``(T o (dX X)) r``.

    Parameters
    ----------
    block_sizes
        Sizes of the state variables (set from the state layout).
    threshold_scale
        Multiplier of the universal threshold (positive, default 1); larger keeps fewer
        correlations. Giving it selects ``threshold = "universal"``; not with ``"fixed"``.
    taper
        How correlations are kept: ``"hard"`` (default) keeps those above the threshold
        and drops the rest, ``"soft"`` scales them down smoothly with Gaspari-Cohn, and
        ``"sigmoid"`` uses a steep logistic step.
    threshold
        ``"fixed"`` (default since 2026-12-16, unless ``threshold_scale`` is given):
        ``cutoff`` for every datum and cell, whatever the variable's size; ``"universal"``: a
        threshold per state variable and datum, estimated from correlations with a shuffled
        ensemble and growing with the variable's size: with many cells and few members it can
        keep almost nothing.
    cutoff
        The fixed threshold on ``|correlation|``, in ``(0, 1)``; by default ``3/sqrt(N)``
        for ``N`` members (0.3 at 100; at least 10 members to start, and the universal one if
        failed members leave fewer), three standard deviations of a sample correlation where
        there is none. Only with ``threshold = "fixed"``.
    unlocalized
        State variables updated without localization (their taper rows are 1), e.g. a
        model-error network's parameters ``nn_params``, whose single weights correlate too
        weakly with the data for the threshold and are all switched off otherwise (5Spots,
        2026-11-07: 0.0025% kept). Default none.
    variable_names
        Names of the state variables (set from the state layout).
    noise_rows
        Which rows an estimated threshold counts: ``"varying"`` (default) leaves out rows
        constant over the ensemble, such as a grid's inactive cells; ``"all"`` counts them
        too, which lowers the threshold and lets noise through (the rule until 2026-12-16;
        runs started before resume with it). Unused by a fixed threshold.
    taper_storage
        How the taper is kept between updates (memory and time differ; the results agree
        with ``"dense"`` up to rounding, about 1e-15 relative, since BLAS may round the
        products of a block of rows differently; a resume in the same mode is exact):

        - ``"dense"``: the whole ``(n_state, n_data)`` doubles, built at once (the original;
          the build needs about three such arrays);
        - ``"packed"``: :func:`pack_taper`'s exact encoding, built a block of rows at a time:
          one bit per entry for a ``hard`` taper, doubles otherwise (so no saving for
          ``soft`` and ``sigmoid``);
        - ``"recompute"``: the prior's normalised state and data and each variable's
          threshold, the taper's rows rebuilt for each block at every update (one more
          product of the size of the gain per update) unless ``keep_taper`` keeps them;
        - ``"auto"`` (default): ``"packed"`` for a ``hard`` taper, ``"recompute"`` otherwise.
    keep_taper
        Whether the rows ``"recompute"`` builds at the first update stay in memory for the
        later ones, ``(n_state, n_data)`` doubles: ``true``, whatever their size; ``false``,
        rebuilt at every update; left out, as the computer's own settings say
        (``machine-options.toml``), else kept up to 8 GB, but not kept with
        ``taper_storage = "recompute"`` given by name, which asks for little memory. The rows
        stay in memory during the forecasts too, for each run. The results are the same bit
        for bit, and the checkpoints too, so it may change at a resume. The other storages do
        not use it.
    block_rows
        State rows per block when the taper is built and the gain is formed and tapered
        (default 4096: about 0.3 GB per temporary against 8,736 data); 0 forms each whole,
        as the original did. Any value works with any storage. The original computation is
        ``taper_storage = "dense"`` with ``block_rows = 0`` (runs started before these
        options resume with it: snapshot version 7).
    frozen
        State variables never updated (their taper rows are 0), e.g. a model-error network's
        ``nn_params``: they keep their prior draw while the others are updated, so its
        residual ``r(m, theta_prior)`` stays in every forecast (the MEC revision's
        identifiability control, comment C1). Not with ``unlocalized`` or ``tapered_rows``
        for the same variable, nor for every variable. The update leaves them alone; a
        prior draw outside the variable's ``[state]`` bounds would still be clipped once
        (sampled priors are clipped when drawn, ``file`` priors are not). Default none.
    tapered_rows
        A parity option, for a study that replicates the method author's Brugge MEC runs
        (default none): per state variable, the number ``n`` of its first rows the taper
        covers; its other rows are not localized (their taper rows are 1). The reference
        implementation built AdaLoc's taper of a variable declared with the field's 3-D
        ``GRID`` over ``nx * ny * nz`` rows only (``docs/migration/pet_parity.md``), so on
        Brugge the network parameters ``nn_params`` were tapered on their first 60,048 of
        352,920 rows: ``tapered_rows = { nn_params = 60048 }``. The first ``n`` rows form a
        block of their own, so their threshold and noise level are those of ``n`` rows, as
        the reference's (``cov_regularization.py`` ``auto_ada_loc``, ``tapering_function``).
        Not for a variable in ``unlocalized``. The reference's window is a variable's
        *first* rows only when every earlier variable is sized as its ``ACTIVE`` count and
        the localization has no ``actnum`` (as on Brugge, where the 83 % untapered share of
        the network fits 60,048 rows at its start); otherwise give the reference's own
        count and check the offset.

    Differences from PET: PET-fork's ``ini_only`` branch multiplies the taper with gain
    built from state anomalies divided by the prior standard deviation and never scales
    back, so its step is off by that factor unless every prior std is 1. APEX uses the
    unscaled anomalies. The default threshold is ``3/sqrt(N)`` (PET: the universal one; ADR
    0004 revision 10).
    """

    available_diagnostics: ClassVar[Mapping[str, str]] = {
        "taper": "gain taper from the prior, (n_state, n_data); dense"
    }

    def __init__(
        self,
        block_sizes: Sequence[int],
        threshold_scale: float | None = None,
        taper: Taper = "hard",
        threshold: Literal["universal", "fixed"] | None = None,
        cutoff: float | None = None,
        unlocalized: TextList = (),
        variable_names: Sequence[str] | None = None,
        taper_storage: TaperStorage = "auto",
        block_rows: int = 4096,
        tapered_rows: Annotated[Mapping[str, int], TEXT] | None = None,
        frozen: TextList = (),
        noise_rows: NoiseRows = "varying",
        keep_taper: bool | None = None,
    ) -> None:
        super().__init__(
            block_sizes, threshold_scale, taper, threshold, cutoff, unlocalized, variable_names,
            noise_rows,
        )  # fmt: skip
        if frozen:
            self._freeze(frozen, variable_names, tapered_rows or {})
        if tapered_rows:
            self.block_sizes, self._exempt = _split_tapered_rows(
                tapered_rows, variable_names, self.block_sizes, self._exempt
            )
        if taper_storage not in ("auto", "dense", "packed", "recompute"):
            raise ValueError(
                "taper_storage must be 'auto', 'dense', 'packed' or 'recompute', "
                f"got {taper_storage!r}"
            )
        if isinstance(block_rows, bool) or not isinstance(block_rows, int) or block_rows < 0:
            raise ValueError(f"block_rows must be a whole number >= 0, got {block_rows!r}")
        if keep_taper is not None and not isinstance(keep_taper, bool):
            raise ValueError(f"keep_taper must be true or false, got {keep_taper!r}")
        self.taper_storage: TaperStorage = taper_storage
        self.block_rows = block_rows
        self.keep_taper = keep_taper
        self._told = False
        #: The recomputed rows kept between updates, by block ``(start, stop)``.
        self._kept: dict[tuple[int, int], NDArray[np.float64]] = {}
        self._stored: _PackedTaper | _TaperBuilder | None = None
        self._dense: NDArray[np.float64] | None = None

    def _freeze(
        self,
        frozen: Sequence[str],
        variable_names: Sequence[str] | None,
        tapered_rows: Mapping[str, int],
    ) -> None:
        """Zero the named variables' taper rows (a restriction, so every storage has it).

        Their rows are also exempt: no correlation of theirs is computed (it would be
        multiplied by 0).

        Raises
        ------
        ValueError
            If a name is not a state variable, or is unlocalized or in ``tapered_rows``.
        """
        if isinstance(frozen, str):
            raise ValueError(f"frozen must be a list of state variables, got {frozen!r}")
        if variable_names is None:
            raise ValueError("frozen needs the variables' names (set from the state layout)")
        lowered = [v.lower() for v in variable_names]
        if len({n.lower() for n in frozen}) != len(frozen):
            raise ValueError(f"frozen names a variable twice: {list(frozen)}")
        if {n.lower() for n in frozen} == set(lowered):
            raise ValueError(
                "frozen names every state variable: no update would change anything; leave "
                "one out, or run no update"
            )
        unknown = sorted(n for n in frozen if n.lower() not in lowered)
        if unknown:
            raise ValueError(
                f"frozen names {unknown}, which are not state variables ({list(variable_names)})"
            )
        flags = list(self._exempt) if self._exempt else [False] * len(self.block_sizes)
        starts = np.cumsum([0, *self.block_sizes])
        for name in frozen:
            index = lowered.index(name.lower())
            if flags[index]:
                raise ValueError(f"{name!r} is in both unlocalized and frozen")
            if name.lower() in {k.lower() for k in tapered_rows}:
                raise ValueError(f"{name!r} is in both tapered_rows and frozen")
            flags[index] = True
            size = self.block_sizes[index]
            self.restrict(slice(int(starts[index]), int(starts[index]) + size), _Frozen(size))
        self._exempt = tuple(flags)

    @property
    def storage(self) -> Literal["dense", "packed", "recompute"]:
        """The storage in use: ``taper_storage`` with ``"auto"`` resolved by the taper."""
        if self.taper_storage == "auto":
            return "packed" if self.taper == "hard" else "recompute"
        return self.taper_storage

    def _taper_shape(self) -> tuple[int, int] | None:
        if self._stored is not None:
            return self._stored.shape
        return super()._taper_shape()

    def _taper_rows(self, start: int, stop: int) -> NDArray[np.float64]:
        if self._stored is not None:
            return self._stored.rows(start, stop)
        return super()._taper_rows(start, stop)

    def _keeps_rows(self) -> bool:
        """Whether the step's rows stay in memory (``keep_taper``)."""
        if not isinstance(self._stored, _TaperBuilder) or self.keep_taper is False:
            return False
        if self.keep_taper is None and self.taper_storage != "auto":
            return False  # "recompute" asked for by name: to save memory
        n_state, n_data = self._stored.shape
        n_bytes = n_state * n_data * 8
        keeps = bool(self.keep_taper) or n_bytes <= KEPT_TAPER_BYTES
        if not self._told:
            self._told = True
            if keeps:
                logger.info(
                    "localization: the taper stays in memory between updates (%.2g GB; "
                    "keep_taper = false computes it again instead)", n_bytes / 1e9,
                )  # fmt: skip
            else:
                logger.warning(
                    "localization: the taper is computed again at every update, since it needs "
                    "%.1f GB, more than the %.0f GB kept unasked; keep_taper = true keeps it in "
                    "memory, which makes later updates faster, if there are any",
                    n_bytes / 1e9, KEPT_TAPER_BYTES / 1e9,
                )  # fmt: skip
        return keeps

    def _step_rows(self, start: int, stop: int) -> NDArray[np.float64]:
        """Return the taper's rows for a block of the step, kept if ``keep_taper`` says so.

        The same blocks come back at every update, so what is kept is what would be computed
        again, bit for bit.
        """
        kept = self._kept.get((start, stop))
        if kept is not None:
            return kept
        rows = self._taper_rows(start, stop)
        if self._keeps_rows():
            rows.setflags(write=False)
            self._kept[start, stop] = rows
        return rows

    @property
    def prepared(self) -> bool:
        """Whether the taper has been built (:meth:`prepare`) or restored."""
        return self._taper_shape() is not None

    def dense_taper(self) -> NDArray[np.float64]:
        """Return the whole taper ``(n_state, n_data)`` (built once and kept, if not dense).

        For the local analysis, which selects its groups from the whole taper.
        """
        if self.taper_matrix is not None:
            return self.taper_matrix
        if self._dense is None:
            self._dense = self._taper_rows(0, self._prepared_shape()[0])
        return self._dense

    def prepare(
        self,
        prior_state: NDArray[np.float64],
        prior_predicted: NDArray[np.float64],
        keys: Sequence[DataKey],
        rng: np.random.Generator,
    ) -> None:
        """Build the taper from the prior ensemble and its forecast (and any masks)."""
        self.taper_matrix, self._stored, self._dense = None, None, None
        self._kept = {}
        if self.storage != "dense":
            builder = self._builder(prior_state, prior_predicted, keys, rng)
            if self.storage == "recompute":
                self._stored = builder
            else:
                spans = self._blocks(builder.shape[0])
                self._stored = _PackedTaper(
                    _pack_blocks(builder.shape, (builder.rows(a, b) for a, b in spans))
                )
            return
        taper = self._taper(prior_state, prior_predicted, rng)
        for rows, mask in self._restrictions:
            # A model's structural mask: exact zeros where its
            # parameters cannot affect a datum; sample correlations there are noise that a
            # threshold of 3/sqrt(N) still lets through (about 0.3 % of pairs).
            taper[rows] *= self._mask(rows, mask, keys)
        self.taper_matrix = taper

    def _mask(self, rows: slice, mask: ParameterMask, keys: Sequence[DataKey]) -> NDArray[np.bool_]:
        """Return ``mask(keys)``, checked (booleans, the rows' shape, some datum kept)."""
        found = np.asarray(mask(keys))
        expected = (rows.stop - rows.start, len(keys))
        if found.dtype != np.bool_ or found.shape != expected:
            raise ValueError(
                f"a parameter mask must be booleans {expected}, got {found.dtype} {found.shape}"
            )
        if not found.any() and not isinstance(mask, _Frozen):
            # Every datum masked off: the variable would never be updated, silently (a
            # variable in `frozen` is so on purpose).
            raise ValueError(
                f"the parameter mask of state rows {rows.start}..{rows.stop - 1} keeps no "
                "assimilated datum: the variable would never be updated"
            )
        return found

    def _builder(
        self,
        prior_state: NDArray[np.float64],
        prior_predicted: NDArray[np.float64],
        keys: Sequence[DataKey],
        rng: np.random.Generator,
    ) -> _TaperBuilder:
        """Return the taper's builder: the dense :meth:`_taper`'s numbers, a block at a time.

        Draws the same shuffle from ``rng`` as :meth:`_taper`. The universal threshold's
        noise (the median over a variable's rows of its correlations with a shuffled
        ensemble, per datum) is computed a few columns at a time.
        """
        n = prior_state.shape[-1]
        order = derangement(rng, n)
        # C order, as a restored builder's (np.load): the same products after a resume.
        state = np.ascontiguousarray(_normalised(prior_state))
        data = np.ascontiguousarray(_normalised(prior_predicted))
        n_data = data.shape[0]
        fixed = self._fixed_or_none(n)
        self._announce(n)
        blocks: list[tuple[int, int, bool, NDArray[np.float64] | None]] = []
        start = 0
        for index, size in enumerate(self.block_sizes):
            stop = start + size
            if self._exempt and self._exempt[index]:
                blocks.append((start, stop, True, None))
                start = stop
                continue
            if fixed is not None:
                n_counted = size
                cutoff = np.full(n_data, float(fixed))
            else:
                values = prior_state[start:stop]
                counted = self._counted(values, [size])
                n_counted = size if counted is None else int(counted.sum())
                shuffled = _normalised(values[:, order])
                noise = np.empty(n_data)
                width = max(1, _CORRELATION_ELEMENTS // size)
                for c in range(0, n_data, width):
                    corr = shuffled @ data[c : c + width].T / n
                    noise[c : c + width], _ = _noise_level(corr, counted)
                cutoff = _universal_cutoff(noise, n_counted, self.threshold_scale)
            _hopeless(cutoff, n_counted)
            blocks.append((start, stop, False, cutoff))
            start = stop
        restrictions = [
            (rows.start, rows.stop, self._mask(rows, mask, keys))
            for rows, mask in self._restrictions
        ]
        return _TaperBuilder(
            state, data, blocks, restrictions, self._taper_rule(n), fixed, self.threshold_scale
        )

    def export_state(self) -> dict[str, NDArray[Any]]:
        """Return the taper, encoded exactly: packed (:func:`pack_taper`), or its inputs."""
        if isinstance(self._stored, _PackedTaper):
            return dict(self._stored.arrays)
        if isinstance(self._stored, _TaperBuilder):
            return self._stored.export()
        return super().export_state()

    def restore_state(self, arrays: Mapping[str, NDArray[Any]]) -> None:
        """Restore the taper from :meth:`export_state`'s arrays (or an older dense one)."""
        self.taper_matrix, self._stored, self._dense = None, None, None
        self._kept = {}
        if "recompute_state" in arrays:
            self._stored = self._restored_builder(arrays)
        elif "taper_shape" in arrays and self.storage != "dense":
            self._stored = _PackedTaper(arrays)
        else:
            super().restore_state(arrays)

    def _restored_builder(self, arrays: Mapping[str, NDArray[Any]]) -> _TaperBuilder:
        state = np.ascontiguousarray(arrays["recompute_state"], dtype=np.float64)
        data = np.ascontiguousarray(arrays["recompute_data"], dtype=np.float64)
        cutoffs = iter(np.asarray(arrays["recompute_cutoffs"], dtype=np.float64))
        n_data = data.shape[0]
        blocks: list[tuple[int, int, bool, NDArray[np.float64] | None]] = []
        start = 0
        for index, size in enumerate(self.block_sizes):
            exempt = bool(self._exempt and self._exempt[index])
            blocks.append((start, start + size, exempt, None if exempt else next(cutoffs)))
            start += size
        if start != state.shape[0] or next(cutoffs, None) is not None:
            raise ValueError("the stored taper's inputs do not fit the state's variables")
        restricted = np.asarray(arrays["recompute_restricted"], dtype=np.int64).reshape(-1, 2)
        restrictions = [
            (int(first), int(last),
             np.unpackbits(arrays[f"recompute_mask_{k}"], axis=1, count=n_data).astype(bool))
            for k, (first, last) in enumerate(restricted)
        ]  # fmt: skip
        n = state.shape[-1]
        fixed = self._fixed_or_none(n)
        return _TaperBuilder(
            state,
            data,
            blocks,
            restrictions,
            self._taper_rule(n),
            fixed,
            self.threshold_scale,
        )

    def restrict(self, rows: slice, mask: ParameterMask) -> None:
        """Multiply the taper's ``rows`` by ``mask(keys)`` when :meth:`prepare` builds it.

        Raises
        ------
        ValueError
            If ``rows`` is not a non-empty, contiguous range of the state's rows.
        """
        total = sum(self.block_sizes)
        start, stop, step = rows.indices(total)
        if step != 1 or start >= stop or (rows.stop is not None and rows.stop > total):
            raise ValueError(f"rows {rows} are not a range of the state's {total} rows")
        self._restrictions.append((slice(start, stop), mask))


#: The same plugin under its earlier name (kept: configurations use it).
localizations.add("adaptive_prior", PriorAdaptiveLocalization)


@localizations.register("distance")
class DistanceLocalization(_GainTaper):
    """Distance-based localization around well locations (PET ``dist_loc``).

    Each datum ``"<VECTOR>:<WELL>"`` tapers the state by its distance to the well's
    completion cells in the same layer, with the maximum taken over cells. Distances are in
    grid cells; ``anisotropy = [ratio, angle]`` rotates the (y, x) offset by ``angle``
    degrees and divides its first component by ``ratio`` (PET's convention). Data of wells
    without positions raise an error unless ``unlisted = "zero"`` (PET silently zeroes
    them). In 3-D, each layer is tapered only from that well's completions in the same
    layer (no vertical distance), an APEX extension: PET's masks are single-layer.

    Parameters
    ----------
    grid
        ``[nx, ny, nz]``; each state variable is one grid property in Eclipse order
        (``i`` fastest), so every block size must equal ``nx * ny * nz``.
    positions
        Well name to completion cells ``[[i, j, k], ...]``, 1-based as in Eclipse decks.
    radius
        Localization length ``c`` in cells (the taper vanishes beyond ``2c`` for
        Gaspari-Cohn, beyond ``c`` for Furrer-Bengtsson).
    taper
        ``"gaspari_cohn"`` (PET ``gc``) or ``"furrer_bengtsson"`` (PET ``fb``: spherical
        correlation ``rho`` turned into ``N rho^2 / ((N + 1) rho^2 + 1)``).
    anisotropy
        ``[ratio, angle in degrees]``; ``[1, 0]`` is isotropic.
    unlisted
        What to do with data of wells missing from ``positions``: ``"error"`` (default)
        refuses the run, so a misspelt well cannot silently drop its data; ``"zero"``
        leaves the state untouched by them.
    block_sizes
        Sizes of the state variables (set from the state layout).

    Differences from PET: the taper is evaluated directly from cell-to-well distances
    instead of cropping, padding and re-centring a precomputed stencil; see
    docs/migration/pet_parity.md for where PET's stencil placement differs.
    """

    available_diagnostics: ClassVar[Mapping[str, str]] = {
        "taper": "distance-based gain taper, (n_state, n_data); dense"
    }

    def __init__(
        self,
        grid: Sequence[int],
        positions: Annotated[Mapping[str, Sequence[Sequence[int]]], TEXT],
        radius: float,
        block_sizes: Sequence[int],
        taper: Literal["gaspari_cohn", "furrer_bengtsson"] = "gaspari_cohn",
        anisotropy: ArrayLike = (1.0, 0.0),
        unlisted: Literal["error", "zero"] = "error",
    ) -> None:
        self.grid = tuple(int(n) for n in grid)
        if len(self.grid) != 3 or min(self.grid) < 1:
            raise ValueError(f"grid must be [nx, ny, nz] with positive sizes, got {grid}")
        cells = math.prod(self.grid)
        if any(size != cells for size in block_sizes):
            raise ValueError(
                f"every state variable must have nx*ny*nz = {cells} entries, "
                f"got {list(block_sizes)}"
            )
        if radius <= 0:
            raise ValueError(f"radius must be positive, got {radius}")
        if taper not in ("gaspari_cohn", "furrer_bengtsson"):
            raise ValueError(f"taper must be 'gaspari_cohn' or 'furrer_bengtsson', got {taper!r}")
        ratio, angle = (float(v) for v in np.asarray(anisotropy, dtype=np.float64))
        if ratio <= 0:
            raise ValueError(f"anisotropy ratio must be positive, got {ratio}")
        self.positions = {
            well.upper(): [tuple(int(v) for v in cell) for cell in cells_]
            for well, cells_ in positions.items()
        }
        for well, completions in self.positions.items():
            for i, j, k in completions:
                if not (
                    1 <= i <= self.grid[0] and 1 <= j <= self.grid[1] and 1 <= k <= self.grid[2]
                ):
                    raise ValueError(
                        f"well {well} cell {(i, j, k)} is outside the grid {self.grid}"
                    )
        self.radius = float(radius)
        self.block_sizes = tuple(int(size) for size in block_sizes)
        self.taper = taper
        self.anisotropy = (ratio, angle)
        if unlisted not in ("error", "zero"):
            raise ValueError(f"unlisted must be 'error' or 'zero', got {unlisted!r}")
        self.unlisted = unlisted
        self._layout: tuple[list[str | None], int] | None = None

    def prepare(
        self,
        prior_state: NDArray[np.float64],
        prior_predicted: NDArray[np.float64],
        keys: Sequence[DataKey],
        rng: np.random.Generator,
    ) -> None:
        """Build the taper ``(n_state, n_data)`` from the data keys' wells.

        Raises
        ------
        ValueError
            If some data have no well positions and ``unlisted`` is ``"error"``: a
            misspelt well would otherwise silently drop its data from the update. Also if
            any datum is a field component, which has no well.
        """
        fields = sorted({f"{k.datatype}@{k.time}" for k in keys if k.index is not None})
        if fields:
            # Field components (or their wavelet coefficients) have no single well; tapering
            # them by well distance would be meaningless.
            raise ValueError(
                f"distance localization cannot localize field data: {', '.join(fields)}"
            )
        wells = [_well_of(key) for key in keys]
        missing = sorted({str(w) for w in wells if w not in self.positions})
        if missing and self.unlisted == "error":
            raise ValueError(
                f"distance localization has no positions for {', '.join(missing)}; add them, "
                "or set unlisted = 'zero' to leave those data out of the update"
            )
        unused = sorted(set(self.positions) - {w for w in wells if w is not None})
        if unused:
            logger.warning("distance localization: wells without data: %s", ", ".join(unused))
        self._build(wells, prior_state.shape[-1])

    def _build(self, wells: Sequence[str | None], n_ensemble: int) -> None:
        # Dense (n_state, n_data); fine for moderate sizes. The gain it multiplies,
        # dX X, is dense anyway (as in PET).
        field = np.column_stack([self.well_taper(well, n_ensemble) for well in wells])
        self.taper_matrix = np.vstack([field] * len(self.block_sizes))
        self._layout = (list(wells), n_ensemble)

    def export_state(self) -> dict[str, NDArray[np.float64]]:
        """Return what rebuilds the taper: the wells of the data and the ensemble size.

        The taper itself is a deterministic function of the geometry, so it is not stored.
        """
        if self._layout is None:
            return {}
        wells, n_ensemble = self._layout
        return {
            "wells": np.array(["" if w is None else w for w in wells]),
            "n_ensemble": np.array(float(n_ensemble)),
        }

    def restore_state(self, arrays: Mapping[str, NDArray[np.float64]]) -> None:
        """Rebuild the taper from the saved wells and ensemble size."""
        if "wells" in arrays:
            wells = [str(w) or None for w in np.asarray(arrays["wells"]).tolist()]
            self._build(wells, int(np.asarray(arrays["n_ensemble"])))

    def well_taper(self, well: str | None, n_ensemble: int) -> NDArray[np.float64]:
        """Return the taper over the grid, Eclipse order, for ``well`` (zeros if unknown)."""
        nx, ny, nz = self.grid
        taper = np.zeros((nz, ny, nx))
        if well is None or well not in self.positions:
            return taper.ravel()
        j, i = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")  # (ny, nx) 0-based
        ratio, angle = self.anisotropy
        theta = math.radians(angle)
        for wi, wj, wk in self.positions[well]:
            dy, dx = (wj - 1) - j, (wi - 1) - i  # PET's (row, column) offset
            ry = math.cos(theta) * dy + math.sin(theta) * dx
            rx = -math.sin(theta) * dy + math.cos(theta) * dx
            distance = np.hypot(ry / ratio, rx) / self.radius
            if self.taper == "gaspari_cohn":
                values = gaspari_cohn(distance)
            else:
                rho = np.where(distance < 1, 1 - 1.5 * distance + 0.5 * distance**3, 0.0)
                values = n_ensemble * rho**2 / (rho**2 * (n_ensemble + 1) + 1)
            taper[wk - 1] = np.maximum(taper[wk - 1], values)
        return taper.ravel()


def _well_of(key: DataKey) -> str | None:
    _, _, well = key.datatype.partition(":")
    return well.upper() or None


@runtime_checkable
class ProjectedLocalization(Protocol):
    """A localization in the space of the approx update's projected data (``ApproxUpdate``).

    The approx update's truncated SVD ``L^-1 dY = U S V^T`` projects the data onto ``r``
    directions; such a localization tapers the state-projected-data covariance there.
    """

    def projected_step(
        self,
        state_anomalies: NDArray[np.float64],
        projected_anomalies: NDArray[np.float64],
        projected_innovations: NDArray[np.float64],
        rng: np.random.Generator | None,
    ) -> NDArray[np.float64]:
        """Return the localized increment ``(n_state, n_ensemble)``.

        ``projected_anomalies`` is ``S V^T`` ``(r, n_ensemble)``, the data anomalies in the
        projected space (``U^T L^-1 dY``); ``projected_innovations`` is the update's
        ``(r, n_ensemble)`` coefficients, so that the unlocalized step is
        ``dX (S V^T)^T projected_innovations``.
        """
        ...


def refuse_projected(localization: object, strategy: str) -> None:
    """Raise if ``localization`` works only in the approx update's projected space.

    Raises
    ------
    ValueError
        If ``localization`` is a :class:`ProjectedLocalization`.
    """
    if isinstance(localization, ProjectedLocalization):
        raise ValueError(
            f"adaptive_projected localizes in the approx update's projected-data space; "
            f"strategy {strategy!r} has no such space: use strategy 'approx', or another "
            "localization (adaptive, adaptive_per_update, distance)"
        )


@localizations.register("adaptive_projected")
class ProjectedAdaptiveLocalization(EmitsDiagnostics):
    """Upstream PET's adaptive localization (``autoadaloc``) in the projected-data space.

    At every update of the approx analysis, with ``L^-1 dY = U S V^T`` (truncated SVD) and
    the projected data anomalies ``P = S V^T`` ``(r, N)``, the taper ``T`` ``(n_state, r)``
    compares the correlations of ``dX`` with the rows of ``P`` against their noise level
    (correlations with a shuffled ``dX``), and the step is

    ``(T o (dX P^T)) X2``,   ``X2 = (I (1 + lambda) + S^2)^-1 U^T L^-1 (D - Y)``

    (``T = 1`` gives the unlocalized step). PET's ``approx_update`` with
    ``localization = {name = "autoadaloc", projection = "rank-r"}``; the ES, ES-MDA,
    LM-EnRML and GN-EnRML approx analyses, also with ``empirical_data_error`` (PET
    ``emp_cov``, whose ``X2`` it takes).

    Parameters
    ----------
    block_sizes
        Sizes of the state variables (set from the state layout); each has its own noise
        levels (PET: per ``parameters`` block).
    threshold
        ``"fixed"`` (default since 2026-12-16, unless ``cutoff`` alone is given): ``cutoff``;
        ``"adaptive"`` (PET's default): ``cutoff * sigma``; ``"universal"``:
        ``sqrt(2 ln n_block) * sigma`` (PET ``threshold``).
    cutoff
        The threshold itself (``"fixed"``, in ``(0, 1)``), by default ``3/sqrt(N)`` for ``N``
        members (at least 10 to start; the universal one if failed members leave fewer); or
        the multiplier of ``sigma`` (``"adaptive"``; PET ``cutoff``,
        also ``nstd``), default 0.3, which ``cutoff`` without ``threshold`` is. Unused by
        ``"universal"``.
    taper
        ``"hard"`` (default), ``"soft"`` or ``"sigmoid"`` (PET ``type``: ``hard``,
        ``soft``, ``sigm``).
    noise_rows
        Which rows an estimated threshold counts: ``"varying"`` (default) leaves out rows
        constant over the ensemble, such as a grid's inactive cells; ``"all"`` counts them
        too, which lowers the threshold and lets noise through (the rule until 2026-12-16;
        runs started before resume with it). Unused by a fixed threshold.

    Differences from PET: rows constant over the ensemble do not count in a noise level
    (PET counts every row of a block; ``noise_rows = "all"``, which ``apex pet-import``
    writes); noise levels are per state variable of the layout (PET: per
    ``parameters`` block of ``prod(field)`` or ``active`` rows, one block by default);
    columns whose threshold is >= 1 are zeroed (PET's soft taper amplifies there, its
    sigmoid gives up to 0.5); rows zeroed by PET's absolute ``1e-6`` std floor (a small
    or collapsed spread) are logged; the shuffle is ``rng.permutation`` from the run's
    ``localization`` stream, as PET's (fixed points allowed). PET's ``projection =
    "ensemble"`` is not ported: it multiplies ``X2`` ``(r, N)`` by ``D_anom`` ``(n_data,
    N)``, which fails unless ``r == N == n_data`` (recorded in pet_parity.md);
    ``adaptive_per_update`` tapers in the ensemble space. The default threshold is
    ``3/sqrt(N)`` (PET: ``0.3 sigma``).
    """

    available_diagnostics: ClassVar[Mapping[str, str]] = {
        "taper": "projected-data taper, (n_state, r), per update"
    }
    #: Upstream PET localizes LM-EnRML's and GN-EnRML's approx update this way.
    enrml_localization: ClassVar[bool] = True

    def __init__(
        self,
        block_sizes: Sequence[int],
        threshold: Threshold | None = None,
        cutoff: float | None = None,
        taper: Taper = "hard",
        noise_rows: NoiseRows = "varying",
    ) -> None:
        if noise_rows not in ("varying", "all"):
            raise ValueError(f"noise_rows must be 'varying' or 'all', got {noise_rows!r}")
        self.noise_rows: NoiseRows = noise_rows
        if not block_sizes or any(size < 1 for size in block_sizes):
            raise ValueError(
                f"block_sizes must be positive state-variable sizes, got {block_sizes}"
            )
        if threshold is None:
            # A cutoff alone is PET's multiplier of the noise level, the default until
            # 2026-12-16: such a configuration keeps what it computed.
            threshold = "fixed" if cutoff is None else "adaptive"
        if threshold not in ("adaptive", "fixed", "universal"):
            raise ValueError(
                f"threshold must be 'adaptive', 'fixed' or 'universal', got {threshold!r}"
            )
        if cutoff is None and threshold != "fixed":
            cutoff = 0.3
        if cutoff is not None and not cutoff > 0:
            raise ValueError(f"cutoff must be positive, got {cutoff}")
        if threshold == "fixed" and cutoff is not None and not cutoff < 1:
            # A correlation magnitude never exceeds 1: a fixed threshold >= 1 keeps nothing.
            raise ValueError(f"a fixed threshold must be in (0, 1), got cutoff = {cutoff}")
        if taper not in ("hard", "soft", "sigmoid"):
            raise ValueError(f"taper must be 'hard', 'soft' or 'sigmoid', got {taper!r}")
        self.block_sizes = tuple(int(size) for size in block_sizes)
        self.threshold: Threshold = threshold
        self.cutoff = None if cutoff is None else float(cutoff)
        self.taper: Taper = taper
        self._announced: int | None = None

    def check_members(self, n: int) -> None:
        """Refuse an ensemble of ``n`` members a fixed ``3/sqrt(N)`` threshold keeps nothing with.

        Raises
        ------
        ValueError
            If the threshold is ``3/sqrt(n)`` and 1 or more (fewer than 10 members). A run
            that failed members leave with fewer goes on with the universal threshold.
        """
        if self.cutoff is None:
            _noise_bound(n)

    def _level(self, members: int) -> tuple[Threshold, float]:
        """Return the threshold's kind and its ``cutoff`` for ``members`` (ignored: universal)."""
        if self.cutoff is not None:
            return self.threshold, self.cutoff
        if too_few(members):
            return "universal", 1.0
        return self.threshold, _noise_bound(members)

    def prepare(
        self,
        prior_state: NDArray[np.float64],
        prior_predicted: NDArray[np.float64],
        keys: Sequence[DataKey],
        rng: np.random.Generator,
    ) -> None:
        """Nothing to set up: the taper is recomputed at every update."""

    def projected_step(
        self,
        state_anomalies: NDArray[np.float64],
        projected_anomalies: NDArray[np.float64],
        projected_innovations: NDArray[np.float64],
        rng: np.random.Generator | None,
    ) -> NDArray[np.float64]:
        """Return ``(T o (dX P^T)) X2`` (see the class docstring).

        Parameters
        ----------
        state_anomalies
            ``dX`` ``(n_state, N)``.
        projected_anomalies
            ``P = S V^T`` ``(r, N)``.
        projected_innovations
            ``X2`` ``(r, N)``.
        rng
            The ``localization`` stream, for the shuffle.
        """
        if rng is None:
            raise ValueError("adaptive_projected needs a random generator for its shuffle")
        n_ensemble = state_anomalies.shape[-1]
        rank = projected_anomalies.shape[0]
        if projected_anomalies.shape != (rank, n_ensemble) or projected_innovations.shape != (
            rank,
            n_ensemble,
        ):
            raise ValueError(
                f"projected anomalies {projected_anomalies.shape} and innovations "
                f"{projected_innovations.shape} must both be (r, {n_ensemble})"
            )
        # PET's eps (1e-6) is absolute, on anomalies in the state's units / sqrt(N - 1): a
        # variable with a small spread (e.g. compressibility, SI permeability) or one that
        # has collapsed gets a zero taper row and is not updated. Kept for parity; told.
        spread = state_anomalies.std(axis=-1)
        frozen = (spread > 0) & (spread < 1e-6)
        if np.any(frozen):
            logger.warning(
                "adaptive_projected localization: %d state rows have an anomaly std below "
                "PET's absolute 1e-6 and are not updated (rescale such variables)",
                int(frozen.sum()),
            )
        threshold, level = self._level(n_ensemble)
        if self._announced != n_ensemble:
            self._announced = n_ensemble
            found = {
                "fixed": f"fixed, {level:.3g} ({'3/sqrt(N)' if self.cutoff is None else 'cutoff'})",
                "adaptive": f"estimated, {level:g} times the noise level (PET's)",
            }.get(threshold, "estimated (universal)")
            default = 3.0 / math.sqrt(n_ensemble) if self.cutoff is None else None
            _log_threshold(type(self).__name__, found, n_ensemble, default, self.taper)
        # PET: corr_matrix(X, Y) and corr_matrix(X[:, rng.permutation(ne)], Y).
        shuffled = state_anomalies[:, rng.permutation(n_ensemble)]
        taper = threshold_taper(
            pearson_correlation(state_anomalies, projected_anomalies),
            pearson_correlation(shuffled, projected_anomalies),
            self.block_sizes,
            threshold,
            level,
            few_members_taper(self.taper)
            if self.cutoff is None and too_few(n_ensemble)
            else self.taper,
            varying_rows(state_anomalies, self.block_sizes)
            if self.noise_rows == "varying" and threshold != "fixed"  # only a noise level counts
            else None,
        )  # (n_state, r)
        self._diagnostics.add("localization", "taper", taper)
        # C_xp = dX P^T, the state-projected-data covariance (n_state, r).
        step: NDArray[np.float64] = (taper * (state_anomalies @ projected_anomalies.T)) @ (
            projected_innovations
        )
        return step

    def localized_step(
        self,
        state_anomalies: NDArray[np.float64],
        gain_factor: NDArray[np.float64],
        whitened_innovations: NDArray[np.float64],
        rng: np.random.Generator | None,
    ) -> NDArray[np.float64]:
        """Refuse: this localization needs the approx update's projected space.

        Raises
        ------
        ValueError
            Always; strategies other than ``approx`` refuse it when constructed.
        """
        raise ValueError(
            "adaptive_projected localizes only the approx update (its projected-data space)"
        )

    def export_state(self) -> dict[str, NDArray[np.float64]]:
        """No state to checkpoint (the taper is recomputed at every update)."""
        return {}

    def restore_state(self, arrays: Mapping[str, NDArray[np.float64]]) -> None:
        """No state to restore."""
