"""Gaussian-RBF kernel residual models of model error characterization.

The residual of a datum with input ``x`` (``m`` standardized input axes) is a sum of
anisotropic Gaussian kernels on fixed centres (Luo 2019, Eqs 21-24; Luo et al. 2021)::

    r(x; eta) = u * sum_i c_i exp{ -(1/(2m)) sum_l beta_{i,l}^2 (x_l - x_{i,l}^cp)^2 }

with ``u`` an output scale (1 for the papers' form). One kernel model (a *group*: one well,
or one data type) has ``O`` outputs that share its centres and scales and have a weight
vector each.

**The flat layout of one group's parameters** ``eta`` (``ParameterLayout``), in order:

1. ``c``: ``(O, Ncp)`` row-major, the weights of output ``k`` contiguous;
2. ``beta`` (unless ``fix_beta``): ``(m_alloc, Ncp)`` row-major, axis-major as the papers'
   ``theta = [c | beta_{.,1} | ... | beta_{.,m}]`` (``scales = "per_axis"``), or ``(Ncp,)``
   with one scale per centre (``scales = "per_centre"``, isotropic in the standardized
   inputs; an APEX option, not the papers').

``m_alloc`` rows are allocated for every input axis the group may have; axes found constant
at the initialization keep their rows at 0 and are left out of the kernel (and ``m``), so
their rows never move in an ensemble update (zero anomalies).

**The initialization** (:func:`initialize_group`), from the iteration-0 ensemble's inputs
``X`` ``(n_d, m_in, N)`` and residuals:

- axes constant over every datum and member, up to rounding (a spread of at most
  :data:`CONSTANT_RTOL` of their largest size), are dropped (they carry no information, and
  ``beta0`` would blow the rounding up);
- each kept axis is standardized by the mean and standard deviation (ddof 0) of the
  ensemble-mean inputs over the data (paper 2's sigma; an axis without spread there, up to
  rounding, by its standard deviation over the data and members, ddof 1);
- the base (non-data) coordinates of the centres are a Latin hypercube over the pooled
  standardized range widened by 10 % (``lo - 0.1|lo|``, ``hi + 0.1|hi|``, paper 1's
  widening), or evenly spaced on it (1 base axis), or given; the data coordinates (the
  observed or simulated datum, when they are inputs) are the mean over the ``K`` nearest
  ensemble-mean data of their values (paper 2's kNN), or the 1-D rule
  ``centre_rule = "above_and_smallest"`` (:func:`above_and_smallest_coordinates`);
- ``beta0 = exp(xi) / sigma_l``, ``xi ~ N(0, 1)`` (paper 1's Eqs 40-41), with ``sigma_l``
  the standard deviation (ddof 1) of axis ``l`` over every initial input;
- ``c0`` by a one-anchor Tikhonov fit ``c = t K / (alpha + K^T K)`` per member and output
  (paper 1's Eq 47): ``alpha = b`` with an anchor from member ``j``'s own data (paper 2's
  form, ``anchor = "member"``), or a random ``alpha = max(exp(xi) K^T K, 1e-3)`` with an
  anchor from any member (``anchor = "random"``, paper 1's form with a floor). With
  ``init_layout = "interleaved"`` the anchor's kernel pairs the scales with the centres
  as :func:`interleaved` does, which an original implementation used; ``"consistent"``
  pairs them as the forecast does. An output with no datum an anchor may be keeps
  ``c0 = 0``.

References
----------
Luo, X. (2019). Ensemble-based kernel learning for a class of data assimilation problems
with imperfect forward simulators. PLOS ONE 14(7): e0219247.
https://doi.org/10.1371/journal.pone.0219247
Luo, X., Lorentzen, R. J., Bhakta, T. (2021). Accounting for model errors of rock physics
models in 4D seismic history matching problems: A perspective of machine learning. J. Pet.
Sci. Eng. 196, 107961. https://doi.org/10.1016/j.petrol.2020.107961
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "ALPHA_FLOOR",
    "GroupInitialization",
    "GroupInputs",
    "InitOptions",
    "ParameterLayout",
    "above_and_smallest_coordinates",
    "anchor_weights",
    "group_residuals",
    "initialize_group",
    "interleaved",
    "kernel_matrix",
    "kernel_residuals",
    "knn_coordinates",
    "latin_hypercube",
    "locality_ratios",
    "median_locality",
    "null_initialization",
    "widened_range",
]

Scales = Literal["per_axis", "per_centre"]
Anchor = Literal["member", "random"]
InitLayout = Literal["interleaved", "consistent"]
Placement = Literal["lhs", "linspace"]
CentreRule = Literal["knn", "above_and_smallest"]
Initial = Literal["anchor", "prior"]

#: An input axis whose spread is at most this share of its largest size is constant: means of
#: equal values over weights that differ leave a few units of rounding.
CONSTANT_RTOL = 1e-12

#: The floor of the random Tikhonov alpha (``anchor = "random"``).
ALPHA_FLOOR = 1e-3
#: Elements of one kernel-matrix difference block (bounds the temporary's memory).
_BLOCK_ELEMENTS = 4_000_000


@dataclass(frozen=True)
class ParameterLayout:
    """The flat layout of one group's parameters (the module docstring's).

    Attributes
    ----------
    n_centres, n_outputs, n_axes
        ``Ncp``, ``O`` and ``m_alloc`` (the allocated scale rows, per_axis).
    scales
        ``"per_axis"`` or ``"per_centre"``.
    fix_beta
        The scales are not parameters (fixed at the initialization).
    """

    n_centres: int
    n_outputs: int
    n_axes: int
    scales: Scales = "per_axis"
    fix_beta: bool = False

    @property
    def n_weights(self) -> int:
        """``O * Ncp``: the weights' rows."""
        return self.n_outputs * self.n_centres

    @property
    def n_scales(self) -> int:
        """The scales' rows: 0 with ``fix_beta``, else ``m_alloc * Ncp`` or ``Ncp``."""
        if self.fix_beta:
            return 0
        return self.n_centres * (self.n_axes if self.scales == "per_axis" else 1)

    @property
    def n_params(self) -> int:
        """Rows of the group's block of ``eta``."""
        return self.n_weights + self.n_scales

    def weights(self, eta: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return ``c`` ``(O, Ncp, ...)`` of ``eta`` ``(n_params, ...)`` (a view)."""
        return eta[: self.n_weights].reshape(self.n_outputs, self.n_centres, *eta.shape[1:])

    def scale_rows(self, eta: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return ``beta`` ``(m_alloc, Ncp, ...)`` or ``(Ncp, ...)`` of ``eta`` (a view).

        Raises
        ------
        ValueError
            With ``fix_beta`` (the scales are not in ``eta``).
        """
        if self.fix_beta:
            raise ValueError("fix_beta: the scales are not parameters")
        block = eta[self.n_weights : self.n_params]
        if self.scales == "per_axis":
            return block.reshape(self.n_axes, self.n_centres, *eta.shape[1:])
        return block.reshape(self.n_centres, *eta.shape[1:])

    def join(
        self, weights: NDArray[np.float64], scales: NDArray[np.float64] | None
    ) -> NDArray[np.float64]:
        """Return ``eta`` ``(n_params, ...)`` from ``c`` and (unless ``fix_beta``) ``beta``."""
        tail = weights.shape[2:]
        parts = [weights.reshape(self.n_weights, *tail)]
        if not self.fix_beta:
            assert scales is not None
            parts.append(scales.reshape(self.n_scales, *tail))
        return np.ascontiguousarray(np.concatenate(parts, axis=0))


def kernel_matrix(
    x: NDArray[np.float64], centres: NDArray[np.float64], beta: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return ``K[d, i] = exp{-(1/(2m)) sum_l beta_{i,l}^2 (x_{d,l} - x^cp_{i,l})^2}``.

    Parameters
    ----------
    x
        Inputs ``(n, m)``.
    centres
        Centres ``(Ncp, m)``.
    beta
        Scales ``(Ncp, m)`` (per axis) or ``(Ncp,)`` (one per centre).

    Returns
    -------
    numpy.ndarray
        ``(n, Ncp)``. The differences are formed directly (no expansion of the square,
        whose cancellation would cost accuracy), in blocks of centres.
    """
    x = np.asarray(x, dtype=np.float64)
    centres = np.asarray(centres, dtype=np.float64)
    n, m = x.shape
    n_centres = centres.shape[0]
    if centres.shape != (n_centres, m):
        raise ValueError(f"centres must be ({n_centres}, {m}), got {centres.shape}")
    out = np.empty((n, n_centres))
    if m == 0:
        out.fill(1.0)
        return out
    per_axis = beta.ndim == 2
    block = max(1, _BLOCK_ELEMENTS // max(1, n * m))
    for start in range(0, n_centres, block):
        stop = min(n_centres, start + block)
        diff = x[:, None, :] - centres[None, start:stop, :]  # (n, b, m)
        if per_axis:
            weighted = diff * beta[None, start:stop, :]
            exponent = np.einsum("nbm,nbm->nb", weighted, weighted)
        else:
            exponent = np.einsum("nbm,nbm->nb", diff, diff) * beta[None, start:stop] ** 2
        out[:, start:stop] = np.exp(-0.5 * exponent / m)
    return out


def kernel_residuals(
    x: NDArray[np.float64],
    centres: NDArray[np.float64],
    beta: NDArray[np.float64],
    weights: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Return the kernel sum ``K(x) c`` of one member: ``(n,)`` for ``c`` ``(Ncp,)``."""
    return kernel_matrix(x, centres, beta) @ np.asarray(weights, dtype=np.float64)


def widened_range(
    lower: NDArray[np.float64], upper: NDArray[np.float64], fraction: float = 0.1
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return ``lo - f|lo|`` and ``hi + f|hi|`` (paper 1's widening of the centres' range)."""
    return lower - fraction * np.abs(lower), upper + fraction * np.abs(upper)


def latin_hypercube(
    rng: np.random.Generator,
    n: int,
    lower: NDArray[np.float64],
    upper: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Return ``n`` Latin-hypercube points in the box ``[lower, upper]``, ``(n, m)``.

    Each axis has one uniform point in each of ``n`` equal strata, the strata in an
    independent random order per axis. Draws, in order: the ``(n, m)`` uniforms, then one
    permutation per axis.
    """
    lower = np.asarray(lower, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)
    m = lower.size
    u = rng.random((n, m))
    strata = np.empty((n, m))
    for axis in range(m):
        strata[:, axis] = rng.permutation(n)
    unit = (strata + u) / n
    return lower + unit * (upper - lower)


def knn_coordinates(
    points: NDArray[np.float64],
    values: NDArray[np.float64],
    centres: NDArray[np.float64],
    neighbours: int,
) -> NDArray[np.float64]:
    """Return the mean of ``values`` over each centre's ``neighbours`` nearest points.

    Parameters
    ----------
    points
        ``(n_p, m)`` (the ensemble-mean base coordinates of the data).
    values
        ``(n_p, q)`` (their data coordinates).
    centres
        ``(Ncp, m)`` (the centres' base coordinates).
    neighbours
        ``K``; fewer points than ``K`` use all of them.

    Returns
    -------
    numpy.ndarray
        ``(Ncp, q)``. Ties in distance go to the lower point index (a stable sort).
    """
    k = min(int(neighbours), points.shape[0])
    out = np.empty((centres.shape[0], values.shape[1]))
    for i, centre in enumerate(centres):
        distance = np.sum((points - centre) ** 2, axis=1)
        nearest = np.argsort(distance, kind="stable")[:k]
        out[i] = values[nearest].mean(axis=0)
    return out


def above_and_smallest_coordinates(
    points: NDArray[np.float64],
    values: NDArray[np.float64],
    centres: NDArray[np.float64],
    neighbours: int = 10,
) -> NDArray[np.float64]:
    """Return 1-D centres' data coordinates by ``centre_rule = "above_and_smallest"``.

    Over the points sorted ascending: the ``neighbours`` first points above the centre (the
    nearest above) and the ``neighbours`` first below it in ascending order (the smallest
    overall, not the nearest below), as an original implementation chose them; the mean of
    their values. An empty side shrinks the average; no point at all gives 0.

    Raises
    ------
    ValueError
        If the points are not 1-D.
    """
    if points.shape[1] != 1:
        raise ValueError("centre_rule = 'above_and_smallest' needs one base input axis")
    order = np.argsort(points[:, 0], kind="stable")
    sorted_points = points[order, 0]
    sorted_values = values[order]
    out = np.zeros((centres.shape[0], values.shape[1]))
    for i, centre in enumerate(centres[:, 0]):
        up = np.flatnonzero(sorted_points > centre)[:neighbours]
        down = np.flatnonzero(sorted_points < centre)[:neighbours]
        chosen = np.concatenate([up, down])
        if chosen.size:
            out[i] = sorted_values[chosen].mean(axis=0)
    return out


def interleaved(beta: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the scales paired with the centres as ``init_layout = "interleaved"`` does.

    With the scales flattened axis-major, ``b[l * Ncp + i]`` (the flat layout's order),
    centre ``i`` takes the ``m`` consecutive values ``b[i * m .. i * m + m - 1]``. Takes
    ``(Ncp, m)`` (centre-major, as the kernel), returns ``(Ncp, m)`` paired that way. The
    identity for ``m = 1``.
    """
    n_centres, m = beta.shape
    flat = np.ascontiguousarray(beta.T).reshape(-1)  # axis-major, b[l * Ncp + i]
    return np.ascontiguousarray(flat.reshape(n_centres, m))


def anchor_weights(kernel: NDArray[np.float64], target: float, alpha: float) -> NDArray[np.float64]:
    """Return the one-anchor Tikhonov fit ``c = t K / (alpha + K^T K)``, ``(Ncp,)``."""
    return target * kernel / (alpha + float(kernel @ kernel))


def locality_ratios(kernel: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return ``max_i K / mean_i K`` per row of ``K`` ``(n, Ncp)``; ``nan`` where all are 0."""
    mean = kernel.mean(axis=1)
    peak = kernel.max(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(mean > 0, peak / np.where(mean > 0, mean, 1.0), np.nan)


@dataclass(frozen=True)
class InitOptions:
    """How :func:`initialize_group` initializes (the model's options)."""

    n_centres: int
    scales: Scales = "per_axis"
    fix_beta: bool = False
    anchor: Anchor = "member"
    anchor_b: float = 0.01
    init_layout: InitLayout = "interleaved"
    placement: Placement = "lhs"
    centre_rule: CentreRule = "knn"
    neighbours: int = 10
    standardize: bool = True
    initial: Initial = "anchor"


@dataclass(frozen=True)
class GroupInputs:
    """One group's iteration-0 data, for :func:`initialize_group`.

    Attributes
    ----------
    inputs
        Raw inputs of every datum and (successful) member, ``(n_d, m_in, N)``; the last
        ``n_data_coordinates`` axes are data coordinates (observed or simulated datum).
    outputs
        Each datum's output index ``k`` in ``0..O-1``, ``(n_d,)``.
    targets
        Each datum's residual over its output scale, ``(d_obs - g) / u``, ``(n_d, N)``.
    eligible
        The data an anchor may be (assimilated, kept by the shut-well rule), ``(n_d,)``;
        or per member ``(n_d, N)``, where a datum's target is defined for some members only
        (the control-aware start): member ``j`` then anchors on a datum
        eligible for its source, and a member with none for an output starts at ``c0 = 0``
        for it (its anchor ``(-1, -1)``).
    layout
        The group's parameter layout (``m_alloc >= m_in``).
    n_data_coordinates
        ``q``.
    centres
        Given raw base coordinates of the centres ``(Ncp, m_in - q)``, or ``None``.
    prior
        The configured prior's rows of the group ``(n_params, N)`` (``initial = "prior"``).
    """

    inputs: NDArray[np.float64]
    outputs: NDArray[np.int64]
    targets: NDArray[np.float64]
    eligible: NDArray[np.bool_]
    layout: ParameterLayout
    n_data_coordinates: int = 0
    centres: NDArray[np.float64] | None = None
    prior: NDArray[np.float64] | None = None


@dataclass
class GroupInitialization:
    """What :func:`initialize_group` fixes for one group.

    Attributes
    ----------
    axes
        Indices of the kept input axes (into ``m_in``), ``(m,)``.
    mean, scale
        Standardization of the kept axes, ``(m,)`` each: ``z = (x - mean) / scale``.
    centres
        Each output's centres in the standardized kept axes, ``(O, Ncp, m)`` (they differ
        only in the data coordinates).
    eta
        The initial parameters ``(n_params, N)``.
    beta
        With ``fix_beta``: the shared scales ``(Ncp, m)`` or ``(Ncp,)``; else ``None``.
    sigma
        The pooled standardized standard deviation of each kept axis (beta0's), ``(m,)``.
    locality
        ``max_i K / mean_i K`` of every datum and member at ``eta``, ``(n_d, N)``.
    anchors
        ``(O, N, 2)``: each member's and output's anchor ``(datum, member)``.
    unanchored
        The outputs that had no datum to anchor on (their ``c0`` is 0).
    """

    axes: NDArray[np.int64]
    mean: NDArray[np.float64]
    scale: NDArray[np.float64]
    centres: NDArray[np.float64]
    eta: NDArray[np.float64]
    beta: NDArray[np.float64] | None
    sigma: NDArray[np.float64]
    locality: NDArray[np.float64]
    anchors: NDArray[np.int64] = field(default_factory=lambda: np.zeros((0, 0, 2), np.int64))
    unanchored: tuple[int, ...] = ()

    def standardized(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return raw inputs ``(n, m_in)`` standardized on the kept axes, ``(n, m)``."""
        return (np.asarray(x, dtype=np.float64)[:, self.axes] - self.mean) / self.scale


def _kernel_scales(
    layout: ParameterLayout,
    axes: NDArray[np.int64],
    eta: NDArray[np.float64],
    fixed: NDArray[np.float64] | None,
) -> NDArray[np.float64]:
    """Return one member's scales for the kernel, ``(Ncp, m)`` or ``(Ncp,)``."""
    if layout.fix_beta:
        assert fixed is not None
        return fixed
    rows = layout.scale_rows(eta)
    if layout.scales == "per_axis":
        return np.ascontiguousarray(rows[axes].T)
    return rows


def group_residuals(
    init: GroupInitialization,
    layout: ParameterLayout,
    x: NDArray[np.float64],
    outputs: NDArray[np.int64],
    eta: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Return one member's kernel sums ``(n,)`` at raw inputs ``x`` ``(n, m_in)``.

    ``outputs`` ``(n,)`` is each row's output index; ``eta`` the member's group block
    ``(n_params,)``. The output scale ``u`` is the caller's.
    """
    z = init.standardized(x)
    beta = _kernel_scales(layout, init.axes, eta, init.beta)
    weights = layout.weights(eta)
    out = np.zeros(len(z))
    for k in np.unique(outputs):
        rows = np.flatnonzero(outputs == k)
        out[rows] = kernel_matrix(z[rows], init.centres[k], beta) @ weights[k]
    return out


def initialize_group(
    data: GroupInputs, options: InitOptions, rng: np.random.Generator
) -> GroupInitialization:
    """Initialize one group from its iteration-0 data (the module docstring's rules).

    Draws from ``rng``, in order: the centres' Latin hypercube (``placement = "lhs"``
    without given centres), the scales' ``xi`` (``(m, Ncp, N)`` per axis or ``(Ncp, N)``
    per centre; ``(m, Ncp)`` or ``(Ncp,)`` once with ``fix_beta``), then for each output
    and member: the anchor (one integer), and with ``anchor = "random"`` one ``xi`` for
    alpha.

    Raises
    ------
    ValueError
        If the data are inconsistent, every axis is constant, or an output has no
        eligible datum.
    """
    x = np.asarray(data.inputs, dtype=np.float64)
    n_d, m_in, n_members = x.shape
    layout = data.layout
    q = int(data.n_data_coordinates)
    if m_in > layout.n_axes or layout.n_centres != options.n_centres:
        raise ValueError(
            f"inputs of {m_in} axes and {options.n_centres} centres do not fit the layout "
            f"({layout.n_axes} axes, {layout.n_centres} centres)"
        )
    if data.targets.shape != (n_d, n_members) or data.outputs.shape != (n_d,):
        raise ValueError("targets must be (n_d, N) and outputs (n_d,)")
    eligible = np.asarray(data.eligible, dtype=bool)
    if eligible.shape not in ((n_d,), (n_d, n_members)):
        raise ValueError("eligible must be (n_d,) or (n_d, N)")
    pooled = np.moveaxis(x, 2, 1).reshape(n_d * n_members, m_in)
    spread = pooled.max(axis=0) - pooled.min(axis=0)
    size = np.abs(pooled).max(axis=0)
    axes = np.flatnonzero(spread > CONSTANT_RTOL * size).astype(np.int64)
    if axes.size == 0:
        raise ValueError("every input axis is constant over the iteration-0 data")
    base_axes = axes[axes < m_in - q]
    m = axes.size
    ens_mean = x.mean(axis=2)[:, axes]
    if options.standardize:
        mean = ens_mean.mean(axis=0)
        sd = ens_mean.std(axis=0)
        # An input that differs between members but not over the data (a static property) has an
        # ensemble mean constant up to rounding: it is scaled by its spread over the members,
        # so that its units do not weigh in what the axes share (one scale per centre).
        over_members = pooled[:, axes].std(axis=0, ddof=1)
        scale = np.where(sd > CONSTANT_RTOL * size[axes], sd, over_members)
    else:
        mean, scale = np.zeros(m), np.ones(m)
    z_pooled = (pooled[:, axes] - mean) / scale
    z_mean = (ens_mean - mean) / scale
    sigma = z_pooled.std(axis=0, ddof=1) if z_pooled.shape[0] > 1 else np.ones(m)
    sigma = np.where(sigma > 0, sigma, 1.0)
    n_base = base_axes.size
    n_outputs = layout.n_outputs
    # Base coordinates of the centres, standardized.
    if data.centres is not None:
        given = np.asarray(data.centres, dtype=np.float64)
        if given.shape != (options.n_centres, m_in - q):
            raise ValueError(
                f"given centres must be ({options.n_centres}, {m_in - q}), got {given.shape}"
            )
        base = (given[:, base_axes] - mean[:n_base]) / scale[:n_base]
    else:
        lo, hi = widened_range(z_pooled[:, :n_base].min(axis=0), z_pooled[:, :n_base].max(axis=0))
        if options.placement == "linspace":
            if n_base != 1:
                raise ValueError("placement = 'linspace' needs one base input axis")
            base = np.linspace(lo[0], hi[0], options.n_centres)[:, None]
        else:
            base = latin_hypercube(rng, options.n_centres, lo, hi)
    centres = np.empty((n_outputs, options.n_centres, m))
    centres[:, :, :n_base] = base
    if m > n_base:
        for k in range(n_outputs):
            rows = data.outputs == k
            if not rows.any():
                centres[k, :, n_base:] = 0.0
                continue
            points, values = z_mean[rows, :n_base], z_mean[rows, n_base:]
            if options.centre_rule == "above_and_smallest":
                centres[k, :, n_base:] = above_and_smallest_coordinates(
                    points, values, base, options.neighbours
                )
            else:
                centres[k, :, n_base:] = knn_coordinates(points, values, base, options.neighbours)
    # The scales: beta0 = exp(xi) / sigma.
    n_centres = options.n_centres
    beta_fixed: NDArray[np.float64] | None = None
    # One scale per centre is set by the axes' root-mean-square sigma (an APEX option).
    rms = sigma if options.scales == "per_axis" else np.array([np.sqrt(np.mean(sigma**2))])
    if options.fix_beta:
        if options.scales == "per_axis":
            beta_fixed = np.ascontiguousarray(np.exp(rng.standard_normal((m, n_centres))).T / rms)
        else:
            beta_fixed = np.exp(rng.standard_normal(n_centres)) / rms[0]
        member_beta = [beta_fixed] * n_members
        scale_rows = None
    elif options.scales == "per_axis":
        xi = rng.standard_normal((m, n_centres, n_members))
        kept = np.exp(xi) / sigma[:, None, None]
        scale_rows = np.zeros((layout.n_axes, n_centres, n_members))
        scale_rows[axes] = kept
        member_beta = [np.ascontiguousarray(kept[:, :, j].T) for j in range(n_members)]
    else:
        xi = rng.standard_normal((n_centres, n_members))
        scale_rows = np.exp(xi) / rms[0]
        member_beta = [scale_rows[:, j] for j in range(n_members)]
    # The weights.
    z_all = (x[:, axes, :] - mean[None, :, None]) / scale[None, :, None]  # (n_d, m, N)
    weights = np.zeros((n_outputs, n_centres, n_members))
    anchors = np.zeros((n_outputs, n_members, 2), dtype=np.int64)
    unanchored: list[int] = []
    if options.initial == "prior":
        if data.prior is None or data.prior.shape != (layout.n_params, n_members):
            raise ValueError("initial = 'prior' needs the prior's rows of the group")
        weights = np.array(layout.weights(np.asarray(data.prior, dtype=np.float64)))
    else:
        for k in range(n_outputs):
            if eligible.ndim == 2:
                if not _anchor_per_member(
                    k, data, eligible, options, rng, member_beta, z_all, centres, weights, anchors
                ):
                    unanchored.append(k)
                continue
            candidates = np.flatnonzero((data.outputs == k) & eligible)
            if candidates.size == 0:
                # No datum to anchor on (held out, or a well shut at every assimilated
                # time): c0 = 0, so the output's residual is 0, and its weights' anomalies
                # are 0, so no update moves them.
                unanchored.append(k)
                continue
            for j in range(n_members):
                if options.anchor == "random":
                    pick = int(rng.integers(candidates.size * n_members))
                    datum, source = int(candidates[pick % candidates.size]), pick // candidates.size
                else:
                    datum, source = int(candidates[rng.integers(candidates.size)]), j
                anchors[k, j] = (datum, source)
                beta = member_beta[j]
                if options.init_layout == "interleaved" and beta.ndim == 2:
                    beta = interleaved(beta)
                kernel = kernel_matrix(z_all[datum : datum + 1, :, source], centres[k], beta)[0]
                ktk = float(kernel @ kernel)
                if options.anchor == "random":
                    alpha = max(ktk * float(np.exp(rng.standard_normal())), ALPHA_FLOOR)
                else:
                    alpha = options.anchor_b
                weights[k, :, j] = anchor_weights(kernel, float(data.targets[datum, source]), alpha)
    eta = layout.join(weights, scale_rows)
    # The locality statistics at the initial scales, over every datum and member.
    locality = np.empty((n_d, n_members))
    for j in range(n_members):
        for k in range(n_outputs):
            rows = np.flatnonzero(data.outputs == k)
            if rows.size:
                kernel = kernel_matrix(z_all[rows, :, j], centres[k], member_beta[j])
                locality[rows, j] = locality_ratios(kernel)
    return GroupInitialization(
        axes=axes,
        mean=mean,
        scale=scale,
        centres=centres,
        eta=eta,
        beta=beta_fixed,
        sigma=sigma,
        locality=locality,
        anchors=anchors,
        unanchored=tuple(unanchored),
    )


def _anchor_per_member(
    k: int,
    data: GroupInputs,
    eligible: NDArray[np.bool_],
    options: InitOptions,
    rng: np.random.Generator,
    member_beta: list[NDArray[np.float64]],
    z_all: NDArray[np.float64],
    centres: NDArray[np.float64],
    weights: NDArray[np.float64],
    anchors: NDArray[np.int64],
) -> bool:
    """Fit output ``k``'s ``c0`` with per-member eligibility ``(n_d, N)``, in place.

    As the per-datum path (one anchor per member, ``anchor_weights``), but the anchor of
    member ``j`` is drawn among the data eligible for its source (``"member"``: its own;
    ``"random"``: any eligible (datum, member) pair). A member with no eligible datum keeps
    ``c0 = 0`` for ``k`` and the anchor ``(-1, -1)``. Returns whether any member anchored.
    """
    rows = data.outputs == k
    pairs = np.argwhere(rows[:, None] & eligible)  # (datum, source), C order
    if pairs.size == 0:
        anchors[k, :] = -1  # no member anchored: the documented (-1, -1), not the zeros
        return False
    for j in range(eligible.shape[1]):
        if options.anchor == "random":
            datum, source = (int(v) for v in pairs[int(rng.integers(len(pairs)))])
        else:
            candidates = np.flatnonzero(rows & eligible[:, j])
            if candidates.size == 0:
                anchors[k, j] = (-1, -1)
                continue
            datum, source = int(candidates[rng.integers(candidates.size)]), j
        anchors[k, j] = (datum, source)
        beta = member_beta[j]
        if options.init_layout == "interleaved" and beta.ndim == 2:
            beta = interleaved(beta)
        kernel = kernel_matrix(z_all[datum : datum + 1, :, source], centres[k], beta)[0]
        ktk = float(kernel @ kernel)
        if options.anchor == "random":
            alpha = max(ktk * float(np.exp(rng.standard_normal())), ALPHA_FLOOR)
        else:
            alpha = options.anchor_b
        weights[k, :, j] = anchor_weights(kernel, float(data.targets[datum, source]), alpha)
    return True


def null_initialization(layout: ParameterLayout, n_members: int) -> GroupInitialization:
    """Return the initialization of a group with no data: no axes, ``eta0 = 0`` (``r = 0``).

    Its parameters' anomalies are 0, so no ensemble update moves them: the group stays
    without effect (e.g. a well whose data are all held out).
    """
    return GroupInitialization(
        axes=np.zeros(0, dtype=np.int64),
        mean=np.zeros(0),
        scale=np.zeros(0),
        centres=np.zeros((layout.n_outputs, layout.n_centres, 0)),
        eta=np.zeros((layout.n_params, n_members)),
        beta=(
            None
            if not layout.fix_beta
            else np.zeros(layout.n_centres)
            if layout.scales == "per_centre"
            else np.zeros((layout.n_centres, 0))
        ),
        sigma=np.zeros(0),
        locality=np.zeros((0, n_members)),
        unanchored=tuple(range(layout.n_outputs)),
    )


def median_locality(ratios: Sequence[float] | NDArray[np.float64]) -> float:
    """Return the median of locality ratios, ``nan`` counted as 0 (a degenerate kernel)."""
    values = np.nan_to_num(np.asarray(ratios, dtype=np.float64), nan=0.0)
    return float(np.median(values)) if values.size else 0.0
