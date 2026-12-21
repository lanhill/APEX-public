r"""Control-aware bounded corrections of a well's outputs.

The additive PG-LSTM correction ``y = g + u (2 s - 1)`` can leave the physical range: a
negative rate or bottom-hole pressure, a water cut outside ``[0, 1]``, or an oil rate whose
liquid rate is off the well's history target. Here the network's output ``z = 2 s - 1`` in
``(-1, 1)`` becomes a bounded shift ``r' = c z`` (``c`` per data type) applied on a scale
where every value of ``r'`` keeps ``y`` in its bounds, chosen by the producer's active
control at that report time, read from ``g`` itself:

- **on its liquid-rate target** (a ``WCONHIST`` producer under ``WHISTCTL LRAT`` whose BHP is
  above its floor): the water cut on the logit scale, the oil rate derived from it so that
  the liquid rate stays the target exactly, the BHP multiplicatively above the floor:

  .. math::

      y_{wct} = \sigma(\operatorname{logit} g_{wct} + r'_{wct}),\quad
      y_{opr} = T (1 - y_{wct}),\quad
      y_{bhp} = F + (g_{bhp} - F) e^{r'_{bhp}};

- **at its BHP floor** ``F`` (it cannot deliver the target): the BHP as simulated, the water
  cut as above, and the liquid rate's fraction of the target ``q = g_{liq} / T`` on the logit
  scale, the oil rate following the corrected water cut, so ``0 <= y_{opr} <= T (1 - y_{wct})``:

  .. math::

      y_{opr} = T (1 - y_{wct}) \, \sigma(\operatorname{logit} q + r'_{opr});

- **shut, without a target, or in neither state** (liquid off its target while above the
  floor, or a water cut of 1 there): the rates as simulated (``y = g``), the BHP
  multiplicatively above the floor (a shut well's BHP is measured, as the additive model
  corrects it).

An injector's BHP is corrected multiplicatively above 0, ``y = g e^{r'}``, open or shut.

``y`` is continuous in the network's parameters; across a change of state (a member's
simulated BHP reaching the floor, its liquid rate leaving the target) it jumps by about
``T |y_wct - g_wct|`` when ``r' != 0``, as ``g`` itself changes regime.

``sigma(logit p + r)`` is evaluated in the closed form ``p e^r / (1 - p + p e^r)``: exact at
``p = 0`` and ``p = 1`` (a bound is inert, no ``epsilon`` clipping needed), and its
denominator is at least ``min(1, e^r) > 0`` for ``p`` in ``[0, 1]``. Values a rounding error
outside their bounds (a water cut of ``1 + 1e-12``) are first clipped to them.

Kernels: arrays in and out, no I/O. Shapes are ``(n_steps,)``, one well over its report times.

Reference: none published; the design is the PI's (2026-12-12), recorded with its
validation (exact bounds, inert bounds, the additive limit as
``c -> 0``).
"""

from typing import Final

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "FLOOR",
    "OTHER",
    "RATE",
    "SHUT",
    "classify_producer",
    "injector_bhp",
    "injector_shift",
    "logit_shift",
    "producer_outputs",
    "producer_shifts",
]

#: A producer's state at a report time (:func:`classify_producer`).
SHUT: Final = 0
RATE: Final = 1
FLOOR: Final = 2
OTHER: Final = 3


def logit_shift(p: NDArray[np.float64], r: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return ``sigma(logit(p) + r)`` for ``p`` in ``[0, 1]``, exact at the bounds.

    Parameters
    ----------
    p
        Fractions, any shape; values outside ``[0, 1]`` (rounding) are clipped to it.
    r
        Shifts on the logit scale, broadcast with ``p``.

    Returns
    -------
    NDArray
        ``p e^r / (1 - p + p e^r)``, in ``[0, 1]``.
    """
    p = np.clip(np.asarray(p, dtype=np.float64), 0.0, 1.0)
    grow = np.exp(np.asarray(r, dtype=np.float64))
    # sigma(logit p + r) = p e^r / ((1 - p) + p e^r); the denominator is >= min(1, e^r).
    out: NDArray[np.float64] = p * grow / ((1.0 - p) + p * grow)
    return out


def _above(
    g: NDArray[np.float64], lower: NDArray[np.float64], r: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return ``lower + (g - lower) e^r`` where ``g > lower``, else ``g`` (inert)."""
    out: NDArray[np.float64] = np.where(g > lower, lower + (g - lower) * np.exp(r), g)
    return out


def classify_producer(
    g_opr: NDArray[np.float64],
    g_wct: NDArray[np.float64],
    g_bhp: NDArray[np.float64],
    target: NDArray[np.float64],
    floor: NDArray[np.float64],
    open_: NDArray[np.bool_],
    *,
    floor_tolerance: float,
    target_tolerance: float,
) -> NDArray[np.int8]:
    """Return a producer's state at each report time: :data:`SHUT`, :data:`RATE`, ...

    Parameters
    ----------
    g_opr, g_wct, g_bhp
        Simulated oil rate, water cut and BHP, ``(n_steps,)``, deck units.
    target
        Liquid-rate target, ``(n_steps,)`` (0: none).
    floor
        BHP floor, ``(n_steps,)``.
    open_
        Whether the well is open, ``(n_steps,)``.
    floor_tolerance
        At the floor when ``|g_bhp - F| <= floor_tolerance * F``.
    target_tolerance
        On the target when ``|g_liq - T| <= target_tolerance * T``, ``g_liq = g_opr / (1 - g_wct)``.

    Returns
    -------
    NDArray
        ``(n_steps,)`` int8: :data:`SHUT` (shut or no target), :data:`RATE` (on the
        target, at the floor or not), :data:`FLOOR` (at the floor, off the target), or
        :data:`OTHER` (above the floor and off the target, or a water cut of 1 there).

    Notes
    -----
    The liquid rate is ``g_opr / (1 - g_wct)``: summary values are float32, so near a water
    cut of 1 it loses precision (relative error about 2e-4 at 0.9999, 1e-3 at 0.99999, for
    float32-rounded inputs) and a rate-controlled row there may be classified
    :data:`OTHER`, its rates left as simulated and counted in the log.
    """
    wct = np.clip(g_wct, 0.0, 1.0)
    oil_fraction = 1.0 - wct
    with np.errstate(divide="ignore", invalid="ignore"):
        liquid = np.where(
            oil_fraction > 0, g_opr / np.where(oil_fraction > 0, oil_fraction, 1.0), np.nan
        )
    at_floor = np.abs(g_bhp - floor) <= floor_tolerance * floor
    on_target = np.abs(liquid - target) <= target_tolerance * target  # NaN compares False
    state = np.full(np.shape(g_bhp), OTHER, dtype=np.int8)
    # On its target wins: a well that just makes its target with its BHP at the floor is
    # rate-controlled (its share q would be 1, where the oil-rate shift is dead).
    state[at_floor] = FLOOR
    state[on_target] = RATE
    state[~np.asarray(open_, dtype=bool) | ~(target > 0)] = SHUT
    return state


def producer_outputs(
    state: NDArray[np.int8],
    g_opr: NDArray[np.float64],
    g_wct: NDArray[np.float64],
    g_bhp: NDArray[np.float64],
    target: NDArray[np.float64],
    floor: NDArray[np.float64],
    r_opr: NDArray[np.float64],
    r_wct: NDArray[np.float64],
    r_bhp: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return a producer's corrected oil rate, water cut and BHP (the module docstring).

    Parameters
    ----------
    state
        :func:`classify_producer`'s, ``(n_steps,)``.
    g_opr, g_wct, g_bhp, target, floor
        As :func:`classify_producer`'s, ``(n_steps,)``.
    r_opr, r_wct, r_bhp
        The shifts ``r' = c z``, ``(n_steps,)`` (0 for an output the network does not
        correct).

    Returns
    -------
    tuple of NDArray
        ``(y_opr, y_wct, y_bhp)``, each ``(n_steps,)``.
    """
    rate, at_floor = state == RATE, state == FLOOR
    corrected = rate | at_floor
    y_wct = np.where(corrected, logit_shift(g_wct, r_wct), g_wct)
    oil_room = target * (1.0 - y_wct)  # the oil rate at the target's liquid rate
    with np.errstate(divide="ignore", invalid="ignore"):
        share = g_opr / (target * (1.0 - np.clip(g_wct, 0.0, 1.0)))
    share = np.where(np.isfinite(share), share, 0.0)
    y_opr = np.where(
        rate, oil_room, np.where(at_floor, oil_room * logit_shift(share, r_opr), g_opr)
    )
    y_bhp = np.where(at_floor, g_bhp, _above(g_bhp, floor, r_bhp))
    return y_opr, y_wct, y_bhp


def injector_bhp(g_bhp: NDArray[np.float64], r_bhp: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return an injector's corrected BHP ``g e^{r'}``, ``(n_steps,)`` (``g <= 0`` inert)."""
    return _above(np.asarray(g_bhp, dtype=np.float64), np.zeros(np.shape(g_bhp)), r_bhp)


def _logit_difference(y: NDArray[np.float64], p: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return ``logit y - logit p`` where both are strictly inside ``(0, 1)``, else NaN."""
    inside = (y > 0) & (y < 1) & (p > 0) & (p < 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        out: NDArray[np.float64] = np.where(
            inside, np.log(y / (1.0 - y)) - np.log(p / (1.0 - p)), np.nan
        )
    return out


def _log_ratio_above(
    y: NDArray[np.float64], g: NDArray[np.float64], lower: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return ``ln((y - lower) / (g - lower))`` where both exceed ``lower``, else NaN."""
    inside = (y > lower) & (g > lower)
    with np.errstate(divide="ignore", invalid="ignore"):
        out: NDArray[np.float64] = np.where(inside, np.log((y - lower) / (g - lower)), np.nan)
    return out


def producer_shifts(
    state: NDArray[np.int8],
    g_opr: NDArray[np.float64],
    g_wct: NDArray[np.float64],
    g_bhp: NDArray[np.float64],
    target: NDArray[np.float64],
    floor: NDArray[np.float64],
    y_opr: NDArray[np.float64],
    y_wct: NDArray[np.float64],
    y_bhp: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return the shifts ``r'`` with which :func:`producer_outputs` gives ``y``, NaN where none.

    The inverse of :func:`producer_outputs` per output and report time, for a start that
    reproduces given values. A shift is NaN where no shift reaches
    ``y`` or none acts: the water cut shut or in neither state, or ``y_wct`` or ``g_wct``
    at 0 or 1; the oil rate except at the floor (on the target it follows the water cut),
    or a share at 0 or 1; the BHP at the floor, or ``y_bhp`` or ``g_bhp`` not above the
    floor; and wherever ``y`` is NaN (not observed).

    Parameters
    ----------
    state, g_opr, g_wct, g_bhp, target, floor
        As :func:`producer_outputs`', ``(n_steps,)``.
    y_opr, y_wct, y_bhp
        The values to reproduce, ``(n_steps,)``, NaN where none is given. At the floor the
        oil rate's shift is taken with the water cut at ``y_wct`` where it is given and
        reached, else at ``g_wct`` (the water cut's shift 0).

    Returns
    -------
    tuple of NDArray
        ``(r_opr, r_wct, r_bhp)``, each ``(n_steps,)``: ``producer_outputs(state, ...,
        r_opr, r_wct, r_bhp)`` equals ``y`` wherever the shift is finite (and every other
        shift is what it returns there).
    """
    rate, at_floor = state == RATE, state == FLOOR
    corrected = rate | at_floor
    wct = np.clip(g_wct, 0.0, 1.0)
    r_wct = np.where(corrected, _logit_difference(y_wct, wct), np.nan)
    reached_wct = np.where(np.isfinite(r_wct), y_wct, wct)
    with np.errstate(divide="ignore", invalid="ignore"):
        share = g_opr / (target * (1.0 - wct))
        wanted = y_opr / (target * (1.0 - reached_wct))
    share = np.where(np.isfinite(share), share, 0.0)
    r_opr = np.where(at_floor, _logit_difference(wanted, np.clip(share, 0.0, 1.0)), np.nan)
    r_bhp = np.where(at_floor, np.nan, _log_ratio_above(y_bhp, g_bhp, floor))
    return r_opr, r_wct, r_bhp


def injector_shift(g_bhp: NDArray[np.float64], y_bhp: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the shift ``ln(y / g)`` with which :func:`injector_bhp` gives ``y``, NaN where none.

    ``(n_steps,)``; NaN where ``y`` or ``g`` is not above 0, or ``y`` is NaN.
    """
    g = np.asarray(g_bhp, dtype=np.float64)
    return _log_ratio_above(np.asarray(y_bhp, dtype=np.float64), g, np.zeros(np.shape(g)))
