"""Well-level aggregates of ``pg_lstm``'s physics inputs.

The inputs of the shared networks (``architecture = "shared"``): per well and report time,
seven physics aggregates over the well's open blocks, two time features and an open flag,
``I = 10``. The aggregates are the features of a ridge-regression check which, pooled over
wells and times, predicted the Brugge benchmark's model error on unseen wells.

With ``B`` the blocks perforated at the report time and not padding (a block whose features
are all 0, :func:`~apex.simulation.model_error.well_features`' padding of an unperforated or
inactive block) and ``kh_b = PERMX_b DZ_b``:

====  ==================================================
slot  aggregate (raw)
====  ==================================================
0     mean of SWAT over B
1     sum kh_b SWAT_b / sum kh_b
2     mean of PRESS_DIFF over B (WBHP minus block pressure)
3     mean of OIL_DEN over B
4     mean of WAT_DEN over B
5     ln sum_B kh_b
6     mean of PORO over B
====  ==================================================

Slots 5 and 6 are static (their value changes only when ``B`` does). Time: with ``y_t`` the
years (days / 365.25) from the time origin to each report date, slot 7 is ``y`` and slot 8
``ln y``, each standardized over all the model's report dates (ddof 0). Slot 9 is 1 where
the well is open and ``B`` is not empty, else 0.

These are pure array functions: no I/O, members on the last axis.
"""

import datetime as dt
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "AGGREGATES",
    "N_AGGREGATES",
    "N_INPUTS",
    "STATIC_AGGREGATES",
    "aggregate_features",
    "time_features",
]

#: The seven physics aggregates, in slot order.
AGGREGATES = (
    "SWAT mean",
    "SWAT kh-weighted",
    "PRESS_DIFF mean",
    "OIL_DEN mean",
    "WAT_DEN mean",
    "ln sum kh",
    "PORO mean",
)
N_AGGREGATES = len(AGGREGATES)
#: Inputs of a shared network: the aggregates, ``y`` and ``ln y``, the open flag.
N_INPUTS = N_AGGREGATES + 3
#: The static aggregates (slots 5 and 6): constant in time while ``B`` is.
STATIC_AGGREGATES = (5, 6)
#: The features the aggregates read, from an oil-water layout's ``feature_names``.
_NEEDED = ("DZ", "PERMX", "PORO", "OIL_DEN", "WAT_DEN", "SWAT", "PRESS_DIFF")


def aggregate_features(
    physics: NDArray[np.floating],
    perforated: NDArray[np.bool_],
    names: Sequence[str],
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Return a well's raw aggregates and where ``B`` is not empty.

    Parameters
    ----------
    physics
        The well's physics inputs, ``(L, F B)`` or ``(L, F B, n)``: slot ``j`` is feature
        ``j // B`` at block ``j % B`` (:func:`~apex.simulation.model_error.well_features`).
    perforated
        Whether each block is perforated at each report time, ``(L, B)``.
    names
        The layout's features, ``F`` of them (an oil-water deck's ``feature_names``).

    Returns
    -------
    tuple
        The aggregates ``(L, 7)`` or ``(L, 7, n)`` (0 where ``B`` is empty) and whether
        ``B`` is not empty, ``(L,)`` or ``(L, n)``.

    Raises
    ------
    ValueError
        If the shapes disagree, a needed feature is missing, or a non-empty ``B`` has no
        positive ``kh`` (``ln sum kh`` and the weighting would be undefined).
    """
    x = np.asarray(physics, dtype=np.float64)
    single = x.ndim == 2
    if single:
        x = x[:, :, None]
    perforated = np.asarray(perforated, dtype=bool)
    if x.ndim != 3 or perforated.ndim != 2 or perforated.shape[0] != x.shape[0]:
        raise ValueError(
            f"physics must be (L, F B[, n]) and perforated (L, B), got {np.shape(physics)} "
            f"and {perforated.shape}"
        )
    missing = [n for n in _NEEDED if n not in names]
    if missing:
        raise ValueError(f"the aggregates need the features {missing}, not in {list(names)}")
    steps, blocks, members = x.shape[0], perforated.shape[1], x.shape[2]
    if x.shape[1] != len(names) * blocks:
        raise ValueError(
            f"physics has {x.shape[1]} slots, not {len(names)} features x {blocks} blocks"
        )
    by_block = x.reshape(steps, len(names), blocks, members)  # (L, F, B, n)
    live = perforated[:, :, None] & ~np.all(by_block == 0.0, axis=1)  # (L, B, n)
    count = live.sum(axis=1)  # (L, n)
    open_b = count > 0

    def feature(name: str) -> NDArray[np.float64]:
        return np.where(live, by_block[:, names.index(name)], 0.0)  # (L, B, n)

    def mean(name: str) -> NDArray[np.float64]:
        return feature(name).sum(axis=1) / np.maximum(count, 1)

    kh = feature("PERMX") * feature("DZ")
    total = kh.sum(axis=1)  # (L, n)
    if np.any(open_b & ~(total > 0)):
        raise ValueError(
            "a well's open blocks have no positive PERMX * DZ: ln sum kh and the kh-weighted "
            "water saturation are undefined"
        )
    safe = np.where(open_b, total, 1.0)
    result = np.stack(
        [
            mean("SWAT"),
            (kh * feature("SWAT")).sum(axis=1) / safe,
            mean("PRESS_DIFF"),
            mean("OIL_DEN"),
            mean("WAT_DEN"),
            np.log(safe),
            mean("PORO"),
        ],
        axis=1,
    )  # (L, 7, n)
    result = np.where(open_b[:, None, :], result, 0.0)
    if single:
        return result[:, :, 0], open_b[:, 0]
    return result, open_b


def time_features(report_dates: Sequence[str], origin: str) -> NDArray[np.float64]:
    """Return the standardized time features ``(L, 2)``: ``y`` and ``ln y`` per report date.

    ``y_t`` is the years (days / 365.25) from ``origin`` to report date ``t``; each column is
    standardized over all ``L`` dates (ddof 0), a column without spread (one date) is 0.

    Raises
    ------
    ValueError
        If a date is not ISO, or a report date is not after the origin (``ln y`` needs
        ``y > 0``).
    """
    start = dt.date.fromisoformat(str(origin))
    years = np.array(
        [(dt.date.fromisoformat(str(d)) - start).days / 365.25 for d in report_dates],
        dtype=np.float64,
    )
    if years.size == 0 or np.any(years <= 0):
        raise ValueError(
            f"every report date must be after time_origin {origin}, got {list(report_dates)}"
        )
    columns = []
    for values in (years, np.log(years)):
        spread = values.std()
        columns.append((values - values.mean()) / spread if spread > 0 else np.zeros_like(values))
    return np.stack(columns, axis=1)
