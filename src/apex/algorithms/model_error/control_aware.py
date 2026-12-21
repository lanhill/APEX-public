r"""The control-aware bounded correction of well data, for any model (no I/O).

revisions 12-14 and. A model gives, per corrected datum, a
value ``z`` (unit-bounded, as ``pg_lstm``'s ``2 s - 1``, or unbounded, as ``kernel_rbf``'s
kernel sum); :class:`ControlAwareTransform` makes it the bounded shift ``r'`` of its data
type and corrects a **base forecast** ``g`` with it, so that the result ``y`` stays within
each well's physical and control bounds (:mod:`apex.algorithms.model_error.bounded`):
water cuts in ``[0, 1]``, a producer's liquid rate on its history target, its BHP at or
above its floor, an injector's BHP above 0.

What the transform needs, and nothing else:

- the wells (:class:`~apex.domain.wells.WellSchedule`: kind, outputs, open status per
  report time);
- each producer's controls (:class:`~apex.domain.wells.ProducerControls`: liquid target and
  BHP floor per report time), from any source (a deck's schedule, another simulator's
  input, a control schedule);
- the base forecast ``g`` of every producer's ``WOPR``, ``WWCT`` and ``WBHP`` and every
  injector's ``WBHP`` at the report times: a simulator's run for a model-error model, or any
  other base a model corrects (a coarse model, a proxy).

It gives the forward correction (:meth:`~ControlAwareTransform.residuals`), its inverse
(:meth:`~ControlAwareTransform.shifts_reproducing`: the shifts that reproduce given values,
for a model's start or training targets), the reachability check of observations, and
which outputs' shifts act on a datum (:meth:`~ControlAwareTransform.drivers`: the oil rate
follows the corrected water cut), for a model's localization mask.

Shapes: every series is ``(n_steps,)``, one well's output over the report times, keyed
``"<type>:<well>"``.

Reference: none published; the design is the PI's (2026-12-12), recorded with its
validation.
"""

import logging
import math
from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from apex.algorithms.model_error.bounded import (
    OTHER,
    classify_producer,
    injector_bhp,
    injector_shift,
    producer_outputs,
    producer_shifts,
)
from apex.domain.observations import ObservationSet
from apex.domain.wells import ProducerControls, WellSchedule

__all__ = [
    "CONTROL_AWARE_DATA",
    "MAX_BOUND_SCALE",
    "ControlAwareTransform",
    "bounded_shift",
    "unbounded_value",
]

logger = logging.getLogger(__name__)

#: The data types the correction corrects, per kind of well.
CONTROL_AWARE_DATA = {"producer": ("WOPR", "WBHP", "WWCT"), "injector": ("WBHP",)}
#: The largest bound ``c``: a shift's factor ``e^{c z}`` stays within ``e^{+-20}``.
MAX_BOUND_SCALE = 20.0
#: The base forecast's types per kind of well (every one is read, modelled or not).
BASE_DATA = {"producer": ("WOPR", "WWCT", "WBHP"), "injector": ("WBHP",)}


def bounded_shift(value: NDArray[np.float64], scale: float) -> NDArray[np.float64]:
    """Return ``r' = c tanh(k)`` from an unbounded value ``k`` (any shape), ``|r'| < c``."""
    out: NDArray[np.float64] = scale * np.tanh(np.asarray(value, dtype=np.float64))
    return out


def unbounded_value(
    shift: NDArray[np.float64], scale: float, clip: float
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Return ``k = artanh(r' / c)`` with ``|r' / c|`` clipped to ``clip``, and where clipped.

    The inverse of :func:`bounded_shift`. NaN stays NaN (no target)
    and is not counted as clipped.

    Parameters
    ----------
    shift
        ``r'``, any shape.
    scale
        ``c > 0``.
    clip
        ``rho`` in ``(0, 1)``: ``|k| <= artanh(rho)``.

    Returns
    -------
    tuple
        ``(k, clipped)``, both of ``shift``'s shape.
    """
    ratio = np.asarray(shift, dtype=np.float64) / scale
    with np.errstate(invalid="ignore"):
        clipped = np.abs(ratio) > clip  # NaN compares False
    k: NDArray[np.float64] = np.arctanh(np.clip(ratio, -clip, clip))
    return k, clipped


class ControlAwareTransform:
    """The bounds, controls and transforms of the control-aware correction.

    Parameters
    ----------
    owner
        The model's name, in messages (``"pg_lstm"``, ``"kernel_rbf"``).
    wells
        The corrected wells, with their outputs and open status per report time.
    bound_scales
        ``c`` of each type's shift ``r'``, keyed ``"WOPR"``, ``"WWCT"``, ``"WBHP"``.
    bound_scale_wbhp_injector
        The injectors' WBHP bound; ``None`` takes ``bound_scales["WBHP"]``.
    floor_tolerance, target_tolerance
        :func:`~apex.algorithms.model_error.bounded.classify_producer`'s.
    reach_sigmas
        An observation outside its bounds by more than this many standard deviations is
        refused (:meth:`check_reachable`).
    report_dates
        The ISO date of each report time, to place observations (may be empty: an oil
        rate is then bounded by the well's largest target).

    Raises
    ------
    ValueError
        If a well corrects a type the transform does not take, a producer corrects ``WWCT``
        without ``WOPR``, or a bound or tolerance is out of range.
    """

    def __init__(
        self,
        owner: str,
        wells: Sequence[WellSchedule],
        bound_scales: Mapping[str, float],
        bound_scale_wbhp_injector: float | None = None,
        floor_tolerance: float = 1e-3,
        target_tolerance: float = 1e-3,
        reach_sigmas: float = 3.0,
        report_dates: Sequence[str] = (),
    ) -> None:
        self.owner = owner
        self.wells = list(wells)
        self.bound_scales = {k: float(v) for k, v in bound_scales.items()}
        self.bound_scale_wbhp_injector = (
            None if bound_scale_wbhp_injector is None else float(bound_scale_wbhp_injector)
        )
        self.floor_tolerance = float(floor_tolerance)
        self.target_tolerance = float(target_tolerance)
        self.reach_sigmas = float(reach_sigmas)
        self.report_dates = tuple(report_dates)
        self.controls: dict[str, ProducerControls] | None = None
        check_options(
            owner,
            [(w.name, w.kind, w.outputs) for w in self.wells],
            self.bound_scales,
            self.floor_tolerance,
            self.target_tolerance,
            self.reach_sigmas,
        )

    def use_controls(self, controls: Sequence[ProducerControls]) -> None:
        """Set each producer's controls (from any source).

        Raises
        ------
        ValueError
            If a producer has none, or its arrays are not one value per report time.
        """
        found = {c.name: c for c in controls}
        for well in self.wells:
            if well.kind != "producer":
                continue
            control = found.get(well.name)
            if control is None:
                raise ValueError(f"{self.owner}: no history controls of producer {well.name}")
            steps = len(well.open)
            if control.liquid_target.shape != (steps,) or control.bhp_floor.shape != (steps,):
                raise ValueError(
                    f"{self.owner}: {well.name}'s controls must have one value per report "
                    f"time ({steps})"
                )
        self.controls = found

    def _controls(self) -> dict[str, ProducerControls]:
        if self.controls is None:
            raise ValueError(
                "correction = 'control_aware' needs the deck's history controls before the "
                "observations (check_simulator or use_history_settings)"
            )
        return self.controls

    # ------------------------------------------------------------------ the structure

    def bound_scale(self, well: WellSchedule, output: str) -> float:
        """Return ``c`` of a well's output: the injectors' WBHP may have its own (rev. 13)."""
        if (
            well.kind == "injector"
            and output == "WBHP"
            and self.bound_scale_wbhp_injector is not None
        ):
            return self.bound_scale_wbhp_injector
        return self.bound_scales[output]

    @staticmethod
    def drivers(well: WellSchedule, output: str) -> list[str]:
        """Return the outputs whose shifts act on ``output`` of ``well``, its own first.

        The oil rate follows the corrected water cut (revision 12): a producer's ``WOPR``
        is driven by its own shift and its ``WWCT``'s.
        """
        found = [output]
        if well.kind == "producer" and output == "WOPR" and "WWCT" in well.outputs:
            found.append("WWCT")
        return found

    @property
    def base_keys(self) -> list[tuple[str, str]]:
        """The ``(type, well)`` series of the base forecast ``g`` the transform reads."""
        return [(t, w.name) for w in self.wells for t in BASE_DATA[w.kind]]

    # ------------------------------------------------------------------ observations

    def check_reachable(self, observations: ObservationSet) -> None:
        """Refuse an observation no control-aware correction can reach (revision 12).

        The corrected water cut lies in ``[0, 1]``; a producer's oil rate in ``[0, T]`` with
        ``T`` its liquid target at the datum's report time (with ``report_dates``; else the
        well's largest target), its BHP at or above its floor; an injector's BHP at or
        above 0. Observed data carry noise, so an observation outside its bounds by at most
        ``reach_sigmas`` of its standard deviations is only counted in a warning (on the
        Brugge benchmark's noisy data 25 of 1400 lie outside, the farthest by 2.8).

        Raises
        ------
        ValueError
            If the controls were not set, or naming the first observation outside its
            bounds.
        """
        controls = self._controls()
        position = {date: t for t, date in enumerate(self.report_dates)}
        kinds = {w.name: w.kind for w in self.wells}
        outside = 0
        for key, value, variance in zip(
            observations.keys, observations.values, observations.variances, strict=True
        ):
            output, _, well = key.datatype.partition(":")
            if key.index is not None or well not in kinds:
                continue
            if kinds[well] == "injector":
                low, high = (0.0, math.inf) if output == "WBHP" else (-math.inf, math.inf)
            elif output == "WWCT":
                low, high = 0.0, 1.0
            elif output == "WOPR":
                targets = controls[well].liquid_target
                t = position.get(key.time[:10])
                low, high = 0.0, float(targets[t] if t is not None else targets.max())
            elif output == "WBHP":
                low, high = float(controls[well].bhp_floor.min()), math.inf
            else:
                continue
            beyond = max(low - float(value), float(value) - high, 0.0)
            if beyond == 0.0:
                continue
            if beyond > self.reach_sigmas * math.sqrt(float(variance)):
                raise ValueError(
                    f"correction = 'control_aware': the observation {key.datatype} at "
                    f"{key.time} is {float(value):g}, outside [{low:g}, {high:g}] by more "
                    f"than reach_sigmas = {self.reach_sigmas:g} of its standard deviations: "
                    "no corrected value can reach it"
                )
            outside += 1
        if outside:
            logger.warning(
                "%s control_aware: %d observation(s) lie outside their bounds within "
                "%g standard deviations (noise); no corrected value reaches them exactly",
                self.owner,
                outside,
                self.reach_sigmas,
            )

    # ------------------------------------------------------------------ the transforms

    def _state(
        self, well: WellSchedule, g: Mapping[str, NDArray[np.float64]]
    ) -> tuple[ProducerControls, NDArray[np.int8]]:
        """Return a producer's controls and its state at each report time, from ``g``."""
        control = self._controls()[well.name]
        state = classify_producer(
            g[f"WOPR:{well.name}"],
            g[f"WWCT:{well.name}"],
            g[f"WBHP:{well.name}"],
            control.liquid_target,
            control.bhp_floor,
            np.asarray(well.open, dtype=bool),
            floor_tolerance=self.floor_tolerance,
            target_tolerance=self.target_tolerance,
        )
        return control, state

    def residuals(
        self,
        g: Mapping[str, NDArray[np.float64]],
        shifts: Mapping[str, NDArray[np.float64]],
        label: str,
    ) -> dict[str, NDArray[np.float64]]:
        """Return each corrected output's ``y - g`` from the shifts ``r'`` (revision 12).

        Parameters
        ----------
        g
            The base forecast of :attr:`base_keys`, ``"<type>:<well>"`` to ``(n_steps,)``.
        shifts
            ``r'`` of each corrected output, ``(n_steps,)``; an output without one has
            ``r' = 0``.
        label
            The member's name, in the log.
        """
        result: dict[str, NDArray[np.float64]] = {}
        neither = 0
        for well in self.wells:
            steps = len(well.open)

            def shift(output: str, name: str = well.name, n: int = steps) -> NDArray[np.float64]:
                found = shifts.get(f"{output}:{name}")
                return np.zeros(n) if found is None else found

            if well.kind == "injector":
                g_bhp = g[f"WBHP:{well.name}"]
                result[f"WBHP:{well.name}"] = injector_bhp(g_bhp, shift("WBHP")) - g_bhp
                continue
            control, state = self._state(well, g)
            neither += int(np.count_nonzero(state == OTHER))
            base = (g[f"WOPR:{well.name}"], g[f"WWCT:{well.name}"], g[f"WBHP:{well.name}"])
            y = producer_outputs(
                state,
                base[0],
                base[1],
                base[2],
                control.liquid_target,
                control.bhp_floor,
                shift("WOPR"),
                shift("WWCT"),
                shift("WBHP"),
            )
            for output, y_k, g_k in zip(("WOPR", "WWCT", "WBHP"), y, base, strict=True):
                if output in well.outputs:
                    result[f"{output}:{well.name}"] = y_k - g_k
        if neither:
            # One line per member and forecast, not per well.
            logger.info(
                "%s control_aware: %s has %d producer row(s) neither at the BHP floor nor "
                "on the liquid target; their rates are left as simulated",
                self.owner,
                label,
                neither,
            )
        return result

    def shifts_reproducing(
        self,
        g: Mapping[str, NDArray[np.float64]],
        targets: Mapping[str, NDArray[np.float64]],
    ) -> dict[str, NDArray[np.float64]]:
        """Return the shifts ``r'`` with which :meth:`residuals` gives ``g + y - g = targets``.

        The inverse of the transforms per output and report time
        (:func:`~apex.algorithms.model_error.bounded.producer_shifts`,
        :func:`~apex.algorithms.model_error.bounded.injector_shift`), NaN where no shift
        reaches the target, none acts there, or no target is given.

        Parameters
        ----------
        g
            The base forecast, as :meth:`residuals`'.
        targets
            The values to reproduce, ``"<type>:<well>"`` to ``(n_steps,)``, NaN where none.
        """
        result: dict[str, NDArray[np.float64]] = {}
        for well in self.wells:
            steps = len(well.open)

            def given(output: str, name: str = well.name, n: int = steps) -> NDArray[np.float64]:
                found = targets.get(f"{output}:{name}")
                return np.full(n, np.nan) if found is None else found

            if well.kind == "injector":
                if "WBHP" in well.outputs:
                    result[f"WBHP:{well.name}"] = injector_shift(
                        g[f"WBHP:{well.name}"], given("WBHP")
                    )
                continue
            control, state = self._state(well, g)
            shifts = producer_shifts(
                state,
                g[f"WOPR:{well.name}"],
                g[f"WWCT:{well.name}"],
                g[f"WBHP:{well.name}"],
                control.liquid_target,
                control.bhp_floor,
                given("WOPR"),
                given("WWCT"),
                given("WBHP"),
            )
            for output, r_k in zip(("WOPR", "WWCT", "WBHP"), shifts, strict=True):
                if output in well.outputs:
                    result[f"{output}:{well.name}"] = r_k
        return result


def check_options(
    owner: str,
    well_specs: Sequence[tuple[str, str, Sequence[str]]],
    bound_scales: Mapping[str, float],
    floor_tolerance: float,
    target_tolerance: float,
    reach_sigmas: float,
) -> None:
    """Refuse the options the correction does not support.

    Called when a model is built, before its wells' layout is known.

    Raises
    ------
    ValueError
        Naming the option.
    """
    for name, kind, outputs in well_specs:
        extra = [o for o in outputs if o not in CONTROL_AWARE_DATA[kind]]
        if extra:
            raise ValueError(
                f"{owner}: correction = 'control_aware' corrects a {kind}'s "
                f"{', '.join(CONTROL_AWARE_DATA[kind])} only, not {name}'s {extra}"
            )
        if kind == "producer" and "WWCT" in outputs and "WOPR" not in outputs:
            # The oil rate follows the corrected water cut (the liquid rate is the
            # target): an uncorrected WOPR would break that identity.
            raise ValueError(
                f"{owner}: correction = 'control_aware' corrects {name}'s WOPR with its "
                "WWCT: give producer_data both, or neither"
            )
    for datatype, scale in bound_scales.items():
        # c <= MAX_BOUND_SCALE keeps e^{c z} far from overflow (e^20 ~ 5e8).
        if not (math.isfinite(scale) and 0 < scale <= MAX_BOUND_SCALE):
            raise ValueError(
                f"{owner}: bound_scale_{datatype.lower()} must be in (0, "
                f"{MAX_BOUND_SCALE:g}], got {scale}"
            )
    for name, tolerance in (
        ("floor_tolerance", floor_tolerance),
        ("target_tolerance", target_tolerance),
    ):
        if not (0 < tolerance < 1):
            raise ValueError(f"{owner}: {name} must be in (0, 1), got {tolerance}")
    if not (math.isfinite(reach_sigmas) and reach_sigmas >= 0):
        raise ValueError(f"{owner}: reach_sigmas must be >= 0, got {reach_sigmas}")
