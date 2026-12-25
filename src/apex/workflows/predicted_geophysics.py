"""Geophysical data from a field surrogate's predicted fields.

:class:`PredictedGeophysics` is the :class:`~apex.core.simulation.GeophysicalForwardModel`
the composition gives a surrogate simulator when a history match has ``[geophysics]`` and
its surrogate predicts state fields rather than the data themselves. It is the same
forward model a deck run's data come from (:class:`~apex.workflows.geophysics.GeophysicsModel`),
read through each member's :class:`~apex.simulation.predicted_case.PredictedCase`:

1. the member's petro-elastic parameters are set from its state
   (:meth:`GeophysicsModel.for_state`), as with a deck simulator;
2. its predicted fields, with the reference pack's grid, units, shared static arrays and
   (when exact) initial state, are read by :meth:`GeophysicsModel.forecast_reader`.

**Whose failure.** A refusal on a predicted case drops the member only when what is
refused is the member's own (the user's decision of 2026-12-22): its
petro-elastic parameters from its state (step 1), a static array declared from its state
(``static_from_state``: a porosity beyond the model's range), or a survey's refusal it
marks as the member's (:class:`~apex.core.errors.MemberRefusal`). That raises a
``MemberRefusal``, which the executors mark, and the run drops the member and reports
it. Everything else stops the run:

- a kernel's refusal (``GeophysicsModelError.quantity``) of a quantity the surrogate
  predicted (a pressure, saturation or density, the oil's reference density when it is
  the predicted ``OIL_DEN``, a CO₂ density, a thermal run's temperature), or of a mixed
  one (an elastic modulus, an evanescent wave, a velocity) when the member's predicted
  saturations are suspect (moved by more than
  :data:`~apex.simulation.predicted_case.SUSPECT_CHANGE` to reach the simplex), is the
  surrogate's, a :class:`~apex.core.errors.SurrogateFieldError`; so is a surrogate's stop
  found anywhere in a refusal's causes or contexts;
- a refusal of what every member reads alike (the pack's static arrays, its initial
  restart, the configuration's temperature tables and overburden pressure) is a
  ``ConfigError``, once, rather than every member dropped one by one. At a date the pack's
  initial restart gives (the refusal names its date: ``DatedRefusal``; surveys cache per
  date, so the date read last need not be it; where a refusal is dated twice, every date
  must be the pack's), a mixed refusal, or one naming no quantity,
  is the member's when the forward model reads values of its own (petro-elastic
  parameters, a static array from its state), as a deck run of it would fail, else
  every member's;
- the rest cannot be attributed (a mixed quantity while the saturations show no sign of
  an error, a refusal naming no quantity, a plugin's plain ``SimulationError``) and stops
  the run as unclear (``SurrogateFieldError``): a member is never dropped for what may be
  the surrogate's error. Whether a predicted value lies outside the range the surrogate
  was trained on cannot be told here (the model's domain bounds its inputs, not its
  fields), so that half of the rule waits for a field range in the domain.

Each stop says what was refused, why the run stops and what can be done
(:data:`~apex.simulation.predicted_case.SURROGATE_STOP_REMEDIES`). A transient error is
retried, and ``ConfigError`` refusals every member would share propagate.

**Projection statistics.** Each member whose saturations move by more than round-off is
recorded as the event ``surrogate_saturations_projected`` (cells, largest change, by
date), INFO, or a warning when suspect, which the run's ``events.jsonl`` receives from
the serial executor (a history match's default for its surrogate). Process workers have
no log handler, so there only the stops carry their counts.

Shapes: fields ``(n_x * n_y * n_z, n_times)`` in Eclipse (F) order.
"""

import logging
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from apex.algorithms.geophysics import GeophysicsModelError
from apex.core.errors import (
    ConfigError,
    DatedRefusal,
    MemberRefusal,
    SimulationError,
    SurrogateFieldError,
    TransientSimulationError,
)
from apex.core.geophysics import SurveyContext
from apex.domain.case_state import ReferencePack
from apex.domain.observations import DataKey
from apex.simulation.predicted_case import (
    DENSITY_NAMES,
    SATURATION_NAMES,
    SURROGATE_STOP_REMEDIES,
    PredictedCase,
    member_name,
)
from apex.workflows.geophysics import (
    CellPressure,
    GeophysicsModel,
    LithostaticPressure,
)

__all__ = ["PredictedGeophysics", "predicted_quantity"]

logger = logging.getLogger(__name__)

#: Refused quantities that come from the pack or the member's state alone. (The oil's
#: reference density is not one: a configured one is refused at set-up, so at run time it
#: is the predicted OIL_DEN.)
_STATIC_QUANTITIES = frozenset({"porosity", "clay volume", "overburden pressure"})


def predicted_quantity(quantity: str, thermal: bool) -> bool | None:
    """Return whether a kernel's refused ``quantity`` is a predicted one.

    ``True``: the surrogate predicts it (pressure, saturations, densities, a CO₂ density,
    the gas bulk modulus, a thermal run's temperature); ``False``: the member's state or
    the pack gives it (a temperature from the deck's tables, unless ``thermal``); ``None``:
    it mixes both (a dry modulus: the porosity and the effective pressure; the gas bulk
    modulus outside a thermal run: the deck's temperature and the predicted pressure): the
    surrogate's when ``PredictedCase.suspect``, else unclear. Either way the run stops. A
    ``False`` quantity is the member's own (dropped) only when its array comes from the
    member's state; else every member's (the run stops once).
    """
    q = quantity.lower()
    if q in _STATIC_QUANTITIES:
        return False
    if q.endswith(" saturation") or q == "saturation sum" or q.endswith(" density"):
        return True
    if q.startswith(("pressure", "gas pseudo-reduced pressure")):
        return True
    if q.startswith("gas bulk modulus"):
        # A function of the temperature and the predicted pressure: the surrogate's in a
        # thermal run (both predicted); outside it the temperature is the deck's, so mixed.
        return True if thermal else None
    if "temperature" in q:
        return thermal
    return None


def _kernel_error(error: BaseException) -> GeophysicsModelError | None:
    """Return the kernel's refusal behind a forward model's ``SimulationError``, if any."""
    return next((e for e in _chain(error) if isinstance(e, GeophysicsModelError)), None)


#: How far a member's constant input may be from the build's, relative to each value.
_SAME = 1e-6


def is_constant_value(values: NDArray[np.float64], known: NDArray[np.float64]) -> bool:
    """Whether ``values``, ``(n,)`` or ``(n, members)``, are a build's constant ``(n,)``.

    To single precision, value by value: round-off passes, a small value beside a large one
    is held too.
    """
    if values.shape[:1] != known.shape:
        return False
    expected = known if values.ndim == 1 else known[:, None]
    return bool(np.all(np.abs(values - expected) <= _SAME * np.abs(expected)))


@dataclass(frozen=True, eq=False)
class PredictedGeophysics:
    """``[geophysics]`` over a field surrogate's predicted fields (see the module).

    Parameters
    ----------
    model
        The forward model of ``[geophysics]``, as the deck path builds it.
    pack
        The deck runs' reference pack.
    static_from_state
        ``{static array: state variable}``: the static arrays that are each member's own
        (e.g. ``{"PORO": "poro"}``); the others must be the pack's shared ones.
    limits_setting
        The surrogate's option that holds its saturations within 0 to 1, for a stop's message
        (``predicted_case.limits_advice``): ``""``: on already; ``None``: it has none.

    Raises
    ------
    ConfigError
        If the pack's phases are refused by the petro-elastic model.
    """

    model: GeophysicsModel
    pack: ReferencePack
    static_from_state: Mapping[str, str] = field(default_factory=dict)
    limits_setting: str | None = None

    def __post_init__(self) -> None:
        """Check the pack's phases against the petro-elastic model, before any member."""
        self.model.check_phases(self.pack.phases)
        object.__setattr__(self, "static_from_state", {
            name.upper(): variable for name, variable in self.static_from_state.items()
        })  # fmt: skip

    def owns(self, key: DataKey) -> bool:
        """Return whether ``key`` is one of ``[geophysics]``' fields."""
        return self.model.owns(key)

    def state_variables(self) -> tuple[str, ...]:
        """Return the petro-elastic model's uncertain parameters' state variables."""
        return self.model.state_variables

    def field_times(self, keys: Sequence[DataKey]) -> tuple[str, ...]:
        """Return the ISO dates whose predicted fields ``keys`` need.

        Each vintage and baseline; the pack's start is left out when the pack gives every
        member's exact initial state.

        Raises
        ------
        ConfigError
            If a key's time is not one of its survey's vintages.
        """
        exact = self.pack.start if self.pack.initial_equal else None
        dates = (d.isoformat() for d in self.model.dates_needed(keys))
        return tuple(d for d in dates if d != exact)

    def field_names(self, keys: Sequence[DataKey], predicted: Collection[str]) -> tuple[str, ...]:
        """Return the predicted fields ``keys`` need, as the surrogate names them.

        The restart arrays of the surveys giving ``keys`` (``DEN`` is each phase's
        density); the pressure and saturations (and a thermal run's ``TEMP``) only when one
        of them reads the flow state (``Survey.reads_flow_state``, densities). One phase's
        saturation may be left out, as a deck's restart may (1 minus the others).

        Raises
        ------
        ConfigError
            If the surrogate does not predict a field the data need, or the pack's initial
            restart, when it serves the start, lacks one.
        """
        if not keys:
            return ()
        self._refuse_regions(keys)
        required, optional, named = self._fields_read(keys, predicted)
        lacking = self._initial_lacks(keys, required, optional, named)
        if lacking:
            raise ConfigError(
                f"[geophysics] reads {', '.join(lacking)} at {self.pack.start}, which the "
                "reference pack's initial restart lacks (its deck runs differed in them, or "
                "their first restart does not write them), and the surrogate does not predict "
                f"the state at that date: rebuild it with {self.pack.start} among its "
                "field_times"
            )
        wanted = dict.fromkeys(n for n in (*required, *optional) if n in named)
        return tuple(named[n] for n in wanted)

    def with_initial_for(
        self, keys: Sequence[DataKey], predicted: Collection[str], times: Collection[str]
    ) -> "PredictedGeophysics":
        """Return the forward model whose start is predicted when the pack's cannot serve.

        The pack's initial restart gives every member's exact start only for the arrays its
        runs shared. When ``keys`` read another there (the pore volume of a case that
        estimates the porosity, say) and the surrogate predicts its fields at the start
        (among ``times``), the whole initial state is the predicted one.

        Raises
        ------
        ConfigError
            If the surrogate does not predict a field the data need.
        """
        if not keys or self.pack.start not in times:
            return self
        lacking = self._initial_lacks(keys, *self._fields_read(keys, predicted))
        if not lacking:
            return self
        logger.info(
            "[geophysics]: the state at %s is the surrogate's prediction: the deck runs share no "
            "%s there", self.pack.start, ", ".join(lacking),
        )  # fmt: skip
        return replace(self, pack=replace(self.pack, initial_equal=False))

    def _initial_lacks(
        self,
        keys: Sequence[DataKey],
        required: Sequence[str],
        optional: Sequence[str],
        named: Mapping[str, str],
    ) -> list[str]:
        """Return the arrays ``keys`` read at the pack's start that its restart lacks."""
        dates = {d.isoformat() for d in self.model.dates_needed(keys)}
        if not self.pack.initial_equal or self.pack.start not in dates:
            return []
        read = {*required, *(o for o in optional if o in named)}
        return sorted(n for n in read if n not in self.pack.initial)

    def _fields_read(
        self, keys: Sequence[DataKey], predicted: Collection[str]
    ) -> tuple[list[str], list[str], dict[str, str]]:
        """Return the arrays ``keys`` require, may read, and the predicted ones' names.

        Raises
        ------
        ConfigError
            If the surrogate does not predict one they require.
        """
        named = {str(n).upper(): str(n) for n in predicted}
        phases = self.pack.phases
        saturations = [SATURATION_NAMES[p] for p in phases]
        # Only the surveys giving these keys: each says whether it reads the flow state
        # (a plugin's that does not say is taken to) and which restart arrays it reads.
        # Which survey reads the petro-elastic model is not declared, so its densities
        # count wherever a survey reads the flow state.
        surveys = self.model.surveys_for(keys)
        context = SurveyContext()
        mnemonics = {m.upper() for s in surveys for m in s.state_fields(context)}
        flow = any(getattr(s, "reads_flow_state", True) for s in surveys)
        pem = self.model.pem
        if flow and pem is not None and pem.requires_densities:
            mnemonics.add("DEN")
        flow = flow or "DEN" in mnemonics
        required: list[str] = []
        optional: list[str] = []
        if flow:
            # The pressure and saturations are read, so checked; otherwise they are
            # neither asked of the surrogate nor checked, as no forecast reads them.
            required.append("PRESSURE")
            unsaturated = [s for s in saturations if s not in named]
            if len(unsaturated) > 1:
                raise ConfigError(
                    f"[geophysics] reads the saturations of {', '.join(phases)}, and the "
                    f"surrogate predicts no {', '.join(unsaturated)} (at most one phase's may "
                    "be left out: it is 1 minus the others)"
                )
            optional += saturations
            temperature = self.model.temperature
            if temperature is not None and temperature.thermal:
                required.append("TEMP")
        if "DEN" in mnemonics:
            required += [DENSITY_NAMES[p] for p in phases]
        required += sorted(m for m in mnemonics if m != "DEN")
        missing = sorted({n for n in required if n not in named})
        if missing:
            raise ConfigError(
                f"[geophysics] reads {', '.join(missing)}, which the surrogate does not predict "
                f"(it predicts {', '.join(sorted(named)) or 'no fields'})"
            )
        return required, optional, named

    def _reads_elastic(self, keys: Sequence[DataKey]) -> bool:
        """Whether the forecast of ``keys`` may read the elastic properties.

        Only with a petro-elastic model and an overburden pressure, by a survey that reads the
        flow state and declares it may (the optional ``reads_elastic_properties``,
        ``SurveyBase``'s True; gravity and displacement say False).
        """
        model = self.model
        if model.pem is None or model.overburden is None:
            return False
        return any(
            getattr(s, "reads_flow_state", True) and getattr(s, "reads_elastic_properties", True)
            for s in model.surveys_for(keys)
        )

    def static_names(self, keys: Sequence[DataKey]) -> tuple[str, ...]:
        """Return the static (INIT) arrays the forecast of ``keys`` reads, in name order.

        Those the surveys giving ``keys`` declare (``Survey.static_fields``), and, when the
        forecast may read the elastic properties (:meth:`_reads_elastic`): ``PORO``,
        ``DEPTH`` for a lithostatic overburden or the deck's temperature tables, and
        ``EQLNUM`` with more than one table.
        """
        if not keys:
            return ()
        context = SurveyContext()
        names = {
            str(n).upper() for s in self.model.surveys_for(keys) for n in s.static_fields(context)
        }
        if self._reads_elastic(keys):
            names.add("PORO")
            if isinstance(self.model.overburden, LithostaticPressure):
                names.add("DEPTH")
            tables = self._temperature_tables()
            if tables:
                names.add("DEPTH")
                if tables > 1:
                    names.add("EQLNUM")
        return tuple(sorted(names))

    def check_case(self, keys: Sequence[DataKey]) -> None:
        """Refuse, before any member, what every predicted case of ``keys`` would lack.

        The static arrays the forecast reads (:meth:`static_names`) that are neither the
        member's own (``static_from_state``) nor the pack's shared ones; a survey running
        a program in the member's folder (a predicted case has none); a pack grid other
        than ``[geophysics] grid_file``'s, or with active cells an overburden file read has
        no pressure for; and an oil-gas pack with a CO₂ petro-elastic model whose oil may be
        brine. At a run they are refused by the predicted case
        and the forward model (``forecast_reader``) as they are met.

        Raises
        ------
        ConfigError
            Naming what is refused.
        """
        self.model.refuse_work_dir()
        pack = Path("the reference pack")
        self.model.check_reference_grid(self.pack.grid, pack)
        if not keys:
            return
        self.model.refuse_unknown_brine(self.pack.phases, pack)
        overburden = self.model.overburden
        if isinstance(overburden, CellPressure) and self._reads_elastic(keys):
            try:
                overburden.check_grid(self.pack.grid, pack)
            except SimulationError as error:
                raise ConfigError(f"[geophysics] overburden_pressure: {error}") from error
        self._refuse_regions(keys)
        available = set(self.pack.statics) | set(self.static_from_state)
        missing = [n for n in self.static_names(keys) if n not in available]
        if missing:
            raise ConfigError(
                f"[geophysics] reads the static array(s) {', '.join(missing)}, which the "
                "reference pack does not hold: they differed between the surrogate's deck runs, "
                "or the deck's INIT lacks them. When the deck takes one unchanged from a state "
                "variable, say which in [geophysics] static_from_state, e.g. "
                f'{{ {missing[0]} = "{missing[0].lower()}" }}'
            )

    def _temperature_tables(self) -> int:
        """Return the deck's temperature tables the forecast reads (0: none, or thermal)."""
        temperature = self.model.temperature
        if temperature is None or temperature.tables is None:
            return 0
        return len(temperature.tables)

    def _refuse_regions(self, keys: Sequence[DataKey]) -> None:
        """Refuse the deck's temperature tables by region without the regions.

        A deck run's INIT always has ``EQLNUM`` (OPM writes it, all 1 when defaulted), so
        a case without it is region 1 there (``CellTemperature.cells``). A pack lacks it
        when it differed between the runs or was not stored: region 1 would then be a
        guess, and with several tables a wrong temperature. (An ``EQLNUM`` a survey declares
        is :meth:`check_case`'s.)

        Raises
        ------
        ConfigError
            If the forecast may read the elastic properties with more than one temperature
            table, and ``EQLNUM`` is neither the pack's nor the member's own.
        """
        tables = self._temperature_tables()
        if tables <= 1 or not self._reads_elastic(keys):
            return
        if "EQLNUM" in self.pack.statics or "EQLNUM" in self.static_from_state:
            return
        raise ConfigError(
            f"[geophysics] pem temperature = 'deck': the deck has {tables} temperature "
            "tables (RTEMPVD/TEMPVD by EQLNUM), and the reference pack has no EQLNUM (it "
            "differed between the deck runs, or was not stored), so each cell's table "
            "cannot be told: the pack must hold EQLNUM, equal in every training run, or a "
            "state variable give it ([geophysics] static_from_state)"
        )

    def _hold_constant(self, member_id: int, state: Mapping[str, ArrayLike]) -> None:
        """Refuse a member whose value of an input the build never varied is another, or absent.

        The surrogate and the pack know that value only. Compared to single precision, so
        that an update that leaves a constant as it is up to round-off passes.
        """
        for name, known in self.pack.constant_inputs.items():
            if name not in state:
                raise SurrogateFieldError(
                    f"{member_name(member_id)}: it is given no {name}, which every deck run of "
                    "the surrogate had with one value.\nWhy the run stops: its own deck may "
                    "have another value, which the surrogate's fields and the reference pack's "
                    "arrays would not follow. What you can do: give the state this variable "
                    "with the build's value.",
                    (member_id,),
                )
            values = np.asarray(state[name], dtype=np.float64).ravel()
            if is_constant_value(values, known):
                continue
            raise SurrogateFieldError(
                f"{member_name(member_id)}: its {name} is not the one value every deck run of "
                "the surrogate had.\nWhy the run stops: the surrogate never saw another "
                f"value, so its fields and the reference pack's arrays would ignore {name}, and "
                "the [geophysics] data computed from them would be wrong without a sign of it. "
                f"What you can do: build the surrogate again on a case that varies {name}, or "
                "give it the same value for every member here, as in the build.",
                (member_id,),
            )

    def forecast(
        self,
        member_id: int,
        state: Mapping[str, ArrayLike],
        fields: Mapping[str, NDArray[np.float64]],
        times: Sequence[str],
        keys: Sequence[DataKey],
    ) -> NDArray[np.float64]:
        """Return the values at ``keys`` for one member from its predicted fields.

        Raises
        ------
        SurrogateFieldError
            If the forward model refuses what the surrogate predicted, gives a value that is
            not finite, or refuses what cannot be attributed: the run stops (module). Or
            the member has another value (or none) of an input than every run of the build had
            (the pack's ``constant_inputs``).
        MemberRefusal
            If the member's own inputs are refused (its petro-elastic parameters, a static
            array from its state, a survey's own MemberRefusal), as a deck run of the member
            would be: the member is dropped.
        TransientSimulationError
            If reading failed for a reason that may not recur: retried by the executor.
        ConfigError
            If what every member would lack is missing, or what every member reads alike
            (the pack's arrays, the configuration) is refused: the run stops once.
        """
        self._hold_constant(int(member_id), state)
        try:
            model = self.model.for_state(state)
        except TransientSimulationError:
            raise
        except SimulationError as error:
            raise MemberRefusal(_naming(member_name(int(member_id)), error)) from error
        case = PredictedCase(
            self.pack, fields, times, state=state, static_from_state=self.static_from_state,
            member_id=member_id, limits_setting=self.limits_setting,
        )  # fmt: skip
        who = member_name(int(member_id))
        try:
            values = model.forecast_reader(case, keys)
        except TransientSimulationError:
            raise
        except SimulationError as error:
            found = _surrogate_error(error)
            if found is not None:
                # The surrogate's own stop, wrapped by a survey: it stays the run's stop.
                raise found from None  # its own causes kept; no cycle with ``error``
            whose = self._whose(error, case)
            if whose == "member":
                if isinstance(error, MemberRefusal):
                    raise
                raise MemberRefusal(_naming(who, error)) from error
            if whose == "shared":
                raise ConfigError(
                    f"{who}: [geophysics] refuses what every member reads alike, from the "
                    f"reference pack or the configuration ({error}).\nWhy the run stops: no "
                    "member's own value is at fault, so every member would be refused the "
                    "same; it stops at its last checkpoint rather than drop them one by one. "
                    "What you can do: check the [geophysics] options (the petro-elastic "
                    "model's range, the overburden pressure, the temperature tables) against "
                    "the case, or the reference pack's arrays, and start a new run."
                ) from error
            if whose == "surrogate":
                raise SurrogateFieldError(
                    f"{who}: [geophysics] refuses the surrogate's predicted state ({error}).\n"
                    "Why the run stops: the refused value is one the surrogate predicted, so "
                    "it is the surrogate's error, not the member's physics; dropping the "
                    "member for it would bias the ensemble. " + SURROGATE_STOP_REMEDIES,
                    (int(member_id),),
                ) from error
            raise SurrogateFieldError(
                f"{who}: [geophysics] refuses the member's predicted case ({error}), and it "
                "cannot be told whether the member's own inputs or the surrogate's "
                "prediction are at fault.\nWhy the run stops: the refusal "
                + (
                    "depends on both (e.g. an elastic modulus of the rock and the predicted "
                    "pressure)"
                    if _kernel_error(error) is not None
                    else "names no quantity this check knows (a survey's own error)"
                )
                + (
                    "; the predicted saturations had to be moved to add up to 1, a sign of "
                    "the surrogate's error"
                    if case.suspect
                    else ", and the predicted saturations show no sign of an error"
                )
                + "; a member is never dropped for what may be the surrogate's error. "
                + SURROGATE_STOP_REMEDIES
                + " A survey plugin whose refusal is the member's own raises MemberRefusal.",
                (int(member_id),),
            ) from error
        finally:
            _record_projection(case)
        if not np.isfinite(values).all():
            bad = sorted({keys[int(i)].datatype for i in np.flatnonzero(~np.isfinite(values))})
            raise SurrogateFieldError(
                f"{member_name(int(member_id))}: [geophysics] gives {', '.join(bad)} a value "
                "that is not finite from the surrogate's predicted state.\nWhy the run stops: "
                "the predicted state passed every check, so whose error it is cannot be told; "
                "a member is never dropped for what may be the surrogate's error. "
                + SURROGATE_STOP_REMEDIES,
                (int(member_id),),
            )
        return values

    def _whose(
        self, error: SimulationError, case: PredictedCase
    ) -> Literal["surrogate", "member", "shared", "unclear"]:
        """Whose failure a forward model's refusal on a predicted case is (module).

        ``"member"`` (dropped) only for what is the member's own: its state (a static array
        declared from it, ``static_from_state``), or a refusal a check marks as the
        member's (:class:`~apex.core.errors.MemberRefusal`); ``"shared"`` for what every
        member reads alike (the pack's static arrays or initial restart, the
        configuration); ``"surrogate"`` for a predicted quantity, or a mixed one with
        suspect saturations; else ``"unclear"``, the default: an unattributable refusal
        stops the run.
        """
        if _chain_has(error, MemberRefusal):
            # A survey's own word that the refusal is its member's (the Survey protocol),
            # whatever kernel refusal lies behind it.
            return "member"
        cause = _kernel_error(error)
        if cause is None:
            return "unclear"
        # The date refused, not the date read last: surveys cache per date, so a refusal
        # at a predicted vintage may follow a read of the pack's initial restart.
        # Only the pack's when every date named is: a vintage's refusal raised again dated
        # at its baseline still involves the prediction.
        dates = [e.date for e in _chain(error) if isinstance(e, DatedRefusal)]
        from_pack = bool(dates) and all(case.from_pack(d) is True for d in dates)
        temperature = self.model.temperature
        found = (
            None
            if cause.quantity is None
            else predicted_quantity(cause.quantity, bool(temperature and temperature.thermal))
        )
        if found is False:
            return "member" if self._own(cause.quantity or "") else "shared"
        if from_pack:
            # Nothing predicted at this date. A predicted quantity is the pack's (every
            # member's); a mixed one, or one named by no quantity, also involves the
            # member's own values when it has any (its petro-elastic parameters, a static
            # array from its state): a deck run of the member would fail the same, so it is
            # the member's (if every member is refused, min_success_fraction stops the run).
            if found is None and self._member_dependent():
                return "member"
            return "shared"
        if found is True:
            # Dates of both kinds: the value refused may be the pack's or a predicted one.
            mixed = any(case.from_pack(d) is True for d in dates)
            return "unclear" if mixed else "surrogate"
        return "surrogate" if case.suspect else "unclear"

    def _member_dependent(self) -> bool:
        """Whether the forward model reads anything of the member's own (module)."""
        return bool(self.model.parameters) or bool(self.static_from_state)

    def _own(self, quantity: str) -> bool:
        """Whether a static quantity refused is the member's own (from its state)."""
        q = quantity.lower()
        own = {name.upper() for name in self.static_from_state}
        if q in {"porosity", "clay volume"}:
            # The clay volume is the soft-sand model's intercept minus slope times porosity.
            # No built-in uncertain option moves either's range; a plugin's that does names
            # another quantity (PetroElasticModel.uncertain_options), so this stays exact.
            return "PORO" in own
        if "temperature" in q:
            # The deck's tables over the member's depths or regions.
            return bool({"DEPTH", "EQLNUM"} & own)
        # The overburden pressure (a file, or a gradient) and anything else: every member's.
        return False


def _chain(error: BaseException) -> list[BaseException]:
    """Return an error and its causes and contexts, each once."""
    seen: list[BaseException] = []
    todo: list[BaseException] = [error]
    while todo:
        found = todo.pop(0)
        if any(found is e for e in seen):
            continue
        seen.append(found)
        # A context suppressed by ``raise ... from None`` is not the error's cause.
        context = None if found.__suppress_context__ else found.__context__
        todo += [e for e in (found.__cause__, context) if e is not None]
    return seen


def _chain_has(error: BaseException, kind: type[BaseException]) -> bool:
    return any(isinstance(e, kind) for e in _chain(error))


def _surrogate_error(error: BaseException) -> SurrogateFieldError | None:
    """Return a surrogate's own stop anywhere in an error's causes or contexts."""
    return next((e for e in _chain(error) if isinstance(e, SurrogateFieldError)), None)


def _naming(who: str, error: SimulationError) -> str:
    """Return the error's message, naming the member once."""
    message = str(error)
    return message if message.startswith(f"{who}:") else f"{who}: {message}"


def _record_projection(case: PredictedCase) -> None:
    """Record a member's projected saturations as an event (module)."""
    if not case.projected_cells:
        return
    largest = case.largest_change
    (logger.warning if case.suspect else logger.info)(
        "the surrogate's saturations were projected onto the simplex",
        extra={"event": "surrogate_saturations_projected", "member_id": case.member_id,
               "cells": case.projected_cells, "largest_change": largest,
               "dates": {d.isoformat(): [p.cells, p.largest]
                         for d, p in sorted(case.projections.items()) if p.cells}},
    )  # fmt: skip
