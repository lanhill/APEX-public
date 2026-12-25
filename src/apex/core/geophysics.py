"""Geophysical surveys: the interface every kind of ``[[geophysics.data]]`` implements.

A survey turns one simulated case's state at its vintages into field data. Core's
own kinds are ``avo``, ``gravity`` and ``seafloor_displacement``
(:mod:`apex.workflows.geophysics`); other packages register theirs in
:data:`geophysical_surveys` (the entry-point group ``apex.geophysical_surveys``), and a
configuration names one by ``[[geophysics.data]] kind``.

A survey reads the case only through a :class:`SurveyView`: the grid, the static arrays,
the restart arrays, and the quantities several surveys share (the fluid mass, the pore
volume, the pressure and the petro-elastic model's elastic properties), each computed once
per case. The forward model (:class:`~apex.workflows.geophysics.GeophysicsModel`) gives
the view and gathers the surveys' rows into the observed keys.

Registered factories are called as ``factory(datum=..., context=..., **options)``:
``datum`` is the configuration's entry, ``context`` what the composition built for it (the
configured grid, the datum's plugins; see the forward model's module), and ``options`` the
entry's own options table for a kind whose options core's configuration does not type
(declared by the factory's signature).

A registered kind's options follow the rules of every plugin's: each option that can hold a
string declares what it names (``core.options``). Its files are resolved against the
configuration's folder, listed among the run's inputs and confined by a ``[policy]`` by
those declarations; a nested table's keys are declared with :func:`~apex.core.options.mapping`
(an undeclared option is resolved only when its name ends in ``_file``, ``_dir`` or
``_path``, and is refused under a ``[policy]``).
"""

import datetime as dt
from collections.abc import Callable, Hashable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from apex.core.errors import ConfigError
from apex.core.registry import Registry
from apex.domain.case_state import CornerGrid, UnitSystem

__all__ = [
    "Positions",
    "Survey",
    "SurveyBase",
    "SurveyContext",
    "SurveyParameter",
    "SurveyView",
    "geophysical_surveys",
]

type Array = NDArray[np.float64]
#: Where a field's values sit, for maps of them: ``("columns", (n, 2))`` traced columns
#: ``(i, j)``, 0-based, or ``("stations", (n, 2))`` the stations' ``(x, y)`` (m).
type Positions = tuple[Literal["columns", "stations"], NDArray[np.float64]]


@dataclass(frozen=True)
class SurveyContext:
    """What a survey may need to say which arrays it reads, before any case is opened.

    Attributes
    ----------
    phases
        The deck's phases (``"oil"``, ``"water"``, ``"gas"``), or ``None`` when not known
        (a templated deck).
    units
        The deck's unit system, or ``None`` when not known.
    options
        Settings of the forward model a survey may consult (none for core's kinds).
    """

    phases: tuple[str, ...] | None = None
    units: UnitSystem | None = None
    options: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class SurveyParameter:
    """An option of a survey that a state variable sets (generalises ``PemParameter``).

    Attributes
    ----------
    survey
        The survey's datatype (or the shared model's name, e.g. ``pem``) whose option it is.
    option
        The option, e.g. ``patchiness``.
    state
        The state variable (one value) the methods update with the reservoir model.
    transform
        ``"logit"`` (the option is ``1 / (1 + e^-x)``), ``"log"`` (``e^x``) or ``"none"``.
    value
        The option's value for a member without the variable (the truth); ``None``: such a
        member is refused.
    """

    survey: str
    option: str
    state: str
    transform: str = "none"
    value: float | None = None


@runtime_checkable
class SurveyView(Protocol):
    """Read-only access to one simulated case, for the surveys (one per member's forecast).

    Every quantity is computed at most once per view and date, so surveys that share one
    (AVO angles and vintages sharing a date's elastic properties, a fixed baseline shared
    by every vintage) read the case once. Cell arrays are over the case's active cells.
    """

    @property
    def case(self) -> Path:
        """The case (for messages)."""

    @property
    def grid(self) -> CornerGrid:
        """The case's corner-point grid (SI)."""

    @property
    def phases(self) -> tuple[str, ...]:
        """The deck's phases, in the order oil, water, gas."""

    @property
    def units(self) -> UnitSystem:
        """The deck's unit system."""

    def static(self, name: str) -> Array:
        """Return a static (INIT) array over the active cells, as written (deck units)."""

    def state(self, date: dt.date, names: tuple[str, ...]) -> dict[str, Array]:
        """Return the restart arrays ``names`` at ``date`` that the case wrote, as written.

        Each in its simulator's unit (:meth:`unit`); a name the restart lacks is left out,
        for the survey to tell its cause.
        """

    def unit(self, name: str) -> str | None:
        """Return an array's unit as its reader states it (``None``: not stated)."""

    def flow_state(
        self, date: dt.date, densities: bool
    ) -> tuple[Array, dict[str, Array], dict[str, Array]]:
        """Return the pressure (Pa), the saturations and densities (kg/m³) by phase."""

    def pore_volume(self, date: dt.date) -> Array:
        """Return each active cell's pore volume at reservoir conditions (m³)."""

    def fluid_mass(self, date: dt.date) -> Array:
        """Return each active cell's fluid mass (kg)."""

    def pressure(self, date: dt.date) -> Array:
        """Return each active cell's pressure (Pa)."""

    def elastic(self, date: dt.date) -> tuple[Array, Array, Array]:
        """Return Vp, Vs (m/s) and density (kg/m³) on the grid ``(n_x, n_y, n_z)``.

        From the forward model's petro-elastic model; inactive cells' values are not
        meaningful.
        """

    def memo[T](self, key: Hashable, compute: Callable[[], T]) -> T:
        """Return ``compute()``, computed once per view for ``key`` (a survey's own cache)."""


@runtime_checkable
class Survey(Protocol):
    """One ``[[geophysics.data]]`` entry: its fields and how a case gives their values.

    Attributes
    ----------
    datatype
        The entry's datatype (its fields are :meth:`datatypes`).
    vintages
        The survey dates; each field has a value set at every one.
    parameters
        Reserved, not yet honoured: options of the survey that state variables set. The
        forward model does not read them yet (core's kinds have none; the petro-elastic
        model's are ``[geophysics] pem``'s).
    needs_work_dir
        Whether :meth:`values` runs an external program in the case's folder. Such a survey
        is refused where no member folder exists (``forecast_reader``).
    reference_cells
        What of the configured grid every member must share: its active ``"columns"``
        (traces) or its active ``"cells"``.

    A survey may also say whether :meth:`values` reads the flow state (the pressure and
    saturations, through :meth:`SurveyView.flow_state`, ``pressure``, ``fluid_mass`` or
    ``elastic``): the optional property ``reads_flow_state`` (:class:`SurveyBase`'s says
    yes). It is not a member of this protocol, so a survey that does not subclass
    :class:`SurveyBase` stays one; without it, a survey is taken to read the flow state. A
    case predicted from a surrogate's fields must give it when read.
    Likewise the optional ``reads_elastic_properties`` (:class:`SurveyBase`'s yes; gravity's
    and displacement's no) says whether it may read the petro-elastic properties (porosity,
    depth, regions), which such a case must then give.

    **Refusals on a surrogate's predicted case.** Where the data come from a field
    surrogate's predictions, a member is dropped only when the refusal is its own: raise
    :class:`~apex.core.errors.MemberRefusal` (a ``SimulationError``) when what :meth:`values`
    refuses is the member's own input, as a deck run of it would be. Any other
    ``SimulationError`` that names no petro-elastic quantity cannot be attributed, and stops
    such a run: a member is never dropped for what may be the surrogate's error. Raise a
    refusal of one date's state as :class:`~apex.core.errors.DatedRefusal` (from the
    kernel's ``GeophysicsModelError``), so that one at a date the reference pack gives can
    be told from one at a predicted date; an undated one is taken as at a predicted date.
    A refusal dated again on its way (one ``DatedRefusal`` caused by another) counts as the
    pack's only when every date named is one the pack gives.
    """

    @property
    def datatype(self) -> str:
        """The entry's datatype."""

    @property
    def vintages(self) -> tuple[dt.date, ...]:
        """The survey dates."""

    @property
    def parameters(self) -> tuple[SurveyParameter, ...]:
        """Options of the survey that state variables set."""

    @property
    def needs_work_dir(self) -> bool:
        """Whether the survey runs an external program in the case's folder."""

    @property
    def reference_cells(self) -> Literal["columns", "cells"]:
        """What of the configured grid every member must share."""

    @property
    def field_size(self) -> int:
        """The number of values of one field at one vintage."""

    @property
    def extent(self) -> str:
        """What a field's values run over, for messages (``"12 traces"``)."""

    def datatypes(self) -> dict[str, int]:
        """Return each field datatype and its row in :meth:`values`."""

    def state_fields(self, context: SurveyContext) -> frozenset[str]:
        """Return the restart arrays (RPTRST mnemonics) the survey needs written.

        Beyond the pressure and saturations every restart holds, and beyond what the view's
        :meth:`SurveyView.elastic` reads (the petro-elastic model's own).
        """

    def static_fields(self, context: SurveyContext) -> frozenset[str]:
        """Return the static (INIT) arrays the survey reads itself.

        A history match whose data are computed from a field surrogate's predicted fields
        refuses, before any member, one neither the reference pack holds nor the member's
        state gives (``PredictedGeophysics.check_case``); a deck run's
        INIT is not checked for them.
        """

    def times_needed(self, vintage: dt.date) -> tuple[dt.date, ...]:
        """Return the dates whose state the values at ``vintage`` read (it, its baseline)."""

    def values(self, view: SurveyView, date: dt.date) -> Array:
        """Return the fields at the vintage ``date``, ``(len(datatypes()), field_size)``.

        The forward model refuses another shape.
        """

    def positions(self) -> Positions | None:
        """Return where the values sit, for maps; ``None`` for no map (whole traces)."""

    def column_steps(self) -> tuple[int, int]:
        """Return the spacing ``(step_x, step_y)`` of the columns the values sit on."""

    def wavelet_layout(self, datatype: str) -> tuple[tuple[int, ...], NDArray[np.bool_]]:
        """Return the grid and mask a wavelet transform of the field ``datatype`` takes.

        Raises
        ------
        ConfigError
            If the values lie on no grid.
        """

    def warnings(self) -> list[str]:
        """Return what may degrade the data without making them wrong (for the plan)."""

    def task_bytes(self) -> int:
        """Return the bytes the survey carries to every member's task (its kernels)."""


class SurveyBase:
    """Defaults of a :class:`Survey`'s optional members (a survey may inherit them)."""

    @property
    def parameters(self) -> tuple[SurveyParameter, ...]:
        """No option set by a state variable."""
        return ()

    @property
    def needs_work_dir(self) -> bool:
        """No external program."""
        return False

    @property
    def reference_cells(self) -> Literal["columns", "cells"]:
        """The configured grid's active cells."""
        return "cells"

    @property
    def reads_flow_state(self) -> bool:
        """Read the pressure and saturations (every restart holds them): the safe default."""
        return True

    @property
    def reads_elastic_properties(self) -> bool:
        """Read the petro-elastic properties (porosity, depth, regions): the safe default."""
        return True

    def static_fields(self, context: SurveyContext) -> frozenset[str]:
        """Return no static array."""
        return frozenset()

    def positions(self) -> Positions | None:
        """Return ``None``: no map."""
        return None

    def column_steps(self) -> tuple[int, int]:
        """Return ``(1, 1)``."""
        return (1, 1)

    def wavelet_layout(self, datatype: str) -> tuple[tuple[int, ...], NDArray[np.bool_]]:
        """Refuse: the values lie on no grid a wavelet transform can take.

        Raises
        ------
        ConfigError
            Always.
        """
        raise ConfigError(f"{datatype}: the data lie on no grid a wavelet transform can take")

    def warnings(self) -> list[str]:
        """Return no warning."""
        return []

    def task_bytes(self) -> int:
        """Return 0."""
        return 0


#: Geophysical survey kinds by name (``"avo"``, ``"gravity"``, ``"seafloor_displacement"``;
#: entry-point group ``apex.geophysical_surveys``): factories of :class:`Survey`.
geophysical_surveys: Registry[Survey] = Registry("geophysical_surveys")
