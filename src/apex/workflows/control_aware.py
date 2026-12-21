"""The deck side of the control-aware correction: controls from a deck, ``g`` from a run.

The transform itself is
:class:`apex.algorithms.model_error.control_aware.ControlAwareTransform` (no I/O, usable by
any model). This module gives it what a deck simulator's run has: each producer's history
controls read from the deck's schedule (:meth:`DeckControlAware.check_simulator`), the
summary vectors the deck must write, and the base forecast ``g`` read from a member's
summary (:meth:`DeckControlAware.simulated`). ``pg_lstm`` and
``kernel_rbf`` use it; another model on a deck simulator would too.
"""

import fnmatch
import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from apex.algorithms.model_error.control_aware import ControlAwareTransform
from apex.core.errors import ConfigError, SimulationError
from apex.core.simulation import BlockStates, WellVectorStates
from apex.simulation.deck import case_folder, history_settings
from apex.simulation.model_error import CaseFiles, producer_controls

__all__ = ["CONTROL_AWARE_SIMULATORS", "PRESSURE_UNITS", "DeckControlAware"]

logger = logging.getLogger(__name__)

#: The deck simulators whose history controls the correction reads from the deck.
CONTROL_AWARE_SIMULATORS = ("opm_flow", "eclipse")
#: The pressure unit of each unit system's summary (checked against each case's INIT).
PRESSURE_UNITS = {"metric": "bar", "field": "psia"}


class DeckControlAware:
    """A :class:`ControlAwareTransform` fed from a deck: its controls, and ``g`` from runs.

    Parameters
    ----------
    transform
        The model's transform (its wells, bounds and tolerances).
    report_steps
        The model's report steps.
    schedule_files
        The deck's schedule files, the initial one first (where the controls are read).

    Raises
    ------
    ValueError
        If there is no schedule file.
    """

    def __init__(
        self,
        transform: ControlAwareTransform,
        report_steps: Sequence[int],
        schedule_files: Sequence[Path],
    ) -> None:
        self.transform = transform
        self.owner = transform.owner
        self.report_steps = tuple(report_steps)
        self.schedule_files = list(schedule_files)
        self.unit_system = "metric"  # the deck's, set with the controls
        if not self.schedule_files:
            raise ValueError(
                f"{self.owner}: correction = 'control_aware' reads the history controls from "
                "the deck's schedule: give schedule_file"
            )

    def check_simulator(self, name: str, options: dict[str, object]) -> None:
        """Read the deck's history controls.

        The deck's unit system and ``WHISTCTL`` from its template
        (:func:`~apex.simulation.deck.history_settings`), then each producer's target and
        floor (:meth:`use_history_settings`).

        Raises
        ------
        ValueError
            If the simulator is not a deck simulator, the template's unit system or
            ``WHISTCTL`` cannot be read from its text, or the controls are refused.
        """
        if name not in CONTROL_AWARE_SIMULATORS:
            raise ValueError(
                f"correction = 'control_aware' reads a deck's history controls; the {name!r} "
                f"simulator is not one of {', '.join(CONTROL_AWARE_SIMULATORS)}"
            )
        template = options.get("deck_template_file")
        if not isinstance(template, str):
            raise ValueError(
                "correction = 'control_aware' reads the deck's unit system and WHISTCTL from "
                "its deck_template_file"
            )
        settings = history_settings(Path(template), case_folder(options))
        if settings.unit_system is None or settings.templated:
            raise ValueError(
                "correction = 'control_aware': the deck's unit system or WHISTCTL is "
                "templated or defaulted (inside a Mako block, an expression or 1*), so it "
                "cannot be read"
            )
        producers = [w.name for w in self.transform.wells if w.kind == "producer"]
        for well in settings.controlled_wells:
            matched = [p for p in producers if p == well or fnmatch.fnmatchcase(p, well)]
            if matched or well.startswith("*") or "$" in well:
                raise ValueError(
                    f"correction = 'control_aware': the deck has a WCONPROD or WELTARG record "
                    f"for {well!r} ({', '.join(matched) or 'a well list or templated'}), "
                    "which could change a history producer's target or BHP limit; only "
                    "WCONHIST history controls "
                    "with the default limit are read"
                )
        if settings.unread:
            # Brugge's deck includes its files by templated paths: what is there is read
            # through schedule_file (and initial_schedule_file) only.
            logger.warning(
                "%s control_aware: %d part(s) of the deck's text were not read (e.g. %s); "
                "a WCONPROD, WELTARG or WHISTCTL there is not seen, only schedule_file's",
                self.owner,
                len(settings.unread),
                settings.unread[0],
            )
        if settings.after_history:
            raise ValueError(
                "correction = 'control_aware': the deck sets WHISTCTL after a WCONHIST "
                "record, whose control mode before it is its own; set WHISTCTL before the "
                "history"
            )
        if len(set(settings.history_control)) > 1:
            raise ValueError(
                "correction = 'control_aware': the deck sets WHISTCTL to different modes "
                f"{list(settings.history_control)}; one mode is supported"
            )
        self.use_history_settings(settings.unit_system, settings.history_control)

    def use_history_settings(self, unit_system: str, history_control: Sequence[str]) -> None:
        """Read each producer's liquid-rate target and BHP floor from the schedule.

        Parameters
        ----------
        unit_system
            The deck's, ``"metric"`` or ``"field"``.
        history_control
            The deck's ``WHISTCTL`` modes, in order.

        Raises
        ------
        ValueError
            As :func:`~apex.simulation.model_error.producer_controls`.
        """
        producers = [w.name for w in self.transform.wells if w.kind == "producer"]
        self.unit_system = unit_system
        self.transform.use_controls(
            producer_controls(
                self.schedule_files,
                self.report_steps,
                producers,
                unit_system=unit_system,
                history_control=history_control,
            )
        )

    @property
    def summary_vectors(self) -> list[tuple[str, str]]:
        """Every producer's ``WOPR`` and ``WWCT`` (the base ``g``; ``WBHP`` is read anyway)."""
        return [
            (keyword, w.name)
            for keyword in ("WOPR", "WWCT")
            for w in self.transform.wells
            if w.kind == "producer"
        ]

    def simulated(self, states: BlockStates) -> dict[str, NDArray[np.float64]]:
        """Return the base forecast ``g`` from a member's summary at the report steps.

        Keyed ``"<type>:<well>"``, ``(n_steps,)``: the transform's
        :attr:`~ControlAwareTransform.base_keys`, modelled or not.

        Raises
        ------
        SimulationError
            If the states have no summary vectors (a surrogate's), or lack a vector.
        ConfigError
            If the case's pressure unit is not the deck's unit system's.
        """
        if not isinstance(states, WellVectorStates):
            raise SimulationError(
                f"{self.owner}: correction = 'control_aware' reads a deck run's summary; "
                f"{states.label} has no summary vectors"
            )
        assert self.transform.controls is not None  # read when built (check_simulator)
        unit = getattr(getattr(states, "files", None), "unit", None)
        if isinstance(states, CaseFiles) and callable(unit):
            found, expected = unit("PRESSURE"), PRESSURE_UNITS[self.unit_system]
            if found is not None and found != expected:
                raise ConfigError(
                    f"{self.owner}: {states.label} reports pressures in {found}, but the "
                    f"deck's {self.unit_system} units (the BHP floor) are in {expected}"
                )
        return {
            f"{keyword}:{well}": np.array(
                [states.well_vector(keyword, well, s) for s in self.report_steps]
            )
            for keyword, well in self.transform.base_keys
        }
