"""Exception hierarchy shared across APEX layers."""

import datetime as dt

from pydantic import ValidationError


class ApexError(Exception):
    """Base class for all APEX errors."""


class PluginError(ApexError):
    """Raised when a plugin cannot be registered or created."""


class DuplicatePluginError(PluginError):
    """Raised when a plugin name is registered twice in the same registry."""


class UnknownPluginError(PluginError):
    """Raised when a requested plugin name is not registered."""


class ConfigError(ApexError):
    """Raised when a run configuration is invalid or refers to missing inputs."""


class PlanningRefused(ConfigError):
    """Raised when a planner cannot plan what a goal asks within the budget.

    A :class:`ConfigError`, so callers that refuse invalid configurations refuse it too; the
    REST API titles it as a planning refusal, not an invalid configuration.
    """


class SimulationError(ApexError):
    """Raised by a simulator when one member's forward run fails."""


class DatedRefusal(SimulationError):
    """A forward model's refusal of a case's state at one date (the date it was computing).

    A survey reads several dates of one case, and caches what it computed per date, so the
    date read last need not be the date refused; this carries the refused one, so that a
    caller can tell whose values it was.

    Attributes
    ----------
    date
        The date whose state was refused.
    """

    def __init__(self, message: str, date: dt.date) -> None:
        super().__init__(message)
        self.date = date

    def __reduce__(self) -> tuple[type["DatedRefusal"], tuple[str, dt.date]]:
        """Pickle with the date (a member's error crosses the process executor)."""
        return (type(self), (str(self), self.date))


class MemberRefusal(SimulationError):
    """A member's own inputs are refused on a surrogate's path: the member fails, not the run.

    Raised where a surrogate's prediction is turned into derived data
    when what is refused is the member's own (its state, e.g. a porosity from it beyond a
    petro-elastic model's range, or its petro-elastic parameters), as a deck run of the
    member would be; a survey plugin raises it for its member's own refusals. What every
    member reads alike (the reference pack's arrays, the configuration) is refused as a
    :class:`ConfigError` instead: the run stops once. Executors
    mark it on the :class:`~apex.core.simulation.MemberFailure` (``member_refused``), so
    the workflow drops that member and reports it, as on the deck path, while any other
    failure of a surrogate's member stops the run (a surrogate's artefact never drops a
    member; :class:`SurrogateFieldError`).
    """


class TransientSimulationError(SimulationError):
    """A member's run failed for a reason that may not recur, so it is worth retrying.

    For example a licence checkout, a file-system hiccup (a stale handle, an I/O error) or
    a process killed by the operating system. A simulator raises it only when it can tell;
    a failure of the simulation itself (a convergence failure, a deck error) repeats
    identically on a retry and stays a plain :class:`SimulationError`.
    """


class SurrogateDomainError(ApexError):
    """A surrogate model was asked for members, keys or times outside its validated domain.

    Deliberately *not* a :class:`SimulationError`: executors turn only those
    into dropped members, and dropping the members a surrogate cannot predict would bias an
    ensemble silently. It propagates, and a run stops at its last checkpoint.

    Attributes
    ----------
    members
        The ids of the members outside the domain (empty when keys or times are).
    """

    def __init__(self, message: str, members: tuple[int, ...] = ()) -> None:
        super().__init__(message)
        self.members = tuple(members)

    def __reduce__(self) -> tuple[type["SurrogateDomainError"], tuple[str, tuple[int, ...]]]:
        """Pickle with the members (a process executor's workers send it back)."""
        return (type(self), (str(self), self.members))


class SurrogateFieldError(ApexError):
    """A surrogate's predicted state fields cannot give a member's derived data.

    Raised on the surrogate path only: a predicted saturation that
    must be moved further than the solver's round-off to lie on the simplex, a value that is
    not finite or out of range (a negative pressure), or a kernel's refusal of a quantity
    the surrogate predicted (a pressure, saturation or density beyond a petro-elastic
    model's range; a mixed one, such as an evanescent wave, when the predicted saturations
    are suspect, or unclear when they are not). A refusal of the member's own inputs stays
    the member's failure, a :class:`MemberRefusal`; one of what every member reads alike
    (the reference pack's arrays, the configuration) is a :class:`ConfigError`. This error
    is deliberately *not* a :class:`SimulationError`, as
    :class:`SurrogateDomainError` is not: such a value is the
    surrogate's artefact, not the member's physics, and dropping the member would bias the
    ensemble silently. It propagates, and the run stops at its last checkpoint.

    Attributes
    ----------
    members
        The ids of the members whose predicted fields were refused.
    """

    def __init__(self, message: str, members: tuple[int, ...] = ()) -> None:
        super().__init__(message)
        self.members = tuple(members)

    def __reduce__(self) -> tuple[type["SurrogateFieldError"], tuple[str, tuple[int, ...]]]:
        """Pickle with the members (a process executor's workers send it back)."""
        return (type(self), (str(self), self.members))


class WorkflowError(ApexError):
    """Raised when a workflow cannot continue (e.g. too many failed members)."""


class RunStopped(WorkflowError):
    """A run was asked to stop before it reached its next checkpoint; it resumes from its last.

    Raised where a run waits outside its steps (the ssh executor waiting for a verified copy
    of APEX): the job ends ``stopped``, not ``failed``.
    """


def validation_problems(error: ValidationError, *, limit: int = 20) -> str:
    """Return a pydantic error as ``location: message`` lines, without the input values.

    ``str(error)`` repeats each wrong value (``input_value=...``): a file that is not a
    configuration, such as a ``.env``, would come back with its secrets in the error, to
    whoever asked for the validation (a tool client, a REST client; release tester N3,
    2026-10-20). The locations name the keys, the messages say what is wrong; neither
    holds a value.

    Parameters
    ----------
    error
        The validation error.
    limit
        At most this many problems are listed; the rest are counted.
    """
    problems = error.errors()
    lines = [
        f"  {'.'.join(str(p) for p in e['loc']) or '(document)'}: {e['msg']}"
        for e in problems[:limit]
    ]
    if len(problems) > limit:
        lines.append(f"  ... and {len(problems) - limit} more")
    return "\n".join(lines)
