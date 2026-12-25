"""Interfaces between workflows, forward simulators, prior generators and data transforms.

0006 (priors), 0007 (data transforms), 0012
(time series for predictions), 0037 (joint priors, parameterizations), 0058 (model-error
models), 0061 (geophysical field data) and 0081 (initialized model-error models).

A :class:`Simulator` runs one ensemble member; an :class:`Executor` decides where and how
many members run at once. Both must be picklable so that executors can ship them to
worker processes.
"""

import fnmatch
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from apex.domain.observations import DataKey, ObservationSet
from apex.domain.run_store import StoredRunMeta
from apex.domain.state import StateVariable


@dataclass(frozen=True, slots=True)
class MemberInput:
    """Everything a simulator needs to run one member.

    Attributes
    ----------
    member_id
        Stable identifier of the member across iterations (``-1`` for the mean model).
    state
        The member's value of each state variable, ``{name: (size,)}``.
    work_dir
        A private directory for this run's files, or ``None`` for in-memory simulators.
    runner
        Where the simulator's program runs, set by an executor that runs members
        elsewhere (``ssh``); ``None`` runs it here, as always. Only simulators with the
        capability ``accepts_runner`` honour it, and wrappers that rebuild a member keep it
        (``dataclasses.replace``).
    stop_at
        A report date (ISO) the run ends at (a member simulated to an early
        time, then extrapolated); ``None`` runs the whole schedule, as always. Only
        simulators with the capability ``stops_at_report_dates`` honour it; a caller asks
        for no key after it. Executors refuse a member with a stop date for a simulator
        without the capability (:func:`refuse_unsupported_stop`): it would run the whole
        schedule silently.
    stream_key
        Non-negative integers naming the member among a prediction's draws (a hash
        of its ensemble's name, then ``member_id + 2``), set by a
        prediction for an
        :class:`ExtrapolatingModel`; empty elsewhere, as always. Executors that rebuild a
        member elsewhere carry it.
    """

    member_id: int
    state: Mapping[str, NDArray[np.float64]]
    work_dir: Path | None = None
    runner: "CommandRunner | None" = None
    stop_at: str | None = None
    stream_key: tuple[int, ...] = ()


class CommandRunner(Protocol):
    """Runs a simulator's program for one member, here or on another host.

    The member's work directory is the program's working directory: what the simulator
    wrote there is staged in before :meth:`run`, and what the program wrote is back there
    when it returns. Paths in the command are relative to it.
    """

    def static_folder(self, local: Path, files: Sequence[str] | None = None) -> Path:
        """Return where the program sees the local folder ``local`` (a deck's includes).

        A remote runner copies the folder (or only ``files``, paths relative to it; a
        folder among them whole) to the host once and returns its path there; a local one
        returns ``local``.
        """
        ...

    def run(
        self,
        command: Sequence[str],
        work_dir: Path,
        *,
        env: Mapping[str, str],
        timeout_s: float,
        log: Path,
    ) -> int | None:
        """Run ``command`` in ``work_dir``; return its exit code, or ``None`` if it timed out.

        ``env`` is added to the program's environment; its standard output and error go to
        ``log`` (in ``work_dir``).

        Raises
        ------
        apex.core.errors.TransientSimulationError
            If the run could not be carried out for a reason that may not recur (the
            connection, the copying); the executor retries it, maybe elsewhere.
        """
        ...


@dataclass(frozen=True)
class RemoteCode:
    """The copy of APEX remote members run.

    Attributes
    ----------
    commit
        The APEX commit (``live`` only in tests: the running code itself).
    local_python
        The interpreter of this machine's copy, for the ``local`` slots.
    host_python
        The interpreter of each host's copy: under the home (``~/...``) or absolute.
    env
        The pinned environment the workers run in (``PINNED_ENV``).
    hosts
        The hosts whose copy was verified identical to this machine's; ``None``: every
        host (the running code, in tests). Others are left out of the run.
    verdicts
        The hosts verified now, by any process (the copies' record), read again before
        each forecast: a host verified after the run prepared its copies joins it, and one
        found to differ since leaves it. ``None``: ``hosts`` for the whole run.
    """

    commit: str
    local_python: str
    host_python: str
    env: Mapping[str, str]
    hosts: frozenset[str] | None = None
    verdicts: Callable[[], frozenset[str]] | None = field(default=None, compare=False)


@dataclass(frozen=True)
class RemoteSpec:
    """How an executor rebuilds a run's simulator on other hosts (option A).

    A host cannot run a Python object of this process, so it rebuilds the simulator from
    the run's resolved configuration, in a copy of APEX at the run's commit. Composition
    makes the spec for the stack it builds and gives it to the executor; the executor runs
    members remotely only for that very stack (``simulator``, by identity), and refuses any
    other (a sensitivity run, a parameterization's wrapper, an optimization's objective).

    Attributes
    ----------
    simulator
        The stack the spec describes.
    config
        The resolved configuration (``config.json``'s document), with this machine's paths.
    includes
        The paths the deck template names under ``${case_dir}`` (``None``: all of it), or
        those the simulator lists itself (``remote_case_files()``, relative to the template's
        folder, e.g. an OpenFOAM case's files; refused with a ``case_dir`` option).
    code
        Prepares the copies on the given hosts and says which to use; called once, before
        the first forecast (a run built only to be validated or read deploys nothing).
    stopped
        Whether the run was asked to stop, for waits outside its steps: its folder's stop
        request (``apex stop``, or a job's stop while its worker holds the run); ``None``:
        never asked.
    programs
        Where in ``config`` the stack's options name programs or their arguments (option
        roles ``executable`` and ``arguments``), as key trails such as
        ``("simulator", "options", "executable")``: an executor whose hosts have a
        program at another path rewrites those values, and only those, in the
        configuration it sends them.
    """

    simulator: object
    config: Mapping[str, object]
    includes: tuple[str, ...] | None
    code: Callable[[Sequence[str]], RemoteCode]
    stopped: Callable[[], bool] | None = None
    programs: tuple[tuple[str, ...], ...] = ()


@dataclass(frozen=True, slots=True)
class MemberFailure:
    """A member whose forward run failed.

    ``transient`` says whether its last failure was a transient one (retried until the
    executor's retries ran out), and ``attempts`` how many runs it took.
    ``member_refused``: the simulator refused the member's own inputs
    (:class:`~apex.core.errors.MemberRefusal`); on a surrogate's path only such a failure
    drops a member.
    """

    member_id: int
    message: str
    transient: bool = False
    attempts: int = 1
    member_refused: bool = False


class Simulator(Protocol):
    """Runs one forward simulation.

    Optional capabilities, read with ``getattr`` by the workflow and executors:
    ``needs_work_dir`` (the run writes files and gets its own directory) and
    ``max_parallel_runs`` (an ``int``: at most this many runs at once, e.g. the licences
    of a commercial simulator; parallel executors honour it).
    """

    def run(self, member: MemberInput, keys: Sequence[DataKey]) -> NDArray[np.float64]:
        """Return the predicted value of each key, shape ``(len(keys),)``.

        Raises
        ------
        apex.core.errors.SimulationError
            If the run fails or does not produce every requested key.
        """
        ...


@dataclass(frozen=True, slots=True)
class SeriesRequest:
    """Time series one prediction run should return.

    Attributes
    ----------
    vectors
        Vector names or shell-style patterns, e.g. ``("FOPT", "WOPR:*")``.
    times
        ISO report dates to return; ``None`` for every report time of the run.
    """

    vectors: tuple[str, ...]
    times: tuple[str, ...] | None = None


@dataclass(frozen=True, slots=True)
class MemberSeries:
    """The time series of one member's run.

    Attributes
    ----------
    times
        Report times, ``(n_times,)``, as ISO dates in increasing order.
    vectors
        Resolved vector names, ``(n_vectors,)``, sorted.
    values
        ``(n_vectors, n_times)``.
    residuals
        The model-error residuals ``r`` included in ``values`` (``g + r``),
        ``(n_vectors, n_times)``; ``None`` without a model-error model.
    """

    times: tuple[str, ...]
    vectors: tuple[str, ...]
    values: NDArray[np.float64]
    residuals: NDArray[np.float64] | None = None


class SeriesSimulator(Protocol):
    """A simulator that can return whole time series (optional capability).

    Without it, a simulator predicts only at explicit keys, through :meth:`Simulator.run`.
    """

    def run_series(self, member: MemberInput, request: SeriesRequest) -> MemberSeries:
        """Run one member and return the requested series.

        Raises
        ------
        apex.core.errors.SimulationError
            If the run fails, a pattern matches no vector, or a requested time is not a
            report time.
        """
        ...


@runtime_checkable
class StateNamesRead(Protocol):
    """Optional: the names of a member's state a simulator reads.

    A prediction's control scenario is given to every member as named state; a
    simulator that declares the names it reads lets a scenario it would
    ignore be refused (release tester H35) rather than forecast as if unchanged. ``None``:
    the simulator cannot tell (a deck template that reaches its values dynamically). A
    simulator without this capability is warned about instead.
    """

    def state_names_read(self) -> frozenset[str] | None:
        """Return the state names the simulator reads, or ``None`` if it cannot tell."""
        ...


@runtime_checkable
class SeriesRun(Protocol):
    """A prediction's view of its simulator, run by an executor.

    An executor that runs members whole elsewhere (the ssh executor's remote mode) cannot
    call it there: it runs ``simulator``'s series at ``request`` on the host and hands each
    member's series back here through :meth:`save_series` (``request.times`` ``None``: a
    pilot member, whose series fixes the axis).
    """

    simulator: "Simulator"
    request: SeriesRequest
    #: Whether the member resolves the request (patterns, report times): a pilot.
    resolves_axis: bool

    def save_series(self, member_id: int, series: MemberSeries) -> None:
        """Keep one member's series (checked against the request when it is resolved).

        Raises
        ------
        apex.core.errors.SimulationError
            If the series does not fit the request.
        """
        ...


def match_vectors(patterns: Sequence[str], available: Sequence[str]) -> tuple[str, ...]:
    """Resolve vector names and patterns against the ``available`` ones, sorted.

    Raises
    ------
    ValueError
        If a pattern (or name) matches no available vector.
    """
    matched: set[str] = set()
    for pattern in patterns:
        # Case-sensitive on every platform (fnmatch.filter follows the OS's case rules).
        found = [name for name in available if fnmatch.fnmatchcase(name, pattern)]
        if not found:
            raise ValueError(f"no vector matches {pattern!r}")
        matched.update(found)
    return tuple(sorted(matched))


#: Called by an executor as each member finishes: ``(member_id, ok)``.
MemberCallback = Callable[[int, bool], None]

#: A member's forecast ``(n_keys,)``, or its failure.
MemberResult = NDArray[np.float64] | MemberFailure

#: Whether a streaming executor may launch its next candidate: called with the
#: results finished so far, by member id, and the ids in flight.
LaunchRule = Callable[[Mapping[int, MemberResult], frozenset[int]], bool]


class SensitivitySimulator(Protocol):
    """A simulator that also returns its sensitivities (optional capability).

    Used by strategies that take the simulator's gradients in place of the ensemble's
    estimate (``ApproxUpdate(sensitivities=True)``, PET's adjoint branch).
    """

    def run_with_sensitivities(
        self, member: MemberInput, keys: Sequence[DataKey]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Run one member and return its values and their sensitivity to its state.

        The values are at ``keys`` ``(n_keys,)``; the sensitivity ``d values / d state`` is
        ``(n_keys, n_state)``, the state stacked in the layout's order.

        Raises
        ------
        apex.core.errors.SimulationError
            If the run fails.
        """
        ...


class Executor(Protocol):
    """Runs many members, sequentially or in parallel.

    Optional class-level hooks an executor may define, found by composition:

    - ``config_defaults``, a static or class method ``(HistoryMatchConfig) ->
      HistoryMatchConfig``: defaults the executor sets in a run's configuration before any
      identity is taken of it (the ssh executor's remote mode);
    - ``remote_code_provider``, a ``"module:name"`` string naming the callable that
      prepares the copies of APEX remote members run, for an executor with
      ``attach_remote``;
    - ``carries_stop_at``, a bool (``True`` when absent): whether a member's
      ``MemberInput.stop_at`` reaches its simulator. An executor that rebuilds members
      elsewhere from their state alone (the ssh executor's remote mode) sets it ``False``,
      and composition refuses an early-start surrogate on it.
    """

    def run_all(
        self,
        simulator: Simulator,
        members: Sequence[MemberInput],
        keys: Sequence[DataKey],
        *,
        on_result: MemberCallback | None = None,
    ) -> list[NDArray[np.float64] | MemberFailure]:
        """Run every member and return its prediction or failure, in input order.

        Only :class:`~apex.core.errors.SimulationError` is converted to a failure; any
        other exception is a bug and propagates.

        ``on_result``, if given, is called in the calling process once per member as it
        finishes (in completion order, not input order), with ``ok = False`` for a
        failure. It is for progress reporting only and must not change results.
        The workflow always passes it, so every executor must accept the keyword. A member
        that raised (a bug) is not reported.
        """
        ...


class RunRecorder(Protocol):
    """Where a recording simulator puts successful runs (the run store).

    :class:`apex.storage.run_store.RunStore` is one; simulators see only this protocol.
    """

    def has(self, stack_id: str, input_digest: str) -> bool:
        """Return whether the run is already kept."""
        ...

    def put(
        self, meta: StoredRunMeta, inputs: Mapping[str, NDArray[np.generic]], files: Sequence[Path]
    ) -> Path:
        """Keep the run (its inputs and files); return where."""
        ...


@runtime_checkable
class StreamingExecutor(Protocol):
    """An executor that launches candidates one at a time while a rule allows.

    An optional capability: :func:`apex.execution.streaming.run_until` uses it when an
    executor has it, and runs waves through ``run_all`` otherwise.
    """

    def run_until(
        self,
        simulator: Simulator,
        candidates: Sequence[MemberInput],
        keys: Sequence[DataKey],
        *,
        launch: LaunchRule,
        on_result: MemberCallback | None = None,
    ) -> dict[int, MemberResult]:
        """Run candidates in their order while ``launch`` allows; return results by id.

        ``launch(finished, in_flight)`` is asked before each launch. While it answers
        ``False`` nothing more is launched, but the members in flight run to their end: none
        is ever cancelled. It is asked again once members have finished, and launching
        resumes if it allows (a failure in flight may free a place). The call returns when
        nothing is in flight and either ``launch`` is ``False`` or the candidates have run
        out.
        Candidates' ``member_id`` values must be distinct. ``launch`` decides only which
        members run, never a member's result. ``on_result`` is as in
        :meth:`Executor.run_all`.
        """
        ...


@runtime_checkable
class CaseFileSimulator(Protocol):
    """A simulator whose runs leave files that others may read before they are pruned.

    The deck simulators (``opm_flow``, ``eclipse``) have it; a model-error simulator wraps
    one: ``simulate``, then ``read`` and its own reading, then ``clean``.
    Optional: ``release(case)``, called instead of ``clean`` when a reading fails, forgets
    what the simulator holds for the case and leaves its files (a failed member's are kept
    for diagnosis, ``keep_simulations``); it must not raise, as it runs while the
    reading's error propagates.
    """

    def simulate(self, member: MemberInput) -> Path:
        """Run the member and return its case path (without extension)."""
        ...

    def read(self, case: Path, keys: Sequence[DataKey]) -> NDArray[np.float64]:
        """Return the simulated values of ``case`` at ``keys``, ``(len(keys),)``."""
        ...

    def clean(self, case: Path) -> None:
        """Prune the case's files as the simulator's options say."""
        ...


@runtime_checkable
class FieldResponses(Protocol):
    """A simulator that computes field data itself (shared with).

    A coupled flow-geomechanics simulator answers field keys ``DataKey(time, datatype, i)``
    of the datatypes it declares from its own ``read`` (and ``run``), alongside the summary's
    scalar keys: its ``read(case, keys)`` and ``run(member, keys)`` must accept them.
    Composition checks the observed field keys' indices against the declaration before any
    member runs; their times must be dates the simulator reports (a time it does not report
    fails when read, in every member, as a ``ConfigError``). The observations are
    ``[[observations.fields]]``. A ``[geophysics]`` field may not share a declared name.

    Datatypes shared by the geomechanical simulators:

    - ``vertical_displacement``: of the top surface (or seafloor), metres, **up positive**
      (subsidence is negative), since the simulation's start;
    - ``compaction``: of each reservoir cell, metres, **positive when compacting**, since
      the simulation's start.
    """

    def field_datatypes(self) -> Mapping[str, int]:
        """Return each field datatype the simulator computes and its size (indices 0..size-1)."""
        ...


class ModelErrorModel(Protocol):
    """A model-error (MEC) model r(m, theta), added to a simulator's output.

    Its parameters theta are the state variable ``state_variable``, of ``n_params`` values
    once :meth:`fit` has seen the observations. ``residual_keys`` are the extra keys the
    effective simulator answers with the residuals themselves (datatype ``MEC:<type>``).

    A model whose residuals apply past the history (any report time of a simulated case)
    declares ``forecasts = True``: predictions of its runs then wrap their simulator in it;
    without it a run with the model is not predicted.

    A model may also define ``check_simulator(name, options)``, raising ``ValueError`` with
    the reason when it cannot read what the simulator ``name`` writes (composition calls it
    when the model is built, so ``apex validate`` refuses too); without it every simulator
    the effective simulator can wrap is accepted.

    A model whose parameters can affect only some data is a :class:`MaskingModel`.
    """

    state_variable: str

    @property
    def n_params(self) -> int:
        """Number of parameters (the state variable's size)."""
        ...

    def fit(self, observations: ObservationSet) -> None:
        """Set what depends on the observations (e.g. output scales)."""
        ...

    def residual_keys(self, keys: Sequence[DataKey]) -> list[DataKey]:
        """Return the residual key of each key the model corrects, in order."""
        ...

    def residuals(
        self, case: Path, theta: NDArray[np.float64], keys: Sequence[DataKey]
    ) -> NDArray[np.float64]:
        """Return r at ``keys`` (0 where it does not apply) for one simulated member."""
        ...


@runtime_checkable
class MaskingModel(Protocol):
    """A model-error model that says which data each of its parameters can affect.

    ``masks_parameters`` declares it (a model may declare it for some
    configurations only). ``parameter_mask(keys)`` gives ``(n_params, len(keys))``
    booleans, true where a parameter can affect a datum, for the keys the run
    **assimilates**: after ``[validation]`` holds its cv and test data out (any subset of
    the observations' keys, so each column must depend on its key alone), and false for
    any key the model does not affect. The mask must be exact: false only where the true
    sensitivity is zero. Composition multiplies the run's localization taper of
    ``state_variable`` by it, and refuses a run whose localization cannot apply it, that
    has none, or that transforms its data (``[[data_transforms]]`` mix the keys the mask is
    defined on).
    """

    state_variable: str

    @property
    def masks_parameters(self) -> bool:
        """Whether the run's localization takes :meth:`parameter_mask`."""
        ...

    def parameter_mask(self, keys: Sequence[DataKey]) -> NDArray[np.bool_]:
        """Return which assimilated data each parameter can affect, ``(n_params, n_keys)``."""
        ...


#: The datatype prefix of a model-error model's saved inputs (``MEC:X<j>:<well>``): saved
#: with its residuals in ``auxiliary_predicted``, but inputs, not forecasts.
SAVED_INPUT_PREFIX = "MEC:X"
#: The option an :class:`ExtrapolatingModel` reads its forecast state.
FORECAST_STATE_OPTION = "forecast_state_file"
#: The forecast-state file's arrays holding the prediction's seed: the entropy's decimal
#: digits (a 0-d string) and the spawn key (int64).
SEED_ENTROPY = "seed.entropy"
SEED_SPAWN_KEY = "seed.spawn_key"


@runtime_checkable
class ExtrapolatingModel(Protocol):
    """A model-error model whose parameters past the history are built per member.

    ``extrapolates`` declares it (a model may for some configurations
    only). A prediction then:

    1. calls :meth:`forecast_state` once with the run's prior and posterior ensembles of
       ``state_variable`` (``(n_params, N)``, their common members paired by id, in the
       same columns) and the keys the run assimilated (held-out data left out): what the
       model fits from them (pooled over the members), as named arrays;
    2. writes those arrays and the prediction's seed (:data:`SEED_ENTROPY`,
       :data:`SEED_SPAWN_KEY`) to a file in its folder, and builds the model with that file
       as its option :data:`FORECAST_STATE_OPTION`, wherever it is built (here, in workers,
       on remote hosts, which mirror the model's input files). The file is named by a
       digest of the fit's inputs, and an existing one is reused: a resume never fits
       again (another environment may round the fit differently);
    3. gives every member a ``stream_key`` and calls :meth:`member_residuals`, whose draws
       come from that seed and key alone (bit-identical across resume, the pilot member,
       member order and dropped members).

    :meth:`residuals` (no key: history matching) answers the history only.

    A model class may also declare ``forecast_options``, the names of its options a
    prediction may set in its own ``[model_error] options`` (how the parameters past the
    history are built; not what shapes the history). Without it a prediction sets none.
    """

    state_variable: str

    @property
    def extrapolates(self) -> bool:
        """Whether a prediction must prepare the model and key its members."""
        ...

    def forecast_state(
        self,
        prior: NDArray[np.floating],
        posterior: NDArray[np.floating],
        keys: Sequence[DataKey],
    ) -> dict[str, NDArray[np.generic]]:
        """Return what the model fits from the run's ensembles, as named arrays."""
        ...

    def member_residuals(
        self,
        case: Path,
        theta: NDArray[np.float64],
        keys: Sequence[DataKey],
        member: Sequence[int],
    ) -> NDArray[np.float64]:
        """Return r at ``keys`` for the member keyed ``member``, past the history too."""
        ...


def extrapolates(model: object) -> bool:
    """Whether ``model`` is an :class:`ExtrapolatingModel` that declares it."""
    return isinstance(model, ExtrapolatingModel) and bool(model.extrapolates)


@runtime_checkable
class BlockStates(Protocol):
    """What a model-error model reads of one member's run, by report step.

    A simulated case's files are one source (``CaseFiles``: INIT, restarts, summary); a
    surrogate's predicted states another (:class:`DatedStates` seen through the deck's
    report dates, :class:`StepStates`). Arrays are over the active cells, in the grid's
    order.
    """

    @property
    def label(self) -> str:
        """A name for messages (the case's, or the source's)."""
        ...

    def active(self, block: tuple[int, int, int]) -> int:
        """Return the active index of a 1-based block, ``-1`` if inactive."""
        ...

    def static(self, name: str) -> NDArray[np.float64]:
        """Return a static array (``DX``, ``PERMX``, ``PORO``, ...) over the active cells."""
        ...

    def restart(self, step: int) -> dict[str, NDArray[np.float64]]:
        """Return the dynamic arrays (``PRESSURE``, saturations, densities) at a report step."""
        ...

    def wbhp(self, well: str, step: int) -> float:
        """Return a well's bottom-hole pressure at a report step."""
        ...

    def report_dates(self, steps: Sequence[int]) -> list[str]:
        """Return the ISO dates of 1-based report steps."""
        ...


@runtime_checkable
class WellVectorStates(Protocol):
    """Block states that also read a well's summary vectors.

    An optional capability: ``pg_lstm`` with ``inputs = "own"`` reads the well's own
    simulated outputs (``WOPR``, ``WWCT``, ``WBHP``, ...) as its network's inputs. A deck
    run's files have it (``CaseFiles``); other block states do not, and are refused.
    """

    def well_vector(self, keyword: str, well: str, step: int) -> float:
        """Return a well's summary vector ``keyword`` at a 1-based report step."""
        ...


@runtime_checkable
class DatedStates(Protocol):
    """A member's states addressed by report date: what a surrogate gives.

    A model-error model's parameters were matched on what a deck's files hold, so these
    must be the values the deck would write, as ``CaseFiles`` reads them:

    - **units**: the deck's unit system, as its INIT and restart files (metric: bar, m,
      mD, kg/m3; field: psi, ft, mD, lb/ft3), never converted;
    - **cells**: arrays over the active cells, in the grid's order (Eclipse's: ``i`` fastest,
      then ``j``, then ``k``); ``active(block)`` maps a 1-based ``(i, j, k)`` to its index,
      ``-1`` for an inactive block;
    - **static**: the INIT arrays ``DX DY DZ PERMX PERMY PERMZ PORO``;
    - **dynamic**: ``PRESSURE`` and each phase's saturation and density (``SWAT``, ``SGAS``,
      ``OIL_DEN``, ``WAT_DEN``, ``GAS_DEN`` as the deck has them), with ``SOIL`` given, as
      ``CaseFiles`` fills it when the restart lacks it: ``1 - SWAT - SGAS``;
    - **wbhp**: the well's bottom-hole pressure the summary reports at the date, also for a
      shut well (a model reads it whatever its treatment of shut wells' rates).

    ``apex.testing.assert_block_states_conform`` checks a source against a deck's run.
    """

    def active(self, block: tuple[int, int, int]) -> int:
        """Return the active index of a 1-based block, ``-1`` if inactive."""
        ...

    def static(self, name: str) -> NDArray[np.float64]:
        """Return a static array over the active cells."""
        ...

    def dynamic(self, date: str) -> dict[str, NDArray[np.float64]]:
        """Return the dynamic arrays at an ISO report date."""
        ...

    def wbhp(self, well: str, date: str) -> float:
        """Return a well's bottom-hole pressure at an ISO report date."""
        ...


@dataclass(frozen=True)
class StepStates:
    """:class:`DatedStates` seen by report step: the :class:`BlockStates` a model reads.

    ``step_dates`` maps each 1-based report step to its ISO date (the deck's schedule,
    read from its text: ``apex.simulation.deck.restart_schedule``).
    """

    source: DatedStates
    step_dates: Mapping[int, str]
    name: str = "surrogate"

    @property
    def label(self) -> str:
        """The source's name, for messages."""
        return self.name

    def _date(self, step: int) -> str:
        if step not in self.step_dates:
            raise ValueError(f"{self.name}: no report date for step {step}")
        return self.step_dates[step]

    def active(self, block: tuple[int, int, int]) -> int:
        """Return the active index of a 1-based block, ``-1`` if inactive."""
        return self.source.active(block)

    def static(self, name: str) -> NDArray[np.float64]:
        """Return a static array over the active cells."""
        return self.source.static(name)

    def restart(self, step: int) -> dict[str, NDArray[np.float64]]:
        """Return the dynamic arrays at a report step."""
        return self.source.dynamic(self._date(step))

    def wbhp(self, well: str, step: int) -> float:
        """Return a well's bottom-hole pressure at a report step."""
        return self.source.wbhp(well, self._date(step))

    def report_dates(self, steps: Sequence[int]) -> list[str]:
        """Return the ISO dates of 1-based report steps."""
        return [self._date(int(s)) for s in steps]


@runtime_checkable
class BlockStateModel(Protocol):
    """A model-error model that reads :class:`BlockStates`.

    Such a model can run on a source other than a simulated case's files, e.g. a
    surrogate's predicted states: ``state_residuals`` is ``residuals`` from ``states``, and
    ``case_states`` the states of a simulated case (``residuals(case, ...)`` must equal
    ``state_residuals(case_states(case), ...)``). ``report_steps`` are the 1-based report
    steps it reads (their dates come from the deck).
    """

    state_variable: str
    report_steps: tuple[int, ...]

    def case_states(self, case: Path) -> BlockStates:
        """Return the block states of a simulated case (its files)."""
        ...

    def state_residuals(
        self, states: BlockStates, theta: NDArray[np.float64], keys: Sequence[DataKey]
    ) -> NDArray[np.float64]:
        """Return r at ``keys`` (0 where it does not apply) for one member's states."""
        ...


#: The run's file holding an :class:`InitializedModel`'s initialization (decision 5).
INITIALIZATION_FILE = "model_error_initialization.npz"


@dataclass(frozen=True)
class ModelInitialization:
    """What an :class:`InitializedModel` fixes after the iteration-0 forecast.

    Attributes
    ----------
    parameters
        The initial parameters of the successful members, ``(n_params, n_ok)``: they
        replace the state variable's prior rows.
    arrays
        What every build of the model needs to evaluate its residuals (centres,
        standardization, ...), numeric arrays only, installed by
        :meth:`InitializedModel.use_initialization`.
    record
        A JSON-serialisable description (statistics, choices made) for the run's records.
    """

    parameters: NDArray[np.float64]
    arrays: Mapping[str, NDArray[np.generic]]
    record: Mapping[str, object] = field(default_factory=dict)


@runtime_checkable
class InitializedModel(Protocol):
    """A model-error model initialized from the iteration-0 forecast (decision 5).

    Its centres, standardization and initial parameters need the iteration-0 forecast's
    inputs and residuals, which do not exist when the prior is drawn. The history-matching
    workflow therefore:

    1. forecasts iteration 0 with the state variable's prior rows set to 0 (the model's
       residuals must then be 0, so the forecast is ``g``), asking also for
       :meth:`initialization_keys`, answered by the effective simulator like the residual
       keys;
    2. calls :meth:`initialize` (no simulator run) and replaces the prior rows with its
       parameters, writes its arrays and record to the run's :data:`INITIALIZATION_FILE`
       and installs them (:meth:`use_initialization`);
    3. re-evaluates iteration 0's forecast in memory, ``g + r`` with
       :meth:`initialized_residuals`, and starts the algorithm on the replaced prior, so
       that a localization's prior correlations and any mean-model forecast see them.

    Every other build of the model (a worker, a resume) reads the file, from the path
    composition sets as the model's attribute ``initialization_file``; a resume never
    initializes again. ``initializes`` declares it (a model may for some options only).
    Draws come from ``rng``, the run's ``kernel`` stream.
    """

    state_variable: str

    @property
    def initializes(self) -> bool:
        """Whether the workflow must initialize the model after the iteration-0 forecast."""
        ...

    def initialization_keys(self, keys: Sequence[DataKey]) -> list[DataKey]:
        """Return the extra keys the iteration-0 forecast answers (the inputs), in order."""
        ...

    def initialize(
        self,
        observations: ObservationSet,
        assimilated: Sequence[DataKey],
        simulated: NDArray[np.float64],
        inputs: NDArray[np.float64],
        prior: NDArray[np.float64],
        rng: np.random.Generator,
        member_ids: Sequence[int] = (),
    ) -> ModelInitialization:
        """Initialize from the iteration-0 forecast of the successful members.

        ``simulated`` is ``g`` at the observations' keys ``(n_obs, n_ok)``, ``inputs`` the
        values at :meth:`initialization_keys` ``(n_init, n_ok)``, ``prior`` the drawn prior's
        rows of the state variable ``(n_params, n_ok)``; ``assimilated`` the keys the run
        assimilates; ``member_ids`` the columns' members (for messages). A ``ValueError``
        refuses the run with its message.
        """
        ...

    def use_initialization(self, arrays: Mapping[str, NDArray[np.generic]]) -> None:
        """Install arrays :meth:`initialize` returned (or the run's file holds)."""
        ...

    def initialized_residuals(
        self,
        observations: ObservationSet,
        simulated: NDArray[np.float64],
        inputs: NDArray[np.float64],
        parameters: NDArray[np.float64],
        keys: Sequence[DataKey],
    ) -> NDArray[np.float64]:
        """Return r at ``keys`` (data keys or residual keys) in memory, ``(len(keys), n_ok)``."""
        ...


@runtime_checkable
class ModelErrorInputs(Protocol):
    """A simulator that gives each datum's model-error input row (decision 3).

    A model-error model with ``inputs = "state"`` (``kernel_rbf``) reads them: an analytic
    simulator's per-datum input, e.g. the cell value a pointwise datum depends on. Rows are
    the member's, at ``keys`` (data keys), ``(len(keys), n_inputs)``.
    """

    def datum_inputs(self, member: MemberInput, keys: Sequence[DataKey]) -> NDArray[np.float64]:
        """Return each key's input row for the member, ``(len(keys), n_inputs)``."""
        ...


@runtime_checkable
class DatumInputModel(Protocol):
    """A model-error model whose residuals come from :class:`ModelErrorInputs`.

    ``uses_datum_inputs`` declares it. The effective simulator gives the model the inner
    simulator's input rows at :meth:`datum_input_keys` and its values ``g`` at the data
    keys it requested.
    """

    state_variable: str

    @property
    def uses_datum_inputs(self) -> bool:
        """Whether the model reads the simulator's per-datum input rows."""
        ...

    def datum_input_keys(self, keys: Sequence[DataKey]) -> list[DataKey]:
        """Return the data keys whose input rows the residuals at ``keys`` need."""
        ...

    def datum_residuals(
        self,
        keys: Sequence[DataKey],
        input_keys: Sequence[DataKey],
        inputs: NDArray[np.float64],
        simulated: Mapping[DataKey, float],
        theta: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Return r at ``keys`` (0 where it does not apply), and the inputs at input keys."""
        ...


#: The run's file holding a :class:`StateInputModel`'s prior fit.
PRIOR_FIT_FILE = "model_error_prior_fit.npz"


@runtime_checkable
class StateInputModel(Protocol):
    """A model-error model whose residuals come from the member's state.

    ``r(m, theta)`` from the member's state variables (``theta``'s excluded), not from a
    simulation, so the effective simulator wraps any simulator: ``g`` from it, ``r`` from
    the state. What the model fixes from the prior ensemble (e.g. its inputs'
    standardisation) is fitted once, by the history-matching workflow, before the first
    forecast (:meth:`fit_prior`), written to the run's :data:`PRIOR_FIT_FILE` and installed
    (:meth:`use_prior_fit`); a model rebuilt elsewhere (a worker, a prediction, a resume)
    reads that file and never refits. The framework does both (the workflow, and the
    effective simulator once per instance, from the path composition sets as the model's
    attribute ``prior_fit_file``), so a model only computes and installs. The fit uses the
    whole drawn prior, failed members included (deterministic from the prior).
    """

    state_variable: str

    def fit_prior(self, prior: Mapping[str, NDArray[np.float64]]) -> dict[str, NDArray[np.float64]]:
        """Return the arrays the model fixes from the prior, ``{variable: (size, N)}``."""
        ...

    def use_prior_fit(self, arrays: Mapping[str, NDArray[np.float64]]) -> None:
        """Install arrays :meth:`fit_prior` returned."""
        ...

    def input_residuals(
        self,
        state: Mapping[str, NDArray[np.float64]],
        theta: NDArray[np.float64],
        keys: Sequence[DataKey],
    ) -> NDArray[np.float64]:
        """Return r at ``keys`` (0 where it does not apply) from one member's state."""
        ...


@runtime_checkable
class BlockStateSimulator(Protocol):
    """A simulator that gives a member's :class:`DatedStates`.

    A surrogate simulator whose model predicts them (``gives_block_states``). The states
    must come from the same prediction ``run`` gives: one source per member and forecast.
    """

    def gives_block_states(self) -> bool:
        """Whether this simulator's model gives block states."""
        ...

    def block_states(self, member: MemberInput, dates: Sequence[str]) -> DatedStates:
        """Return the member's states at the ISO report ``dates``."""
        ...


class CaseFieldModel(Protocol):
    """Field data computed from a simulated case's files: geophysics.

    A geophysics simulator wraps a deck simulator: it gives the keys this model owns to
    :meth:`forecast` and the others to the deck simulator's own ``read``.

    A model with uncertain parameters is also a :class:`StatefulFieldModel`.
    """

    def owns(self, key: DataKey) -> bool:
        """Return whether ``key`` is one of the model's field data."""
        ...

    def forecast(self, case: Path, keys: Sequence[DataKey]) -> NDArray[np.float64]:
        """Return the values at ``keys`` (all owned) from the case's files, ``(len(keys),)``.

        Raises
        ------
        SimulationError
            If the member's own model is outside the forward model's validity.
        ConfigError
            If the case lacks what every member would lack (a restart at a vintage, the
            densities), so that the run stops instead of failing every member.
        """
        ...


@runtime_checkable
class StatefulFieldModel(CaseFieldModel, Protocol):
    """A :class:`CaseFieldModel` whose parameters come from state variables.

    The variables are the model's alone: the deck never sees them.
    """

    @property
    def state_variables(self) -> tuple[str, ...]:
        """The state variables the model takes (kept from the deck)."""
        ...

    def for_state(self, state: Mapping[str, ArrayLike]) -> CaseFieldModel:
        """Return the model for one member's values of :attr:`state_variables`."""
        ...


@runtime_checkable
class FieldOperator(Protocol):
    """Computes one observed field from a run's state fields.

    A field is ``(n_cells, n)``, the ensemble axis last, over the whole structured grid in
    Eclipse (F) order, or over an unstructured mesh's own cells.
    """

    @property
    def fields(self) -> tuple[str, ...]:
        """The state fields it reads, as the simulator names them (``"SGAS"``)."""
        ...

    @property
    def size(self) -> int:
        """The number of values it gives: the observed field's indices are 0 to ``size - 1``."""
        ...

    @property
    def cells(self) -> NDArray[np.int64]:
        """The cells it reads, ``(m,)``: they must lie in the mesh and be active."""
        ...

    def apply(self, fields: Mapping[str, NDArray[np.float64]]) -> NDArray[np.float64]:
        """Return the values ``(size, n)`` of the fields, each ``(n_cells, n)``."""
        ...


@runtime_checkable
class GeophysicalForwardModel(Protocol):
    """Geophysical data computed from a field surrogate's predicted fields.

    What a surrogate simulator (``apex.simulation.surrogate.SurrogateSimulator``) gives the
    keys it :meth:`owns`: for each member it predicts the fields :meth:`field_names` at the
    times :meth:`field_times`, once for every derived datum, and hands them to
    :meth:`forecast`, which reads them as the member's case (its petro-elastic parameters
    first set from the member's state). The composition gives it, with no plugin of its own.

    Fields are ``{name: (n_x * n_y * n_z, n_times)}``: whole structured grid, Eclipse (F)
    order, one column per time.
    """

    def owns(self, key: DataKey) -> bool:
        """Return whether ``key`` is one of the model's data."""
        ...

    def state_variables(self) -> tuple[str, ...]:
        """Return the state variables the model reads itself (kept from the surrogate)."""
        ...

    def field_times(self, keys: Sequence[DataKey]) -> tuple[str, ...]:
        """Return the ISO dates whose predicted fields ``keys`` need, in order.

        Raises
        ------
        ConfigError
            If a key's time is not one of its datum's dates.
        """
        ...

    def field_names(self, keys: Sequence[DataKey], predicted: Collection[str]) -> tuple[str, ...]:
        """Return the fields ``keys`` need, of those the surrogate ``predicted``.

        Raises
        ------
        ConfigError
            If the surrogate does not predict a field the data need.
        """
        ...

    def forecast(
        self,
        member_id: int,
        state: Mapping[str, ArrayLike],
        fields: Mapping[str, NDArray[np.float64]],
        times: Sequence[str],
        keys: Sequence[DataKey],
    ) -> NDArray[np.float64]:
        """Return the values at ``keys`` (all owned) for one member, ``(len(keys),)``.

        ``state`` is the member's whole state, ``fields`` its predicted fields at ``times``
        (the labels of the surrogate's field times).

        Raises
        ------
        SurrogateFieldError
            If the predicted fields give a state the forward model refuses: the run stops
            (a surrogate's artefact never drops a member).
        ConfigError
            If what every member would lack is missing.
        SimulationError
            If the member's own state (its petro-elastic parameters) is refused, as with a
            deck simulator.
        """
        ...


@runtime_checkable
class PriorGenerator(Protocol):
    """Draws the initial ensemble of one state variable."""

    def generate(
        self, variable: StateVariable, n_ensemble: int | None, rng: np.random.Generator
    ) -> NDArray[np.float64]:
        """Return ``(variable.size, n_ensemble)`` realisations.

        ``n_ensemble`` may be ``None`` only for generators whose source fixes the ensemble
        size (e.g. a stored ensemble); others raise ``ValueError``. State bounds are
        applied by the caller, not here, unless the generator sets a class attribute
        ``clip = False`` (used as is, e.g. a stored ensemble).

        A generator whose draw only computes in this thread (no program, no file written, no
        process-wide state, such as NumPy's global generator) and takes about a second for a
        few thousand values of a hundred members may say so with a class attribute
        ``drawn_in_validation = True``: then a validation that needs the prior draws it. One
        that does not say so is drawn by a run or a build only.
        """
        ...


class DataTransform(Protocol):
    """Maps simulated data into the space the analysis works.

    Example: wavelet compression of a seismic field into its leading coefficients. The
    workflow requests the *raw* observation keys from the simulator, then passes every
    forecast through the fitted transforms; methods, localization and data mismatches see only
    the transformed data. Transforms must be deterministic functions of the observations
    and their options, so that a resumed run refits them identically.
    """

    def fit(self, observations: ObservationSet) -> ObservationSet:
        """Fit to the observed data and return them transformed, with their variances.

        Must be called once before :meth:`apply`.

        Raises
        ------
        ValueError
            If the observations do not contain what the transform is configured for.
        """
        ...

    def apply(self, predicted: NDArray[np.float64]) -> NDArray[np.float64]:
        """Transform predictions ``(n_in, n_ensemble)`` at the fitted observations' keys.

        Returns ``(n_out, n_ensemble)``, row-aligned with the set :meth:`fit` returned.
        """
        ...


@runtime_checkable
class PortableTransform(DataTransform, Protocol):
    """A data transform whose fitted state can be applied elsewhere.

    An executor that runs members whole on other hosts may apply the run's transforms
    there, member by member, and send back only the transformed forecast. It may do so
    only when the transform says ``member_wise``: applied to one member (a column), it
    gives, bit for bit, that member's column of the transform applied to the ensemble.
    The host rebuilds the transform from the configuration and loads the state fitted here
    (never refits: the fit is this machine's).
    """

    member_wise: bool

    def state(self) -> dict[str, NDArray[np.generic]]:
        """Return the fitted state as named arrays (numbers or text, no objects)."""
        ...

    def load_state(self, state: Mapping[str, NDArray[np.generic]]) -> None:
        """Take a fitted state :meth:`state` returned, instead of :meth:`fit`.

        Raises
        ------
        ValueError
            If the state does not fit the transform's options.
        """
        ...


class JointPriorGenerator(Protocol):
    """Draws several state variables together, e.g. the latent fields of a PGS.

    Configured in ``[prior.groups.<name>]`` with the variables it draws; per-variable
    generators (:class:`PriorGenerator`) draw the others. Randomness comes from the run's
    ``prior`` stream; the variables are not clipped unless the generator sets ``clip``.
    """

    def generate_joint(
        self,
        variables: Sequence[StateVariable],
        n_ensemble: int | None,
        rng: np.random.Generator,
    ) -> dict[str, NDArray[np.float64]]:
        """Return ``{name: (variable.size, n_ensemble)}`` for every variable given.

        Raises
        ------
        ValueError
            If the variables do not fit the generator (sizes, grids) or ``n_ensemble`` is
            missing.
        """
        ...


class Parameterization(Protocol):
    """Maps a member's state to the properties its forward model reads.

    Example: plurigaussian truncation, from latent Gaussian fields to facies and to the
    porosity and permeability of each facies. The methods update the state; the simulator,
    the performance metrics and the figures see the properties. It must be a deterministic
    function of the state and its options. State variables it does not consume pass
    through unchanged. Its outputs live on the grid of the variables they come from, unless
    it names its own with an optional ``output_grid`` (``(nx, ny, nz)``; e.g. a coarser grid,
    ``block_average``).
    """

    #: The state variables it consumes.
    variables: tuple[str, ...]
    #: The properties it produces. Those that are codes, not quantities (``facies``), are
    #: named in an optional ``categorical`` tuple: metrics of quantities leave them out.
    outputs: tuple[str, ...]

    def properties(
        self, state: Mapping[str, NDArray[np.float64]]
    ) -> dict[str, NDArray[np.float64]]:
        """Return ``{output: (n_cells,)}`` from ``{variable: (size,)}`` of one member.

        Raises
        ------
        ValueError
            If a consumed variable is missing or has the wrong size.
        """
        ...


def refuse_unsupported_stop(simulator: object, member: MemberInput) -> None:
    """Refuse a member with a stop date for a simulator that would ignore it.

    Executors call it before running a member: a simulator without the
    capability ``stops_at_report_dates`` (a wrapper that does not forward it, an analytic or
    other-format simulator) would run the whole schedule, a wrong result rather than an
    error.

    Raises
    ------
    ValueError
        If ``member.stop_at`` is set and the simulator lacks the capability.
    """
    if member.stop_at is not None and not getattr(simulator, "stops_at_report_dates", False):
        raise ValueError(
            f"member {member.member_id} is to stop at {member.stop_at}, and "
            f"{type(simulator).__name__} cannot stop at a report date "
            "(stops_at_report_dates): it would run the whole schedule"
        )
