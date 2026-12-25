"""A fitted surrogate presented as a simulator.

:class:`SurrogateSimulator` answers a member's keys with a fitted surrogate model
(``core.surrogates.SurrogateModel``), as ``ModelErrorSimulator`` presents a simulator plus a
learned residual: the executors run it as any simulator, one member at a time.

- **Inside its domain only.** Every member is checked against the model's validated
  ``TrainingDomain`` (its coordinates and projection residual, the keys asked for) before
  it is predicted. Outside, :class:`~apex.core.errors.SurrogateDomainError` is raised: an
  ``ApexError``, *not* a ``SimulationError``, so no executor turns it into a dropped member
  (dropping the members a surrogate cannot predict would bias the posterior silently). The
  check itself is core's (``algorithms/surrogates/domain.py``), given to the simulator as a
  function, since this layer imports only ``core`` and ``domain``.
- **No files.** ``needs_work_dir`` is false; there is no ``accepts_runner``,
  ``max_parallel_runs`` or ``run_with_sensitivities``.
- **CPU.** Each prediction holds ``threads`` of the machine-wide ``cpu`` tokens
  (``resources``), as a simulator's run does, so surrogate forecasts count against the cores
  with every other run.
- **Picklable as a reference.** It pickles as its model file's identity and a loader (a
  module-level function, by reference), and loads the model in the worker that unpickles it,
  refusing files of another identity: process executors ship it cheaply, and a changed file
  is never used.

- **A coarse-corrected model** (``core.surrogates.CoarseCorrectedSurrogate``)
  predicts from each member's coarse forecast too. The run makes those first, as a forecast
  of its own on its executor (the user's choice, 2026-11-02: the domain check needs them, and
  the run's executor gives the coarse runs its pools, licences, retries and pruning), and
  hands them over with :meth:`SurrogateSimulator.with_coarse`; the simulator itself still
  writes no files.

- **An early-start model** (``core.surrogates.EarlyStartSurrogate``)
  continues each member's own early data: the run simulates each member up to the model's
  early date first (``MemberInput.stop_at``) and hands the values over with
  :meth:`SurrogateSimulator.with_early`, as the coarse forecasts above.

- **Data derived from predicted fields.** The predicted state fields of a surrogate that
  predicts them (core's ``predicts_fields``: the instance decides, not its class) also
  answer the keys of ``[[field_responses]]`` (their operators) and of a
  geophysical forward model (``core.simulation.GeophysicalForwardModel``, ADR
  0061 revision 3): each member's fields are predicted once, for the union of the names and
  times both need. The model's domain is still checked for every member on its own keys
  (none, when every key is derived); a derived datum's times are checked against the
  model's field times before anything is predicted. The forward model's state variables
  (the petro-elastic model's uncertain parameters) are the forward model's alone: the
  surrogate never sees them, as a deck never does. Models that predict from companion runs
  (early-start, coarse-corrected) are refused with geophysical data, until tested.

``predict`` is deterministic (the protocol's rule), so serial and process executors give
equal forecasts.
"""

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from apex.core.errors import ConfigError, SimulationError
from apex.core.simulation import (
    DatedStates,
    FieldOperator,
    GeophysicalForwardModel,
    MemberInput,
)
from apex.core.surrogates import (
    BlockStateSurrogate,
    CoarseCorrectedSurrogate,
    EarlyStartSurrogate,
    FieldCorrection,
    LimitedFields,
    SurrogateInputs,
    SurrogateModel,
    predicts_fields,
)
from apex.domain.observations import DataKey
from apex.domain.surrogate import TrainingDomain, field_time_position
from apex.simulation.state_fields import field_response_values

#: Loads a fitted model and its validated domain (in a worker), refusing another identity.
SurrogateLoader = Callable[[], tuple[SurrogateModel, TrainingDomain]]

#: Raises ``SurrogateDomainError`` for members, keys or times outside a model's domain:
#: ``(domain, model, inputs {variable: (size, n)}, member_ids, keys, coarse) -> None``, with
#: ``coarse`` the members' coarse forecasts ``(n_model_keys, n)`` for a coarse-corrected model
#: (``None`` otherwise).
DomainGuard = Callable[
    [
        TrainingDomain,
        SurrogateModel,
        SurrogateInputs,
        Sequence[int],
        Sequence[DataKey],
        NDArray[np.float64] | None,
    ],
    None,
]


#: A key's source in :meth:`SurrogateSimulator.run`.
_OWN, _RESPONSE, _GEOPHYSICS = 0, 1, 2


class SurrogateSimulator:
    """A fitted surrogate as a :class:`~apex.core.simulation.Simulator`.

    Parameters
    ----------
    model, domain
        The fitted model and its validated domain (``None`` to load them with ``loader``).
    identity
        The model files' identity (the SHA-256 of manifest and arrays).
    loader
        Loads ``(model, domain)`` from the files of ``identity``; used after unpickling.
    guard
        Core's domain check (raises ``SurrogateDomainError`` outside it).
    threads
        ``cpu`` tokens each prediction holds.
    responses
        The operators of field data computed from the model's predicted state fields, by
        datatype; their keys are answered beside the model's own.
    geophysics
        The geophysical forward model whose keys are computed from the model's predicted
        state fields; ``None``: none.
    """

    #: A surrogate writes no files.
    needs_work_dir = False

    def __init__(
        self,
        model: SurrogateModel | None,
        domain: TrainingDomain | None,
        *,
        identity: str,
        loader: SurrogateLoader,
        guard: DomainGuard,
        threads: int = 1,
        responses: Mapping[str, FieldOperator] | None = None,
        geophysics: GeophysicalForwardModel | None = None,
    ) -> None:
        if threads < 1:
            raise ValueError(f"threads must be at least 1, got {threads}")
        #: ``[[field_responses]]``' operators, applied to the model's fields.
        self.responses = dict(responses or {})
        #: The geophysical data's forward model, on the model's fields.
        self.geophysics = geophysics
        self.identity = identity
        self.loader = loader
        self.guard = guard
        self.threads = threads
        self._model = model
        self._domain = domain
        #: A coarse-corrected model's coarse forecasts by member, ``(n_model_keys,)`` each.
        self.coarse: dict[int, NDArray[np.float64]] = {}
        #: An early-start model's early data by member, ``(n_early_keys,)`` each.
        self.early: dict[int, NDArray[np.float64]] = {}

    def with_early(self, early: Mapping[int, NDArray[np.float64]]) -> "SurrogateSimulator":
        """Return a copy that predicts from the members' early data.

        ``early``: ``{member_id: (n_early_keys,)}``, each member's simulated values at the
        model's early keys. The copy shares the loaded model and pickles the data with its
        reference.
        """
        copy = SurrogateSimulator(
            self._model, self._domain, identity=self.identity, loader=self.loader,
            guard=self.guard, threads=self.threads, responses=self.responses,
            geophysics=self.geophysics,
        )  # fmt: skip
        copy.coarse = dict(self.coarse)
        copy.early = {
            int(m): np.ascontiguousarray(np.asarray(v, dtype=np.float64).reshape(-1))
            for m, v in early.items()
        }
        return copy

    def with_coarse(self, coarse: Mapping[int, NDArray[np.float64]]) -> "SurrogateSimulator":
        """Return a copy that predicts with the members' coarse forecasts.

        ``coarse``: ``{member_id: (n_model_keys,)}``, the coarse stack's runs at the model's
        keys. The copy shares the loaded model and pickles the forecasts with its reference.
        """
        copy = SurrogateSimulator(
            self._model, self._domain, identity=self.identity, loader=self.loader,
            guard=self.guard, threads=self.threads, responses=self.responses,
            geophysics=self.geophysics,
        )  # fmt: skip
        copy.coarse = {
            int(m): np.ascontiguousarray(np.asarray(v, dtype=np.float64).reshape(-1))
            for m, v in coarse.items()
        }
        copy.early = dict(self.early)
        return copy

    @property
    def resources(self) -> Mapping[str, int]:
        """The machine-wide tokens a prediction holds: ``threads`` cores."""
        return {"cpu": self.threads}

    def __getstate__(self) -> dict[str, Any]:
        """Pickle as a reference: the identity and the loader, never the model's arrays.

        A geophysical forward model is pickled with it, and only when given: a simulator
        without one pickles exactly as before.
        """
        state: dict[str, Any] = {
            "identity": self.identity,
            "loader": self.loader,
            "guard": self.guard,
            "threads": self.threads,
            "coarse": self.coarse,
            "early": self.early,
            "responses": self.responses,
        }
        if self.geophysics is not None:
            state["geophysics"] = self.geophysics
        return state

    def __setstate__(self, state: Mapping[str, Any]) -> None:
        """Restore the reference; the model is loaded (and its identity checked) when used."""
        self.identity = str(state["identity"])
        self.loader = state["loader"]
        self.guard = state["guard"]
        self.threads = int(state["threads"])
        self.coarse = dict(state.get("coarse", {}))
        self.early = dict(state.get("early", {}))
        self.responses = dict(state.get("responses", {}))
        self.geophysics = state.get("geophysics")
        self._model = None
        self._domain = None

    def fitted(self) -> tuple[SurrogateModel, TrainingDomain]:
        """Return the model and its domain, loading them on first use."""
        if self._model is None or self._domain is None:
            self._model, self._domain = self.loader()
        return self._model, self._domain

    def gives_block_states(self) -> bool:
        """Whether the model gives a member's block states.

        A model that predicts from companion runs (coarse-corrected, early-start) does
        not: its states would not be those of one prediction from the member alone.
        """
        model, _ = self.fitted()
        return (
            isinstance(model, BlockStateSurrogate)
            and not isinstance(model, CoarseCorrectedSurrogate)
            and not isinstance(model, EarlyStartSurrogate)
        )

    def block_states(self, member: MemberInput, dates: Sequence[str]) -> DatedStates:
        """Return the member's states at the ISO ``dates`` (a model-error model's inputs).

        Raises
        ------
        SurrogateDomainError
            If the member lies outside the model's validated domain.
        ValueError
            If the model gives no block states.
        """
        model, domain = self.fitted()
        if not self.gives_block_states():
            raise ValueError(f"the surrogate {self.identity[:12]} gives no block states")
        assert isinstance(model, BlockStateSurrogate)
        inputs = self._inputs(member)
        self.guard(domain, model, inputs, (member.member_id,), (), None)
        return model.predict_block_states(inputs, list(dates))

    def run(self, member: MemberInput, keys: Sequence[DataKey]) -> NDArray[np.float64]:
        """Predict one member at ``keys``: ``(len(keys),)``.

        The model's own keys are predicted (its domain checked, also when there are none);
        a field response's and a geophysical datum's are computed from the member's
        predicted fields (module).

        Raises
        ------
        SurrogateDomainError
            If the member, a key or a key's time lies outside the model's validated domain.
        SurrogateFieldError
            If the predicted fields give a geophysical forecast refused: the run stops.
        ConfigError
            If a key is owned by both a field response and the geophysical model, a
            geophysical datum's time is not one of the model's field times, or the model
            predicts from companion runs with geophysical data.
        ValueError
            If a coarse-corrected model was given no coarse forecast of the member.
        """
        if not self.responses and self.geophysics is None:
            return self._predict(member, keys)
        source = self._sources(keys)
        if (source == _GEOPHYSICS).any():
            self._refuse_companions()
        values = np.empty(len(keys))
        own = source == _OWN
        # With no key of the model's own (a map alone), its domain is still checked here.
        values[own] = self._predict(member, [k for k, o in zip(keys, own, strict=True) if o])
        if own.all():
            return values
        derived = [keys[int(i)] for i in np.flatnonzero(source == _RESPONSE)]
        geophysical = [keys[int(i)] for i in np.flatnonzero(source == _GEOPHYSICS)]
        names, times, (read, at) = self._needs(derived, geophysical)
        fields = self._fields(member, names, times)
        if derived:
            values[source == _RESPONSE] = self._derive(member, derived, fields, times)
        if geophysical:
            assert self.geophysics is not None
            # The forward model sees its own fields and times, not the responses'.
            columns = [j for j, t in enumerate(times) if field_time_position(t) in at]
            found = {name: np.ascontiguousarray(fields[name][:, columns, 0]) for name in read}
            values[source == _GEOPHYSICS] = self.geophysics.forecast(
                member.member_id, member.state, found, [times[j] for j in columns], geophysical
            )
        return values

    def limited_fields(self, keys: Sequence[DataKey]) -> tuple[list[str], list[str]]:
        """Return the fields ``keys`` are computed from that the model holds within limits.

        And the field times they are read at; nothing when no key is computed from fields, or
        the model limits none of them.
        """
        model, _ = self.fitted()
        if not predicts_fields(model) or not isinstance(model, LimitedFields):
            return [], []
        limited = set(model.limited_fields())
        if not limited:
            return [], []
        source = self._sources(keys)
        derived = [k for k, s in zip(keys, source, strict=True) if s == _RESPONSE]
        geophysical = [k for k, s in zip(keys, source, strict=True) if s == _GEOPHYSICS]
        if not derived and not geophysical:
            return [], []
        names, times, _ = self._needs(derived, geophysical)
        return [n for n in names if n in limited], times

    def field_corrections(
        self, inputs: SurrogateInputs, keys: Sequence[DataKey]
    ) -> dict[str, FieldCorrection]:
        """Return what the model's limits change in the fields ``keys`` are computed from.

        ``inputs``: the members' (``{variable: (size, n)}``, as :meth:`model_inputs` leaves
        them). Empty without such fields (:meth:`limited_fields`).
        """
        model, _ = self.fitted()
        names, times = self.limited_fields(keys)
        if not names or not isinstance(model, LimitedFields):
            return {}
        return model.field_corrections(inputs, names, times)

    def own_keys(self, keys: Sequence[DataKey]) -> tuple[DataKey, ...]:
        """Return those of ``keys`` the model answers itself, not a derived datum's."""
        if self.geophysics is None:
            return tuple(k for k in keys if k.index is None or k.datatype not in self.responses)
        return tuple(k for k, s in zip(keys, self._sources(keys), strict=True) if s == _OWN)

    def _sources(self, keys: Sequence[DataKey]) -> NDArray[np.int8]:
        """Return each key's source: the model's own, a field response's or geophysics'.

        Raises
        ------
        ConfigError
            If a key is both a field response's and the geophysical model's.
        """
        geophysics = self.geophysics
        out = np.full(len(keys), _OWN, dtype=np.int8)
        both: list[DataKey] = []
        for n, key in enumerate(keys):
            response = key.index is not None and key.datatype in self.responses
            geophysical = geophysics is not None and geophysics.owns(key)
            if response and geophysical:
                both.append(key)
            out[n] = _RESPONSE if response else _GEOPHYSICS if geophysical else _OWN
        if both:
            datatypes = sorted({k.datatype for k in both})
            raise ConfigError(
                f"{', '.join(datatypes)} are computed by [[field_responses]] and by "
                "[geophysics] both: rename one of the fields"
            )
        return out

    def _refuse_companions(self) -> None:
        """Refuse geophysical data from a model that predicts from companion runs.

        Before its domain is checked: such a model's guard needs the companion data, and
        the refusal is the configuration's, whatever the member.

        Raises
        ------
        ConfigError
            If the model is early-start or coarse-corrected.
        """
        model, _ = self.fitted()
        if isinstance(model, EarlyStartSurrogate | CoarseCorrectedSurrogate):
            raise ConfigError(
                f"the surrogate {self.identity[:12]} predicts from runs of each member (an "
                "early part, or a coarse model), which [geophysics] data do not support yet"
            )

    def _needs(
        self, derived: Sequence[DataKey], geophysical: Sequence[DataKey]
    ) -> tuple[list[str], list[str], tuple[tuple[str, ...], set[tuple[int, float]]]]:
        """Return the fields and field times (the model's labels) the derived keys need.

        Also the geophysical model's own share: its fields, and its times' positions.

        Raises
        ------
        ConfigError
            If the model predicts no fields, or a geophysical datum's time is not one of the
            model's field times.
        """
        model, domain = self.fitted()
        if not predicts_fields(model):  # refused before the run
            raise ConfigError(
                "the surrogate predicts no state fields to compute the "
                + ("[[field_responses]]" if derived else "[geophysics] data")
                + " from"
            )
        names = {f for k in derived for f in self.responses[k.datatype].fields}
        asked = {field_time_position(k.time) for k in derived}
        read: tuple[str, ...] = ()
        at: set[tuple[int, float]] = set()
        if geophysical:
            assert self.geophysics is not None
            known = {field_time_position(t) for t in domain.field_times}
            wanted = self.geophysics.field_times(geophysical)
            missing = [t for t in wanted if field_time_position(t) not in known]
            if missing:
                raise ConfigError(
                    f"[geophysics] reads the states at {', '.join(missing)}, which are not field "
                    f"times of the surrogate {self.identity[:12]} "
                    f"({', '.join(domain.field_times) or 'none'})"
                )
            read = self.geophysics.field_names(geophysical, domain.fields)
            at = {field_time_position(t) for t in wanted}
            names.update(read)
            asked |= at
        times = [t for t in domain.field_times if field_time_position(t) in asked]
        return sorted(names), times, (read, at)

    def _fields(
        self, member: MemberInput, names: Sequence[str], times: Sequence[str]
    ) -> dict[str, NDArray[np.float64]]:
        """Predict the member's fields ``names`` at ``times``: ``{name: (n_cells, n_times, 1)}``.

        One prediction serves every derived datum of the member.
        """
        model, _ = self.fitted()
        assert predicts_fields(model)  # checked by _needs
        found = model.predict_fields(self._inputs(member), names, times)
        return {name: np.asarray(found[name], dtype=np.float64) for name in names}

    def _derive(
        self,
        member: MemberInput,
        keys: Sequence[DataKey],
        fields: Mapping[str, NDArray[np.float64]],
        times: Sequence[str],
    ) -> NDArray[np.float64]:
        """Return the field responses at ``keys`` from the model's fields."""
        values = field_response_values(self.responses, keys, fields, times)[:, 0]
        if not np.isfinite(values).all():  # this member fails, as a run's would
            bad = sorted({keys[int(i)].datatype for i in np.flatnonzero(~np.isfinite(values))})
            raise SimulationError(
                f"member {member.member_id}: the surrogate gives {', '.join(bad)} a value that "
                "is not finite"
            )
        return values

    def model_inputs[T](self, inputs: Mapping[str, T]) -> dict[str, T]:
        """Return ``inputs`` without the geophysical model's state variables.

        Those are the forward model's own (the petro-elastic model's uncertain parameters):
        the surrogate never sees them, in its predictions or its domain's checks, as a deck
        never does (``GeophysicsSimulator.simulate``). The composition refuses a model
        trained on one of them. One helper for the simulator and the run's own domain check
        (``history_matching``), so the two always agree.
        """
        if self.geophysics is None:
            return dict(inputs)
        stripped = set(self.geophysics.state_variables())
        return {name: value for name, value in inputs.items() if name not in stripped}

    def _inputs(self, member: MemberInput) -> SurrogateInputs:
        """Return the member's inputs to the model, ``{variable: (size, 1)}``."""
        return {
            name: np.ascontiguousarray(np.asarray(value, dtype=np.float64).reshape(-1, 1))
            for name, value in self.model_inputs(member.state).items()
        }

    def _predict(self, member: MemberInput, keys: Sequence[DataKey]) -> NDArray[np.float64]:
        """Predict the model's own ``keys`` for one member, its domain checked."""
        model, domain = self.fitted()
        inputs = self._inputs(member)
        if isinstance(model, EarlyStartSurrogate):
            if member.member_id not in self.early:
                raise ValueError(
                    f"member {member.member_id}: an early-start surrogate needs the member's "
                    "early data (with_early), which the run makes first"
                )
            early = np.ascontiguousarray(self.early[member.member_id].reshape(-1, 1))
            self.guard(domain, model, inputs, (member.member_id,), keys, early)
            predicted = np.asarray(model.predict_from_early(inputs, early, keys), np.float64)
            return np.ascontiguousarray(predicted.reshape(-1))
        if not isinstance(model, CoarseCorrectedSurrogate):
            self.guard(domain, model, inputs, (member.member_id,), keys, None)
            if not keys:
                return np.empty(0)
            predicted = np.asarray(model.predict(inputs, keys), dtype=np.float64)
            return np.ascontiguousarray(predicted.reshape(-1))
        if member.member_id not in self.coarse:
            raise ValueError(
                f"member {member.member_id}: a coarse-corrected surrogate needs the member's "
                "coarse forecast (with_coarse), which the run makes first"
            )
        coarse = np.ascontiguousarray(self.coarse[member.member_id].reshape(-1, 1))
        self.guard(domain, model, inputs, (member.member_id,), keys, coarse)
        predicted = np.asarray(model.predict_corrected(inputs, coarse, keys), dtype=np.float64)
        return np.ascontiguousarray(predicted.reshape(-1))
