"""The planning agent: an experiment for a case and a goal.

1. :func:`plan_facts` gathers :class:`PlanFacts` from code: the case's validated plan (what
   one run costs), its method, strategy and localization, whether it is synthetic, the
   plugins available, and the budget.
2. The model proposes a :class:`StudyProposal`: optionally the algorithms to compare, each
   a complete method entry (the algorithm is the base and is never derived from
   another algorithm's settings), variants for the auxiliary techniques (JSON merge
   patches, as the study variants), replicates and metrics.
3. Code holds it to the facts (:meth:`Planner.check`): it builds the
   :class:`~apex.domain.study.StudySpec`, validates it with the service (every run is
   validated and costed; nothing is simulated) and checks its cost against the budget. An
   invalid or over-budget proposal goes back to the model with the errors, up to
   ``[agents.planner] max_revisions`` times; then :func:`rules` plan. The draft written
   (:func:`study_toml`) must reload to the study validated: TOML has no null, so a patch
   that removes a key with ``null`` is refused.

Planning spends nothing. :func:`submit` spends, and only through the tool dispatcher
(``validate`` issues an approval token, pending above the service's limits until a person
runs ``apex approve``; ``submit_study`` consumes it), after a person has confirmed.
"""

import json
import logging
import os
import re
import tomllib
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn

import tomli_w
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from apex.agents.common import Decision, decide, default_localization
from apex.agents.loop import LoopSettings
from apex.agents.trace import CallRecorder
from apex.algorithms.data_assimilation.registries import methods
from apex.core.advice import advise_prompt, advise_thresholds
from apex.core.errors import ApexError, ConfigError, PlanningRefused, UnknownPluginError
from apex.core.llm import LLMProvider
from apex.domain.config import ALGORITHM_FIELDS, HistoryMatchConfig
from apex.domain.services import Validation
from apex.domain.study import MethodEntry, StudySpec
from apex.services.api import ApexService
from apex.services.settings import PlannerSection
from apex.services.study import OVER_BUDGET
from apex.services.tools import ToolSession, call

if TYPE_CHECKING:
    from apex.services.workspace import Workspace

logger = logging.getLogger(__name__)

#: Registries whose plugins a proposal may name (listed in the facts).
PLUGIN_REGISTRIES = ("methods", "update_strategies", "localizations", "metrics", "simulators")
#: The simulator planned studies run decks on unless asked otherwise (the user's
#: choice: OPM Flow by default, Eclipse only on request).
DEFAULT_SIMULATOR = "opm_flow"


class PlanFacts(BaseModel):
    """What the planner knows of the case (see :func:`plan_facts`)."""

    model_config = ConfigDict(extra="forbid")

    case: str = Field(description="The case's name in the study.")
    config_file: str
    method: str
    iterative: bool
    strategy: str | None
    localization: str | None
    synthetic: bool = Field(description="A true model exists: rmse can be compared.")
    has_validation: bool
    members: int | None
    simulator: str
    runs_per_cell: int | None = Field(
        description="Simulator runs one run of the case may take (its plan's upper bound)."
    )
    budget_simulator_runs: int = Field(description="The whole study's budget.")
    max_cells: int | None = Field(
        description="Runs (methods x variants x replicates) the budget allows at this cost."
    )
    max_variants: int = Field(description="At most this many methods x variants.")
    case_method: dict[str, Any] = Field(
        description="The case's own algorithm as a method entry (its [method] without the "
        "auxiliary techniques): reuse it for this algorithm, never for another."
    )
    plugins: dict[str, list[str]] = Field(description="Registry -> plugin names.")
    configuration: dict[str, Any] = Field(description="The case's configuration.")
    engines: dict[str, list[str]] = Field(
        default_factory=dict,
        description="Other engines that can run this case -> their algorithms, "
        'e.g. {"ert": ["es_mda", "ensemble_smoother"]}: a method entry with engine = "ert" '
        "runs ERT's own smoother on the case.",
    )


class VariantProposal(BaseModel):
    """One variant of the proposed study."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(pattern=r"^[A-Za-z0-9_.-]+$", description="e.g. baseline, adaptive_loc.")
    patch: dict[str, Any] = Field(
        default_factory=dict,
        description='A JSON merge patch over the case, e.g. {"method": {"localization": '
        '{"name": "adaptive"}}}; {} for the baseline. Never patch run.name/seed/output_dir '
        "or method.name (algorithms are methods), and never use null (TOML has none).",
    )
    rationale: str = Field(min_length=3)


class StudyProposal(BaseModel):
    """A proposed experiment."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(pattern=r"^[A-Za-z0-9_.-]+$")
    hypothesis: str = Field(min_length=3, description="What the study tests, for a person.")
    simulator: str | None = Field(
        default=None,
        description="The simulator every case's deck runs on: opm_flow (the "
        "default for deck cases), eclipse (only if the user asks), or 'case' to keep each "
        "case's own.",
    )
    methods: dict[str, MethodEntry] = Field(
        default_factory=dict,
        description="Algorithms to compare, name -> a complete method entry "
        "(name, options, strategy, schedule, max_iterations; unset ones take the method's "
        "defaults); {} runs the case's own. Copy case_method only for the case's algorithm.",
    )
    variants: list[VariantProposal] = Field(min_length=1)
    replicates: int = Field(ge=1, description="Seeds per variant (paired across variants).")
    metrics: list[str] = Field(
        min_length=1, description="'metric:label' to compare, e.g. 'rmse:all'."
    )
    reasoning: str = Field(min_length=3, description="Why this design answers the goal.")


def plan_facts(
    service: ApexService,
    config_file: Path,
    *,
    budget: int | None = None,
    thresholds: PlannerSection | None = None,
) -> PlanFacts:
    """Return what the planner knows of a case (validates it; nothing is simulated).

    ``budget`` defaults to the service's approval limit on simulator runs.

    Raises
    ------
    ConfigError
        If the case's configuration is invalid.
    """
    t = thresholds or PlannerSection()
    config_file = Path(config_file).resolve()
    validation = service.validate(config_file, check_output=False)  # the case, not a run
    if not validation.valid or validation.plan is None:
        raise ConfigError(f"{config_file} is not a valid case: " + "; ".join(validation.errors))
    config = service.resolve(config_file)
    plan = validation.plan
    total = budget if budget is not None else service.approvals.settings.max_simulator_runs
    per_cell = plan.max_simulator_runs
    plugins: dict[str, list[str]] = {}
    for info in service.plugins():
        if info.registry in PLUGIN_REGISTRIES:
            plugins.setdefault(info.registry, []).append(info.name)
    return PlanFacts(
        case=_case_name(config),
        config_file=str(config_file),
        method=config.method.name,
        iterative=bool(getattr(methods.factory(config.method.name), "iterative", False)),
        strategy=config.method.strategy.name if config.method.strategy else None,
        localization=config.method.localization.name if config.method.localization else None,
        synthetic=config.case.kind == "synthetic",
        has_validation=config.validation is not None,
        members=plan.members,
        simulator=plan.simulator,
        runs_per_cell=per_cell,
        budget_simulator_runs=total,
        max_cells=None if not per_cell else total // per_cell,
        max_variants=t.max_variants,
        plugins=plugins,
        configuration=json.loads(config.model_dump_json(exclude_none=True)),
        case_method=case_method_entry(config),
        engines=_engines(config),
    )


def _engines(config: HistoryMatchConfig) -> dict[str, list[str]]:
    """Return the other engines that can run the case, and their algorithms."""
    from apex.core.engines import EngineMethod
    from apex.services.api import engine_plugin

    try:
        engine = engine_plugin("ert")
    except ApexError:
        return {}
    if engine.check(config, EngineMethod("ert", "es_mda", {"weights": [4, 4, 4, 4]})):
        return {}
    return {"ert": ["es_mda", "ensemble_smoother"]}


def _wants_ert(goal: str) -> bool:
    """Whether a goal asks about ERT (the word, any case)."""
    import re

    return re.search(r"\bert\b", goal, re.IGNORECASE) is not None


def _wants_localization(goal: str) -> bool:
    """Whether a goal asks about localization (adaptive or by distance)."""
    import re

    return re.search(r"locali[sz]|adaptive|taper", goal, re.IGNORECASE) is not None


def _compact(word: str) -> str:
    """Return a word as a method's name compares: "ES-MDA", "es_mda" and "esmda" alike."""
    return re.sub(r"[-_\s]", "", word.lower())


#: Method names that are also everyday words: they name the method only beside "method"
#: ("the assimilated method"), not in "how well the data are assimilated".
WORD_METHOD_NAMES = frozenset({"assimilated"})


def named_methods(goal: str, names: Iterable[str]) -> set[str]:
    """Return the registered methods a goal names ("compare chop with ES-MDA": chop, esmda).

    A name counts as one to three adjacent words of the goal, hyphens, underscores and
    spaces ignored, the longest first: "ES-MDA" and "ES MDA" name esmda (not es),
    "multilevel ES-MDA" multilevel_esmda (not esmda). One of :data:`WORD_METHOD_NAMES` counts
    only beside the word "method".
    """
    tokens = [_compact(w) for w in re.findall(r"[A-Za-z0-9][A-Za-z0-9_-]*", goal)]
    keys = {_compact(name): name for name in names}
    found: set[str] = set()
    i = 0
    while i < len(tokens):
        for size in (3, 2, 1):
            name = keys.get("".join(tokens[i : i + size]))
            if name is None:
                continue
            beside = tokens[max(i - 1, 0) : i] + tokens[i + size : i + size + 1]
            if name not in WORD_METHOD_NAMES or any(t.startswith("method") for t in beside):
                found.add(name)
            i += size - 1
            break
        i += 1
    return found


#: ERT's localization is in its smoother library, not in ERT's own engine (which takes
#: name and options only): APEX runs it as ES-MDA strategies, with
#: adaptive_rows its native counterpart (equal to ert_adaptive untruncated).
ERT_LOCALIZATION_STRATEGIES = ("ert_esmda", "ert_adaptive")
#: 3/sqrt(N), the default threshold of the adaptive localizations and strategies (ERT's too),
#: is 1 or more below this ensemble, and refused.
FIXED_THRESHOLD_MIN_MEMBERS = 10


def ert_localization_goal(facts: PlanFacts, goal: str) -> bool:
    """Whether a goal compares localization in APEX and ERT, and the strategies can run.

    ERT's strategies are registered by entry points whether or not their library is
    installed, so the library is looked for too.
    """
    import importlib.util

    strategies = facts.plugins.get("update_strategies", [])
    return (
        _wants_ert(goal)
        and _wants_localization(goal)
        and all(s in strategies for s in (*ERT_LOCALIZATION_STRATEGIES, "adaptive_rows"))
        and importlib.util.find_spec("iterative_ensemble_smoother") is not None
    )


def ert_localization_obstacle(facts: PlanFacts) -> str | None:
    """Return why a case cannot carry the ES-MDA comparison of APEX's and ERT's localization.

    A study cannot remove a case's section (a patch has no null in TOML): a case's
    ``[validation]`` (cross validation needs an iterative method, which ES-MDA is not) or
    its own localization (adaptive_rows refuses one, and the references would be localized)
    would be in every cell.
    """
    if facts.has_validation:
        return ("the case has [validation]: cross validation needs an iterative method, and "
                "ERT's strategies run in ES-MDA, which is not")  # fmt: skip
    if facts.localization is not None:
        return (f"the case has [method.localization] ({facts.localization}): adaptive_rows "
                "refuses one, and the approx/ert_esmda references would be localized")  # fmt: skip
    damping = facts.configuration.get("method", {}).get("damping")
    if damping:
        return (f"the case has [method.damping] ({damping.get('name')}): ES-MDA adapts no "
                "damping")  # fmt: skip
    if facts.members is not None and facts.members < FIXED_THRESHOLD_MIN_MEMBERS:
        return (f"the case has {facts.members} members: the adaptive strategies need at least "
                f"{FIXED_THRESHOLD_MIN_MEMBERS}")  # fmt: skip
    return None


def study_simulator(requested: str | None, case_simulator: str) -> str | None:
    """Return a planned study's ``[study] simulator``: as asked, else OPM Flow for decks.

    ``"case"`` keeps each case's own (``None``); a case that runs no deck keeps its own.
    """
    from apex.simulation.deck import DECK_SIMULATORS

    if requested == "case":
        return None
    if requested:
        return requested
    return DEFAULT_SIMULATOR if case_simulator in DECK_SIMULATORS else None


def case_method_entry(config: HistoryMatchConfig) -> dict[str, Any]:
    """Return a case's algorithm as a study method entry: its ``[method]``'s algorithm fields."""
    section = json.loads(config.method.model_dump_json(exclude_none=True))
    return {k: v for k, v in section.items() if k in ALGORITHM_FIELDS}


def _case_name(config: HistoryMatchConfig) -> str:
    # ASCII only, and never "." or "..", as the study's names are (domain/study.py
    # _folder_name): a run named "méthode" must not make a case name the study refuses.
    name = "".join(
        c if c.isascii() and (c.isalnum() or c in "_-.") else "_" for c in config.run.name
    )
    return name if name not in ("", ".", "..") else "case"


def case_steps(facts: PlanFacts) -> int | None:
    """Return the case's own budget in updates (``None``: not known).

    An iterative case's ``max_iterations``; otherwise ES-MDA's (and multilevel ES-MDA's)
    steps, ``len(inflation)``, or ES's one update.
    """
    entry = facts.case_method
    if facts.iterative:
        steps = entry.get("max_iterations")
        return int(steps) if isinstance(steps, int) else None
    return arm_steps(facts.method, entry.get("options", {}))


def arm_steps(name: str, options: Mapping[str, Any]) -> int | None:
    """Return a non-iterative method's updates: ES-MDA's inflations, ES's one."""
    inflation = options.get("inflation")
    if isinstance(inflation, list):
        return len(inflation)
    return 1 if name == "es" else None


def _iterative(name: str) -> bool | None:
    """Whether a method plugin iterates (``None``: not known here, e.g. a misspelt name)."""
    try:
        flag = getattr(methods.factory(name), "iterative", None)
    except (UnknownPluginError, KeyError):
        return None
    return flag if isinstance(flag, bool) else None


def method_differences(facts: PlanFacts, proposal: StudyProposal) -> list[str]:
    """Return how the compared algorithms' arms differ from the case besides the algorithm.

    Each algorithm is its own base (the user's rule of 2026-10-01): an arm is
    never given another algorithm's settings. But what an arm runs differently from the
    case (its budget in updates, its strategy) confounds the comparison (a reported issue: chop
    up to 10 iterations on its own strategy against the case's ES-MDA with 4 steps and a
    localized strategy). It is returned, for the assistant to state with the proposal and
    to offer to match (revise_draft; a reported issue); the arms are left as given.
    Localization is every arm's (an auxiliary field, the case's).
    """
    steps = case_steps(facts)
    strategy = facts.case_method.get("strategy")
    unit = "iteration" if facts.iterative else "step"
    notes: list[str] = []

    def count(n: int, what: str) -> str:
        return f"{n} {what}{'' if n == 1 else 's'}"

    for label, entry in proposal.methods.items():
        if entry.external:
            # An engine's arm takes no strategy or iteration limit; its schedule can differ.
            weights = (entry.options or {}).get("weights")
            if steps is not None and isinstance(weights, list) and len(weights) != steps:
                notes.append(f"{label} runs {count(len(weights), 'step')}, the case "
                             f"{count(steps, unit)}")  # fmt: skip
            continue
        iterative = _iterative(entry.name)
        if steps is not None and iterative and entry.max_iterations not in (None, steps):
            notes.append(f"{label} runs up to {count(entry.max_iterations, 'iteration')}, the "
                         f"case {count(steps, unit)}")  # fmt: skip
        elif steps is not None and iterative and entry.max_iterations is None:
            notes.append(f"{label} runs to its own iteration limit, the case "
                         f"{count(steps, unit)}")  # fmt: skip
        elif steps is not None and iterative is False:
            own = arm_steps(entry.name, entry.options or {})
            if own != steps:
                runs = "its own schedule of steps" if own is None else count(own, "step")
                notes.append(f"{label} runs {runs}, the case {count(steps, unit)}")
        levels = (entry.options or {}).get("levels")
        from apex.services.composition import LEVEL_SIMULATOR_KEYS

        if (_multilevel(entry.name) and not _case_own(facts, entry)
                and isinstance(levels, list) and len(levels) >= 2
                and not any(isinstance(level, Mapping)
                            and any(k in level for k in LEVEL_SIMULATOR_KEYS)
                            for level in levels)):  # fmt: skip
            # Valid, but no level is cheaper (#232): it compares the hybrid update over an
            # ensemble split, not a multilevel design's saving.
            notes.append(f"every level of {label} runs the fine model ("
                         f"{_coarse_model(facts.simulator)}), so it compares the hybrid "
                         "update over levels, not cheaper levels")  # fmt: skip
        from apex.services.compatibility import default_strategy

        # A strategy left unset is resolved to its method's default, options included, as
        # the draft names it (#225, #231: the energy an unset arm ran was not the case's).
        theirs = (
            default_strategy(entry.name, entry.options)
            if entry.strategy is None
            else {"name": entry.strategy.name, "options": entry.strategy.options}
        )
        ours = strategy if isinstance(strategy, Mapping) else None
        if ours is None and facts.method is not None:
            ours = default_strategy(facts.method, facts.case_method.get("options"))
        their_name = None if theirs is None else theirs.get("name")
        our_name = None if ours is None else ours.get("name")
        default = " (its default)" if entry.strategy is None else ""
        if their_name != our_name:
            # Information, not a proposal: a method may not take the case's strategy.
            notes.append(
                f"{label}'s strategy is {their_name or 'its default'}{default}; the "
                f"case's is {our_name or 'its default'} (the case's localization, "
                f"{facts.localization or _own_localization(facts) or 'none'}, is "
                + ("its method's own)" if _own_localization(facts) else "every arm's)")
            )
        elif theirs is not None and ours is not None and (
            (theirs.get("options") or {}) != (ours.get("options") or {})
        ):  # fmt: skip
            notes.append(f"{label}'s {their_name}{default} options differ from the case's: "
                         f"{theirs.get('options') or 'its defaults'} against "
                         f"{ours.get('options') or 'its defaults'}")  # fmt: skip
    return notes


def _own_localization(facts: PlanFacts) -> str | None:
    """Return how the case's method localizes by itself (CHOP), if it does."""
    from apex.services.plugins import strategy_localization

    return strategy_localization(None, facts.localization, facts.case_method)


#: Strategy options a compared arm takes from the case when both strategies have them: the
#: truncation energy is not what an algorithm comparison tests (a reported issue, #256:
#: ES-MDA at the case's 0.99 against GN-EnRML at its default 0.95).
MATCHED_STRATEGY_OPTIONS = ("energy",)


def _strategy_value(section: Mapping[str, Any] | None, key: str) -> Any:  # noqa: ANN401
    """Return a strategy section's ``key``: given, else its plugin's default (``None``: none)."""
    if section is None or not isinstance(section.get("name"), str):
        return None
    options = section.get("options") or {}
    if key in options:
        return options[key]
    from apex.services.plugins import option_model

    try:
        field = option_model("update_strategies", section["name"]).model_fields.get(key)
    except (KeyError, ApexError):
        return None
    if field is None or field.is_required():
        return None
    return field.get_default(call_default_factory=True)


def match_strategies(facts: PlanFacts, proposal: StudyProposal) -> tuple[StudyProposal, list[str]]:
    """Give each compared arm's strategy the case's :data:`MATCHED_STRATEGY_OPTIONS`.

    An arm whose strategy (given, or its method's default as ``default_strategy`` names
    it) has the option and does not set it itself runs with the case's value (given, or the
    case's strategy's default) when the case's strategy has it too. The arm keeps its own
    strategy and every other setting: each algorithm stays its own base; only a
    setting both arms take is made equal, as optimizers' shared options are
    (``optimization_advice.match_arms``). A value the arm's strategy refuses is left as it
    was, and so are the case's own algorithm and engines' arms. Returns the proposal and
    what was changed, for the assistant to state ("matched").
    """
    from apex.domain.config import PluginSection
    from apex.services.compatibility import default_strategy
    from apex.services.plugins import option_model

    # The reference is what the case's own arm runs, when the study has one: a method entry
    # replaces every algorithm field, so an entry of the case's method without a
    # strategy runs the method's default, not the case's strategy (the review's finding).
    own_arm = next((e for e in proposal.methods.values()
                    if not e.external and _case_own(facts, e)), None)  # fmt: skip
    ours: Mapping[str, Any] | None
    if own_arm is not None:
        given_own = own_arm.strategy
        ours = (default_strategy(own_arm.name, own_arm.options) if given_own is None
                else {"name": given_own.name, "options": given_own.options})  # fmt: skip
    else:
        case = facts.case_method.get("strategy")
        ours = case if isinstance(case, Mapping) else None
        if ours is None and facts.method is not None:
            ours = default_strategy(facts.method, facts.case_method.get("options"))
    if ours is None:
        return proposal, []
    methods: dict[str, MethodEntry] = {}
    changes: list[str] = []
    for label, entry in proposal.methods.items():
        given = entry.strategy
        theirs: dict[str, Any] | None = (
            None
            if entry.external or _case_own(facts, entry)
            else default_strategy(entry.name, entry.options)
            if given is None
            else {"name": given.name, "options": dict(given.options)}
        )
        if theirs is None or not isinstance(theirs.get("name"), str):
            methods[label] = entry
            continue
        name: str = theirs["name"]
        own: dict[str, Any] = dict(theirs.get("options") or {})
        options = dict(own)
        for key in MATCHED_STRATEGY_OPTIONS:
            if given is not None and key in given.options:
                continue  # the arm's own choice
            value, before = _strategy_value(ours, key), _strategy_value(theirs, key)
            if value is None or before is None or value == before:
                continue
            try:
                option_model("update_strategies", name).model_validate({**options, key: value})
            except (ValidationError, KeyError, ApexError):
                continue
            options[key] = value
            changes.append(f"{label}: {name} {key} {before!r} -> {value!r}, as the "
                           "case's algorithm")  # fmt: skip
        if options != own:
            # Only what was given: TOML holds no null (diagnostics unset stays unset).
            kept = (
                {}
                if given is None or given.diagnostics is None
                else {"diagnostics": given.diagnostics}
            )
            strategy = PluginSection(name=name, options=options, **kept)
            entry = entry.model_copy(update={"strategy": strategy})
        methods[label] = entry
    if not changes:
        return proposal, []
    return proposal.model_copy(update={"methods": methods}), changes


#: What makes a fidelity level coarse, per simulator: the level's own model, among
#: ``services.composition.LEVEL_SIMULATOR_KEYS``. A level without one runs the fine
#: model; a simulator not listed has no coarser models.
COARSE_LEVEL_KEYS = {
    "opm_flow": "upscale (the grid coarsened) or deck_template_file (a coarse deck)",
    "eclipse": "upscale (the grid coarsened) or deck_template_file (a coarse deck)",
    "linear": "forward_file or matrix (the level's own operator G)",
}


def _multilevel(name: str) -> bool:
    """Whether a method plugin splits its ensemble into fidelity levels."""
    try:
        return getattr(methods.factory(name), "provides_levels", False) is True
    except (UnknownPluginError, KeyError):
        return False


def _coarse_model(simulator: str) -> str:
    """Say what makes a level coarse on ``simulator``, or that it has no coarser models."""
    keys = COARSE_LEVEL_KEYS.get(simulator)
    if keys is None:
        return f"{simulator} has no coarser models, so every level runs the fine one"
    return f"a coarse level names its model, on {simulator}: {keys}"


def _case_own(facts: PlanFacts, entry: MethodEntry) -> bool:
    """Whether an arm is the case's own algorithm as configured (not the study's design)."""
    own = facts.case_method
    return entry.name == own.get("name") and (entry.options or {}) == (own.get("options") or {})


def level_problems(facts: PlanFacts, proposal: StudyProposal) -> list[str]:
    """Return why a multilevel arm's levels are no multilevel design, in one message each.

    A multilevel arm needs at least two levels (a reported issue, #232): one level is ES-MDA
    on the hybrid update, so the study would not compare a multilevel design. The study's
    validation names a level's missing keys one at a time; this states the whole format,
    the case's ensemble size and what makes a level coarse on the case's simulator at once.
    """
    problems = []
    n = facts.members
    for label, entry in proposal.methods.items():
        # The case's own design is the case's (the method takes one level), not the study's.
        if entry.external or not _multilevel(entry.name) or _case_own(facts, entry):
            continue
        levels = (entry.options or {}).get("levels")
        if isinstance(levels, list) and len(levels) >= 2:
            continue
        what = ("has no levels" if not isinstance(levels, list) or not levels else
                "has one level, which is ES-MDA on the hybrid update, not a multilevel "
                "design")  # fmt: skip
        if n is not None and n >= 4:
            size = f"the case's {n}"
            example = (f"; e.g. levels = [{{ members = {n - n // 2}, weight = 0.5 }}, "
                       f"{{ members = {n // 2}, weight = 0.5 }}]")  # fmt: skip
        else:
            size, example = "[prior] ensemble_size", ""
        problems.append(
            f"methods {label!r} ({entry.name}) {what}: give options.levels, at least two "
            f"tables {{ members = N_l, weight = w_l }}, coarsest first, each of at least 2 "
            f"members, adding up to {size}{example}; {_coarse_model(facts.simulator)} (a level "
            "without its own model runs the fine one)"
        )
    return problems


def _with_default_strategy(entry: dict[str, Any]) -> dict[str, Any]:
    """Return a method entry that names its update strategy, its method's default if unset.

    A study's method entry replaces the case's algorithm fields, so an arm with
    no strategy runs its method's default, which a draft did not show: the assistant then
    misdescribed it as the case's (reported issues #225, #231). The default is named, never
    the case's strategy put in (each algorithm is its own base, the user's rule of
    2026-10-01); ``method_differences`` says where it differs from the case's. Another
    engine's arm takes no strategy.
    """
    if entry.get("strategy") is not None or entry.get("engine", "apex") != "apex":
        return entry
    from apex.services.compatibility import default_strategy

    section = default_strategy(str(entry["name"]), entry.get("options"))
    return entry if section is None else {**entry, "strategy": section}


# ---------------------------------------------------------------------- rules


def rules(facts: PlanFacts, goal: str, thresholds: PlannerSection | None = None) -> StudyProposal:
    """Return the rules' plan: a baseline, and localization if the case has none.

    Replicates are as many as the budget allows, capped by ``max_replicates``, never fewer
    than one (a plan over budget is then flagged by :meth:`Planner.check`).
    """
    from apex.services.plugins import takes_localization

    t = thresholds or PlannerSection()
    variants = [VariantProposal(name="baseline", patch={}, rationale="the case as configured")]
    if ert_localization_goal(facts, goal) and ert_localization_obstacle(facts) is None:
        return _ert_localization_rules(facts, goal, t)
    if "ert" in facts.engines and _wants_ert(goal):
        return _ert_rules(facts, goal, t)
    small: list[VariantProposal] = []
    # CHOP refuses any localization but its own components' (#324).
    refused = not takes_localization(facts.method)
    if facts.localization is None and not refused:
        variants += _localization_variants(facts, goal)
        small = _smaller_ensemble(facts, goal, variants)
    both = len(variants) + len(small)
    if (
        small
        and both <= facts.max_variants
        and facts.max_cells is not None
        and facts.max_cells >= 2 * both
    ):
        # Every arm at both sizes, with paired replicates, or the case's size alone: some
        # arms at one size only answer neither question (a reported issue, #246).
        variants += small
    # Never more arms than a plan may have (the last localizations go first), or the
    # rules' own plan is refused where the owner lowered the limit (#318).
    left_out = [v.name for v in variants[facts.max_variants :]]
    variants = variants[: facts.max_variants]
    cells = facts.max_cells if facts.max_cells is not None else len(variants)
    if facts.max_cells is not None and len(variants) > 2 and cells < 2 * len(variants):
        # Paired replicates before breadth: drop the later localizations first (with an
        # unknown cost there is no budget to trim to).
        variants = variants[: max(2, cells // 2)]
    replicates = max(1, min(t.max_replicates, cells // len(variants)))
    if cells < len(variants):
        variants = variants[:1]  # not even one replicate of each: the baseline alone
        replicates = 1
    metrics = (["rmse:all"] if facts.synthetic else []) + ["normalized_data_mismatch:all"]
    if facts.has_validation:
        metrics.append("cv_normalized_data_mismatch:all")
    return StudyProposal(
        name=f"{facts.case}_plan",
        hypothesis=_rules_hypothesis(
            facts.case,
            variants,
            facts.localization or _own_localization(facts),
            refused=refused,
            limited=bool(left_out) and (facts.max_cells is None or cells > 1),
        ),
        variants=variants,
        replicates=replicates,
        metrics=metrics,
        reasoning=(
            f"rules: the baseline{' and adaptive localization' if len(variants) > 1 else ''}"
            f"{' at two ensemble sizes' if any(_SMALL in v.name for v in variants) else ''}, "
            f"with {replicates} paired replicate(s) within the budget of "
            f"{facts.budget_simulator_runs} simulator runs ({facts.runs_per_cell} per run)"
            + (
                f"; left out by [agents.planner] max_variants = {facts.max_variants}: "
                + ", ".join(left_out)
                if left_out
                else ""
            )
        ),
    )


def _rules_hypothesis(
    case: str,
    variants: Sequence[VariantProposal],
    localization: str | None,
    *,
    limited: bool = False,
    refused: bool = False,
) -> str:
    """Say what the rules' study of variants compares (never the goal's question: H32).

    The goal may ask something this design does not test (the release tester's H32: a goal
    comparing ES-MDA with GIES was printed as the hypothesis of baseline against adaptive
    localization), so the hypothesis names the variants written, and says why the baseline
    is alone when it is.
    """
    if len(variants) == 1:
        why = (
            f"it already has localization ({localization}), so the rules have no variant to compare"
            if localization is not None
            else "its method takes no [method.localization], so the rules have no variant to "
            "compare"
            if refused
            else "[agents.planner] max_variants allows no second variant"
            if limited
            else "not even one replicate of a second variant fits the budget"
        )
        return f"The case {case} as configured, {variants[0].name} alone: {why}"
    others = ", ".join(v.name for v in variants[1:])
    return f"Compares {variants[0].name} (the case {case} as configured) with {others}"


#: A comparison word that makes one sentence compare the algorithms it names, even one
#: besides the case's ("Compare this case with GIES", "this case vs. GIES"). ``against``
#: counts only before an algorithm (:func:`_cues`): "protect GIES against ensemble collapse"
#: compares nothing.
STRICT_CUES = re.compile(
    r"\b(?:compar\w*|versus|vs\b|against|better\s+than|benchmark\w*)", re.IGNORECASE
)
#: Words that, with two or more algorithms named in the same sentence, make it a comparison
#: ("Which is better, ES-MDA or GIES?"). Plain "and" lists ("We tried GIES and LM-EnRML last
#: year"), so it is no cue on its own.
LOOSE_CUES = re.compile(
    r"\b(?:compar\w*|versus|vs\b|against|better|best|benchmark\w*|which|or|relative\s+to)\b",
    re.IGNORECASE,
)
#: Words after which an algorithm is left out of every comparison: "not GIES".
NEGATIONS = frozenset({"no", "not", "without"})
_WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")
#: Where a sentence ends: ".", "?", "!" or ";" before a space or the end, except the dots of
#: "vs.", "e.g." and "i.e." ("this case vs. GIES" is one sentence).
_SENTENCE_END = re.compile(r"(?<!\bvs)(?<!e\.g)(?<!i\.e)[.?!;](?=\s|$)", re.IGNORECASE)


@dataclass(frozen=True)
class _Mention:
    """An algorithm named in a goal: its plugin, its sentence, and how it is named."""

    name: str
    sentence: int
    #: "plain"; "negated" (after no/not/without: never an arm); "aside" (possessive or
    #: after "like": an arm only where its sentence has a comparison word).
    kind: str


def _sentences(goal: str) -> list[str]:
    """Split a goal into sentences (:data:`_SENTENCE_END`)."""
    parts, start = [], 0
    for end in _SENTENCE_END.finditer(goal):
        parts.append(goal[start : end.end()])
        start = end.end()
    parts.append(goal[start:])
    return [p for p in parts if p.strip()]


def _method_mentions(goal: str, names: Iterable[str]) -> list[_Mention]:
    """Return the algorithms a goal names, sentence by sentence.

    Names are read as :func:`named_methods` reads them; a wrapper's inner method named after
    it ("CHOP on GIES": GIES is CHOP's) is left out.
    """
    from apex.services.plugins import wrapped

    keys = {_compact(name): name for name in names}
    found: list[_Mention] = []
    for number, text in enumerate(_sentences(goal)):
        words = list(_WORD.finditer(text))
        tokens = [_compact(w.group()) for w in words]
        wrapper_end = -2  # the word index after the last wrapper named
        i = 0
        while i < len(tokens):
            for size in (3, 2, 1):
                name = keys.get("".join(tokens[i : i + size]))
                if name is None or i + size > len(tokens):
                    continue
                before = words[i - 1].group().lower() if i else ""
                beside = tokens[max(i - 1, 0) : i] + tokens[i + size : i + size + 1]
                end = words[i + size - 1].end()
                if name in WORD_METHOD_NAMES and not any(t.startswith("method") for t in beside):
                    pass  # an everyday word ("assimilated"), not the method
                elif before in ("on", "over") and wrapper_end == i - 1:
                    pass  # a wrapper's inner method
                elif before in NEGATIONS:
                    found.append(_Mention(name, number, "negated"))
                elif before == "like" or text[end : end + 2] in ("'s", "\u2019s"):
                    found.append(_Mention(name, number, "aside"))
                else:
                    found.append(_Mention(name, number, "plain"))
                if wrapped("methods", name, {}) is not None:
                    wrapper_end = i + size
                i += size - 1
                break
            i += 1
    return found


def _cues(text: str, cues: re.Pattern[str], names: Iterable[str]) -> bool:
    """Whether a sentence has a comparison word; "against" only before an algorithm."""
    keys = {_compact(name) for name in names}
    for match in cues.finditer(text):
        if match.group().lower() != "against":
            return True
        following = [_compact(w) for w in _WORD.findall(text[match.end() :])[:3]]
        if following and following[0] == "the":
            following = following[1:]
        if any("".join(following[:size]) in keys for size in (1, 2, 3) if following):
            return True
    return False


def requested_methods(text: str, names: Iterable[str]) -> set[str]:
    """Return the methods a user's message asks for: named plainly, not negated or aside.

    "Compare the assimilated method against the case's own algorithm" asks for
    ``assimilated``; "not GIES", "like GIES" and "how well the data are assimilated" ask for
    none (issue #266: the assistant dropped a named method from its plan).
    """
    return {m.name for m in _method_mentions(text, names) if m.kind == "plain"}


def mentions_name(text: str, name: str) -> bool:
    """Whether a text names a method in any way: as an arm, "not X", or a bare word.

    Looser than :func:`named_methods` (a word name counts without "method" beside it): it
    decides only whether a goal still accounts for a method the user asked for (#266).
    """
    tokens = [_compact(w) for w in _WORD.findall(text)]
    key = _compact(name)
    return any(
        "".join(tokens[i : i + size]) == key
        for size in (1, 2, 3)
        for i in range(len(tokens) - size + 1)
    )


def _compared_names(facts: PlanFacts, goal: str) -> tuple[list[str], list[str]]:
    """Return the algorithms a goal compares, and the others it names (not negated)."""
    compared, others, _ = _reading(facts, goal)
    return compared, others


def _reading(facts: PlanFacts, goal: str) -> tuple[list[str], list[str], list[str]]:
    """Return the algorithms a goal compares, the others it names, and its comparing sentences.

    Sentence by sentence (the review of H32's fix): a sentence compares the algorithms it
    names when it names two or more with a :data:`LOOSE_CUES` word, or one besides the
    case's with a :data:`STRICT_CUES` word. A possessive or "like X" name counts only in such
    a sentence; a negated one never; the case's wrapped inner method is the case's.
    """
    from apex.services.plugins import wrapped

    names = facts.plugins.get("methods", [])
    split = wrapped("methods", facts.method, facts.case_method.get("options") or {})
    inner = None if split is None else split[1]
    mentions = [m for m in _method_mentions(goal, names) if m.name != inner]
    sentences = _sentences(goal)
    compared: list[str] = []
    comparing: list[str] = []
    for number, text in enumerate(sentences):
        here = list(dict.fromkeys(m.name for m in mentions
                                  if m.sentence == number and m.kind != "negated"))  # fmt: skip
        several = len(here) >= 2 and _cues(text, LOOSE_CUES, names)
        if several or (set(here) - {facts.method} and _cues(text, STRICT_CUES, names)):
            compared += here
            comparing.append(text)
    compared = list(dict.fromkeys(compared))
    named = list(dict.fromkeys(m.name for m in mentions if m.kind != "negated"))
    others = [n for n in named if n not in compared and n != facts.method]
    return compared, others, comparing


def comparison_arms(facts: PlanFacts, goal: str) -> dict[str, MethodEntry]:
    """Return the algorithms a goal compares, as complete method entries.

    See :func:`_compared_names`. The case's own algorithm is an arm as configured
    (``case_method``), every other its own base with its own defaults, never the case's
    settings patched in. Empty when the goal compares no algorithm besides the case's.
    """
    compared, _ = _compared_names(facts, goal)
    others = sorted(set(compared) - {facts.method})
    if not others:
        return {}
    arms = {facts.method: MethodEntry.model_validate(facts.case_method)}
    arms.update({name: MethodEntry(name=name) for name in others})
    return arms


def goal_methods(facts: PlanFacts, goal: str) -> set[str]:
    """Return the algorithms a goal names and does not leave out ("not GIES" is left out)."""
    compared, others = _compared_names(facts, goal)
    return set(compared) | set(others)


def unread_methods(facts: PlanFacts, goal: str) -> list[str]:
    """Return the algorithms a goal names besides the case's, but compares in no sentence.

    The rules' reading is deliberately simple; a miss is never silent: the plan warns
    (:func:`missed_comparison_warning`).
    """
    compared, others = _compared_names(facts, goal)
    return [] if set(compared) - {facts.method} else others


def missed_comparison_warning(facts: PlanFacts, goal: str, *, by_model: bool = False) -> str | None:
    """Return the warning of a goal naming algorithms the planned study does not compare.

    The rules' reading is named only where the rules planned (``by_model`` false); a plan
    the model chose is described as it is (the final review of H32's fix, m1).
    """
    missed = unread_methods(facts, goal)
    if not missed:
        return None
    if by_model:
        return f"the plan compares no methods, though the goal names {', '.join(missed)}"
    return (
        f"the goal names {', '.join(missed)}, but the rules did not read a comparison of "
        f"methods; ask 'compare {facts.method} with {missed[0]}' for one"
    )


#: Auxiliary techniques a comparing sentence may also ask about, which a comparison of
#: methods (one variant each) does not plan (the final review of H32's fix, m2).
AUXILIARY_WORDS = re.compile(r"\b(?:locali[sz]\w*|taper\w*|damping|inflation)\b", re.IGNORECASE)


def dropped_auxiliaries_warning(facts: PlanFacts, goal: str, proposal: StudyProposal) -> str | None:
    """Return the warning of a comparison of methods that leaves out the goal's auxiliaries.

    A sentence that compares methods and also names localization (or a damping scheme,
    inflation) asks more than a study of method arms with their case's settings answers;
    the methods x variants design is not built, it is said (the final review of H32's fix).
    """
    if not proposal.methods or any(v.patch for v in proposal.variants):
        return None
    _, _, comparing = _reading(facts, goal)
    words = sorted({m.group().lower() for t in comparing for m in AUXILIARY_WORDS.finditer(t)})
    if not words:
        return None
    return (
        f"the goal's comparison also names {', '.join(words)}, which was not planned: the "
        "study compares the methods only, each with the case's own settings; ask for it as "
        "variants, or plan it separately"
    )


#: A comparison with fewer replicates than this can hardly tell its arms' difference from
#: seed noise (#276, 2026-11-02: one seed compared two damping schemes); warned, not refused.
MIN_COMPARISON_REPLICATES = 3


def design_warnings(proposal: StudyProposal) -> list[str]:
    """Return what may keep a planned comparison from answering its question (none refused).

    Too few replicates of a study comparing two or more methods or variants (as the
    assistant warns, #276).
    """
    groups = max(len(proposal.methods), 1) * len(proposal.variants)
    if groups < 2 or proposal.replicates >= MIN_COMPARISON_REPLICATES:
        return []
    return [
        f"{proposal.replicates} replicate(s): a difference between the arms may be seed "
        f"noise; {MIN_COMPARISON_REPLICATES} or more tell it apart better"
    ]


def _comparison_proposal(
    facts: PlanFacts, arms: Mapping[str, MethodEntry], replicates: int, source: str,
    cost: int | None = None, arm_costs: Mapping[str, int | None] | None = None,
    matched: Sequence[str] = (),
) -> StudyProposal:  # fmt: skip
    """Return the rules' study comparing ``arms`` (one variant: each arm as given).

    ``arm_costs`` (simulator runs of one replicate per arm) are stated in the hypothesis:
    each algorithm runs to its own budget in updates, so "the same budget" is
    not the same cost (the review of H32's fix).
    """
    labels = [f"{label} ({entry.name})" if label != entry.name else label
              for label, entry in arms.items()]  # fmt: skip
    metrics = (["rmse:all"] if facts.synthetic else []) + ["normalized_data_mismatch:all"]
    if facts.has_validation:
        metrics.append("cv_normalized_data_mismatch:all")
    per = "" if cost is None else f" of {cost} simulator runs each"
    costs = ""
    if arm_costs and all(c is not None for c in arm_costs.values()):
        listed = ", ".join(f"{label} {c}" for label, c in arm_costs.items())
        same = len(set(arm_costs.values())) == 1
        costs = (
            f"; the arms cost the same per replicate ({listed} simulator runs)"
            if same
            else f"; the arms' costs per replicate differ: {listed} simulator runs"
        )
    return StudyProposal(
        name=f"{facts.case}_{'_vs_'.join(arms)}"[:80],
        hypothesis=(
            f"Compares the algorithms {', '.join(labels)} on the case {facts.case}, "
            f"each a complete method entry, over {replicates} paired replicate(s), by "
            f"{', '.join(metrics)}{costs}"
        ),
        methods=dict(arms),
        variants=[VariantProposal(name="base", patch={}, rationale="each algorithm as given")],
        replicates=replicates,
        metrics=metrics,
        reasoning=(
            f"rules: {source}; each algorithm is its own complete method entry, "
            f"the case's own as configured; {replicates} paired replicate(s){per} within the "
            f"budget of {facts.budget_simulator_runs} simulator runs"
            + (f"; matched: {'; '.join(matched)}" if matched else "")
        ),
    )


#: The adaptive localizations a localization study compares (each where the method takes
#: it); the method's default comes first.
ADAPTIVE_LOCALIZATIONS = ("adaptive_prior", "adaptive_per_update", "adaptive_projected")


def _localization_variants(facts: PlanFacts, goal: str) -> list[VariantProposal]:
    """Return the localization variants of a case without one.

    The method's adaptive localization; for a goal about localization also the other
    adaptive ones the method takes (a reported issue, #201: a localization study compared
    one default variant). A localization needs an explicit strategy: a case without one
    gets its method's default named in the patch (its own).
    """
    from apex.services.compatibility import accepts_localization, default_strategy

    method = dict(facts.case_method)
    if method.get("strategy") is None:
        strategy = default_strategy(facts.method, method.get("options"))
        if strategy is not None:
            method["strategy"] = strategy
    from apex.services.plugins import REGISTRIES

    first = default_localization(facts.method)
    names = [first]
    if _wants_localization(goal):
        same = REGISTRIES["localizations"].factory  # an alias is its plugin: adaptive, _prior
        names += [n for n in ADAPTIVE_LOCALIZATIONS
                  if same(n) is not same(first) and accepts_localization(method, n)]  # fmt: skip
    # 3/sqrt(N), their default threshold, keeps nothing below 10 members.
    small = facts.members is not None and facts.members < FIXED_THRESHOLD_MIN_MEMBERS
    variants = []
    for name in names:
        patch: dict[str, Any] = {"localization": {"name": name}}
        if small and name in (*ADAPTIVE_LOCALIZATIONS, "adaptive"):
            patch["localization"]["options"] = {"threshold": "universal"}
        if facts.case_method.get("strategy") is None and method.get("strategy") is not None:
            patch["strategy"] = method["strategy"]
        label = "adaptive_localization" if name == first else name
        variants.append(VariantProposal(
            name=label, patch={"method": patch},
            rationale=f"adaptive localization ({name}) against spurious correlations"
            + (f"; threshold = 'universal', since {facts.members} members are too few for the "
               "default 3/sqrt(N)" if "options" in patch["localization"] else ""),
        ))  # fmt: skip
    return variants


#: The name ending of the smaller-ensemble variants of a localization study.
_SMALL = "_small_ensemble"
#: The smallest ensemble the smaller-ensemble variants use.
MIN_SMALL_ENSEMBLE = 10


def _smaller_ensemble(
    facts: PlanFacts, goal: str, arms: list[VariantProposal]
) -> list[VariantProposal]:
    """Return every arm again at half the ensemble, for a localization goal.

    Localization matters most where the ensemble is small (a reported issue, 2026-10-24);
    the caller adds these only when every arm fits at both sizes (#246). None when the goal
    is not about localization, the half would be below :data:`MIN_SMALL_ENSEMBLE`, a
    stored prior fixes the size, or the method's levels do (multilevel ES-MDA's members are
    its levels').
    """
    if not _wants_localization(goal) or facts.members is None:
        return []
    small = facts.members // 2
    prior = facts.configuration.get("prior", {})
    sections = [prior, *(v for v in (prior.get("variables") or {}).values() if isinstance(v, dict))]
    generators = {_generator_name(p.get("generator")) for p in sections}
    levels = (facts.case_method.get("options") or {}).get("levels")
    if small < MIN_SMALL_ENSEMBLE or "file" in generators or prior.get("groups") or levels:
        return []
    size = {"prior": {"ensemble_size": small}}
    return [
        VariantProposal(name=f"{arm.name}{_SMALL}", patch={**arm.patch, **size},
                        rationale=f"{arm.rationale}, at {small} members, where spurious "
                        "correlations are stronger")
        for arm in arms
    ]  # fmt: skip


def _generator_name(generator: Any) -> str | None:  # noqa: ANN401 (JSON values)
    """Return a prior generator's name, given as a name or as a table with ``name``."""
    if isinstance(generator, dict):
        name = generator.get("name")
        return name if isinstance(name, str) else None
    return generator if isinstance(generator, str) else None


def _ert_localization_rules(facts: PlanFacts, goal: str, t: PlannerSection) -> StudyProposal:
    """Return the rules' plan for comparing APEX's and ERT's localization.

    Four ES-MDA methods on APEX's engine, which differ only in the analysis: APEX's approx
    and ERT's ``ert_esmda`` (the references, without localization), APEX's ``adaptive_rows``
    and ERT's ``ert_adaptive`` (the 3/sqrt(N) per-row adaptive localization).
    """
    options = facts.case_method.get("options", {})
    inflation = options.get("inflation") if facts.method == "esmda" else None
    schedule = {"inflation": list(inflation) if isinstance(inflation, list) else [4, 4, 4, 4]}
    analyses = {
        "esmda_approx": ("approx", {"energy": 0.99}),
        "esmda_ert_esmda": ("ert_esmda", {"truncation": 0.99}),
        "esmda_adaptive_rows": ("adaptive_rows", {"energy": 0.99}),
        "esmda_ert_adaptive": ("ert_adaptive", {"truncation": 0.99}),
    }
    entries = {
        label: MethodEntry.model_validate(
            {"name": "esmda", "options": schedule,
             "strategy": {"name": strategy, "options": strategy_options}}
        )
        for label, (strategy, strategy_options) in analyses.items()
    }  # fmt: skip
    # One run is the schedule's forecasts on every member, whatever the case's own method
    # costs (a GIES case's runs_per_cell is not ES-MDA's).
    if facts.members:
        per_run = facts.members * (len(schedule["inflation"]) + 1)
        affordable = facts.budget_simulator_runs // (per_run * len(entries))
    else:  # members unknown: the case's own cost per run
        affordable = (facts.max_cells or len(entries)) // len(entries)
    replicates = max(1, min(t.max_replicates, affordable))
    metrics = (["rmse:all"] if facts.synthetic else []) + ["normalized_data_mismatch:all"]
    return StudyProposal(
        name=f"{facts.case}_apex_vs_ert_localization",
        hypothesis=(
            "APEX's adaptive_rows against ERT's adaptive localization (ert_adaptive), with "
            f"approx and ert_esmda as the unlocalized references, all ES-MDA on {facts.case}"
        ),
        methods=entries,
        variants=[VariantProposal(name="base", patch={}, rationale="each analysis as given")],
        replicates=replicates,
        metrics=metrics,
        reasoning=(
            "rules: ERT's adaptive localization runs as the ES-MDA strategy ert_adaptive (its "
            "own engine has no localization); APEX's counterpart is adaptive_rows, and "
            "approx/ert_esmda are the unlocalized references; energy (APEX) and truncation "
            "(ERT) are the same setting, 0.99 in all four, "
            f"{replicates} paired replicate(s) within the budget of "
            f"{facts.budget_simulator_runs} simulator runs"
        ),
    )


def _ert_rules(facts: PlanFacts, goal: str, t: PlannerSection) -> StudyProposal:
    """Return the rules' plan for a goal about ERT: the case's method against ERT's ES-MDA."""
    options = facts.case_method.get("options", {})
    inflation = options.get("inflation") if facts.method == "esmda" else None
    weights = list(inflation) if isinstance(inflation, list) else [4, 4, 4, 4]
    entries = {
        facts.method: MethodEntry.model_validate(facts.case_method),
        "ert_es_mda": MethodEntry(engine="ert", name="es_mda", options={"weights": weights}),
    }
    cells = facts.max_cells if facts.max_cells is not None else len(entries)
    replicates = max(1, min(t.max_replicates, cells // len(entries)))
    metrics = (["rmse:all"] if facts.synthetic else []) + ["normalized_data_mismatch:all"]
    return StudyProposal(
        name=f"{facts.case}_apex_vs_ert",
        hypothesis=(
            f"APEX's {facts.method} against ERT's ES-MDA (weights {weights}) on the case "
            f"{facts.case}, on the same priors"
        ),
        methods=entries,
        variants=[VariantProposal(name="base", patch={}, rationale="the case as configured")],
        replicates=replicates,
        metrics=metrics,
        reasoning=(
            f"rules: the goal asks about ERT, so APEX's {facts.method} and ERT's ES-MDA "
            f"(weights {weights}) on the same priors, {replicates} paired replicate(s) within "
            f"the budget of {facts.budget_simulator_runs} simulator runs"
        ),
    )


# ---------------------------------------------------------------------- the agent

SYSTEM = (
    "You plan history-matching experiments with APEX. You get facts about one case (its "
    "configuration, what one run costs, the budget, the plugins) and a goal. Propose a study: "
    "variants of the case as JSON merge patches over its configuration (the baseline has "
    "an empty patch), the replicates (seeds per variant; variants are compared paired by "
    "replicate, so two or more give a significance test) and the metrics to compare. Stay "
    "within the budget: methods x variants x replicates x the cost of one run. Use only "
    "plugin names from the facts and option names from get_schema. Never patch run.name, "
    "run.seed or run.output_dir: the study sets them. The algorithm is the base and auxiliary "
    "techniques (localization, the damping scheme [method.damping]: rlmmac or lm) are "
    "variants: to compare algorithms (e.g. esmda and gies), "
    "give each as a complete entry in methods, written from its own schema (case_method only "
    "for the case's own algorithm), and never switch method.name in a variant. Never use "
    "null in a patch. When the goal asks about ERT and facts.engines lists ert, ERT's own "
    'smoothers can be compared as methods with engine = "ert" (name es_mda with options '
    "weights, or ensemble_smoother), beside APEX's; variants that patch [method] do not "
    "apply to them. ERT's engine has no localization: to compare localization in APEX and "
    "ERT, use ES-MDA methods on APEX's engine that differ in strategy: adaptive_rows "
    "(APEX's per-row adaptive localization) against ert_adaptive (ERT's), with approx and "
    "ert_esmda as the unlocalized references (ert_localized is ERT's distance taper)."
)
_RULE = "the planner's rules: baseline and localization within the budget"
_COMPARISON_RULE = (
    "the planner's rules: the algorithms compared, each a complete method entry, "
    "with the replicates the budget allows"
)


@dataclass(frozen=True)
class PlanResult:
    """A planned study.

    Attributes
    ----------
    facts
        What the planner knew.
    proposal
        The accepted proposal (the model's, or the rules').
    spec
        The study it makes.
    validation
        The service's validation of the study (its runs and their plans).
    cost
        Simulator runs the study may take (the sum of its runs' upper bounds).
    within_budget
        Whether ``cost`` fits the budget.
    decided_by, reason, trace
        See :class:`~apex.agents.common.Decision`; ``reason`` also says why proposals
        were refused.
    revisions
        The errors of each refused proposal, in order.
    differences
        What the compared algorithms' arms still differ in besides the algorithm, after
        :func:`method_differences` (a reported issue).
    warnings
        What may keep the study from answering its question (:func:`design_warnings`).
    """

    facts: PlanFacts
    proposal: StudyProposal
    spec: StudySpec
    validation: Validation
    cost: int | None
    within_budget: bool
    decided_by: str
    reason: str | None
    trace: Path
    revisions: tuple[str, ...] = ()
    differences: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    def toml(self, workspace: "Workspace | None" = None, study_dir: Path | None = None) -> str:
        """Return the study as TOML, with the proposal's hypothesis and reasoning.

        With ``workspace`` and ``study_dir`` (the file's folder), its cases are named
        without server paths (:func:`place_cases`).
        """
        spec = self.spec
        if workspace is not None and study_dir is not None:
            spec = place_cases(spec, workspace, study_dir)
        return study_toml(
            spec, self.proposal, self.cost, self.facts.budget_simulator_runs,
            self.decided_by, self.facts.plugins.get("simulators", []),
        )  # fmt: skip


def study_toml(
    spec: StudySpec,
    proposal: StudyProposal,
    cost: int | None,
    budget: int,
    decided_by: str,
    simulators: Sequence[str] = (),
) -> str:
    """Return a planned study as TOML, with the proposal's hypothesis and reasoning.

    ``simulators`` (the registered ones) are listed in the header, for a person to choose.
    """
    from apex.simulation.deck import DECK_SIMULATORS

    document = spec.model_dump(mode="json", exclude_defaults=False)
    decks = [s for s in simulators if s in DECK_SIMULATORS]
    choice = (
        f'# Simulator: [study] simulator = "{spec.study.simulator}"; the deck simulators are '
        f"{', '.join(decks)} (OPM Flow by default; remove the key to run each case's own).\n"
        if spec.study.simulator is not None and decks
        else ""
    )
    header = (
        f"# Planned by APEX's planning agent ({decided_by}).\n"
        f"# Hypothesis: {proposal.hypothesis}\n"
        f"# Reasoning: {proposal.reasoning}\n"
        + "".join(f"# {v.name}: {v.rationale}\n" for v in proposal.variants)
        + choice
        + f"# Cost: at most {cost} simulator runs (budget {budget}).\n\n"
    )
    text = header + tomli_w.dumps(_drop_none(document))
    # TOML has no null: the file must say what was validated, or the launch check (which
    # reads the file) would run something else.
    if StudySpec.model_validate(tomllib.loads(text)) != StudySpec.model_validate(document):
        raise ConfigError(
            f"study {spec.study.name}: its TOML would differ from the validated study "
            "(a null in a patch?)"
        )
    return text


def place_cases(spec: StudySpec, workspace: "Workspace", study_dir: Path) -> StudySpec:
    """Return the study with its cases named as a person reads them, no server paths.

    A case in the workspace is named as the UI shows it (``5Spots/configs/gies.toml``);
    another is named relative to the study file's folder. Both resolve back to the same
    file (:func:`apex.services.study.resolve_case`).
    """
    cases: dict[str, Path] = {}
    for name, path in spec.study.cases.items():
        try:
            cases[name] = Path(workspace.relative(path))
        except ConfigError:  # outside the workspace (WorkspaceError)
            cases[name] = Path(os.path.relpath(path, study_dir))
    return spec.model_copy(update={"study": spec.study.model_copy(update={"cases": cases})})


def null_paths(value: Any, prefix: str = "") -> list[str]:  # noqa: ANN401 (JSON values)
    """Return the dotted paths of ``None`` values in a JSON document."""
    if isinstance(value, dict):
        found = []
        for key, item in value.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            found += [path] if item is None else null_paths(item, path)
        return found
    if isinstance(value, list):
        return [p for i, item in enumerate(value) for p in null_paths(item, f"{prefix}[{i}]")]
    return []


def _drop_none(value: Any) -> Any:  # noqa: ANN401 (JSON values)
    """Remove ``None`` values (TOML has no null)."""
    if isinstance(value, dict):
        return {k: _drop_none(v) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [_drop_none(v) for v in value]
    return value


def _refusal(facts: PlanFacts, obstacles: Sequence[str]) -> str:
    """Say why a comparison asked for cannot be planned, each comparison tried and why."""
    return (
        "the goal asks for a comparison of algorithms that could not be planned within "
        f"the budget of {facts.budget_simulator_runs} simulator runs: "
        f"{'; '.join(obstacles)}. Raise the budget, or lower an arm's cost (fewer "
        "iterations or members); no other study is planned in its place"
    )


class Planner:
    """Plans studies (see the module docstring).

    Parameters
    ----------
    service
        The services (to validate and cost proposals).
    provider
        The model; ``None`` for rules only.
    thresholds
        ``[agents.planner]`` of ``service.toml`` by default.
    settings
        Bounds of each of the model's tasks.
    """

    def __init__(
        self,
        service: ApexService,
        provider: LLMProvider | None,
        *,
        thresholds: PlannerSection | None = None,
        settings: LoopSettings | None = None,
    ) -> None:
        self.service = service
        self.provider = provider
        # The installed advice applies unless thresholds are given.
        self.threshold_advice: list[str] = []
        if thresholds is None:
            thresholds, self.threshold_advice = advise_thresholds(
                "agents.planner", service.jobs.settings.agents.planner, service.root
            )
        self.thresholds = thresholds
        self.settings = settings or LoopSettings(max_turns=6)

    def spec(self, facts: PlanFacts, proposal: StudyProposal) -> StudySpec:
        """Return the study a proposal makes (its budget is the facts').

        Raises
        ------
        pydantic.ValidationError
            If the proposal does not make a valid study (e.g. a patch of run.seed).
        """
        return StudySpec.model_validate({
            "study": {
                "name": proposal.name,
                "replicates": proposal.replicates,
                "metrics": proposal.metrics,
                "budget": {"max_simulator_runs": facts.budget_simulator_runs},
                "annotations": {"planned_by": "apex-planner"},
                "cases": {facts.case: facts.config_file},
                "simulator": study_simulator(proposal.simulator, facts.simulator),
                "methods": {
                    k: _with_default_strategy(v.model_dump(mode="json", exclude_unset=True))
                    for k, v in proposal.methods.items()
                },
                "variants": [{"name": v.name, "patch": v.patch} for v in proposal.variants],
            }
        })  # fmt: skip

    def check(
        self, facts: PlanFacts, proposal: StudyProposal
    ) -> tuple[StudySpec | None, Validation | None, int | None, list[str]]:
        """Hold a proposal to the facts: return its study, validation, cost and errors."""
        errors: list[str] = []
        groups = max(len(proposal.methods), 1) * len(proposal.variants)
        if groups > facts.max_variants:
            errors.append(
                f"{groups} methods x variants; at most {facts.max_variants} "
                "([agents.planner] max_variants)"
            )
        nulls_found = False
        for v in proposal.variants:
            nulls = null_paths(v.patch)
            if nulls:
                nulls_found = True
                errors.append(
                    f"variant {v.name!r} sets {', '.join(nulls)} to null, which a TOML study "
                    "cannot hold: to compare algorithms use methods (complete entries), "
                    "otherwise leave the key out"
                )
        if nulls_found:
            return None, None, None, errors
        # Before the study's validation, which names one missing key of a level at a time
        # (a reported issue, #232: four refusals, then a single level).
        if problems := level_problems(facts, proposal):
            return None, None, None, [*errors, *problems]
        try:
            spec = self.spec(facts, proposal)
        except ValidationError as error:
            errors.extend(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in error.errors())
            return None, None, None, errors
        validation = self.service.validate_study(spec)
        errors.extend(validation.errors)
        costs = [p.max_simulator_runs for p in validation.plans]
        cost = None if not costs or any(c is None for c in costs) else sum(c or 0 for c in costs)
        # The study's own refusal (its budget is this one) says each arm's cost and what
        # fits (a reported issue, #248); this one only when another error hid it.
        refused = any(e.startswith(OVER_BUDGET) for e in validation.errors)
        if cost is not None and cost > facts.budget_simulator_runs and not refused:
            errors.append(
                f"the study may take {cost} simulator runs, over the budget of "
                f"{facts.budget_simulator_runs}: use fewer variants or replicates"
            )
        return spec, validation, cost, errors

    def plan(self, config_file: Path, goal: str, *, budget: int | None = None) -> PlanResult:
        """Plan a study for a case and a goal (see the module docstring)."""
        facts = plan_facts(self.service, config_file, budget=budget, thresholds=self.thresholds)
        recorder = CallRecorder(self.service.root, "planner")
        system, prompt_advice = advise_prompt(SYSTEM, "planner", self.service.root)
        recorder.advice = sorted([*prompt_advice, *self.threshold_advice])
        rule_plan = rules(facts, goal, self.thresholds)
        rule = _RULE
        # A goal comparing algorithms is planned as a comparison by the rules too (the
        # release tester's H32: the rules substituted baseline against localization).
        goal_arms = comparison_arms(facts, goal) if not rule_plan.methods else {}
        goal_obstacle: str | None = None
        if goal_arms:
            fitted, goal_obstacle, _ = self._fit_comparison(
                facts, goal_arms, "the goal compares the algorithms"
            )
            if fitted is not None:
                rule_plan, rule = fitted, _COMPARISON_RULE
            elif self.provider is None:
                # Refused before any decision is recorded: nothing is planned (the review's m4).
                self._refuse(facts, [goal_obstacle or ""], recorder)
        thresholds = self.thresholds.model_dump(mode="json")
        revisions: list[str] = []
        refused: list[StudyProposal] = []
        base_task = (
            f"Goal: {goal}\n\nFacts of the case:\n{facts.model_dump_json(indent=1)}\n\n"
            f"The rules' plan, for reference:\n{rule_plan.model_dump_json(indent=1)}\n\n"
            "Propose the study."
        )
        decision: Decision[StudyProposal] | None = None
        attempts = 1 + self.thresholds.max_revisions if self.provider is not None else 1
        for attempt in range(attempts):
            task = base_task
            if revisions:
                task += (
                    f"\n\nYour previous proposal was refused:\n{revisions[-1]}\n"
                    "Correct it and propose again."
                )
            decision = decide(
                self.service, self.provider, recorder, task=task,
                response_model=StudyProposal, rules=rule_plan, rule=rule,
                thresholds=thresholds, client="planner", settings=self.settings, system=system,
            )  # fmt: skip
            if decision.decided_by != "model":
                break
            spec, validation, cost, errors = self.check(facts, decision.value)
            if not errors and spec is not None and validation is not None:
                differences = self._differences(facts, decision, recorder)
                return self._result(facts, decision, spec, validation, cost, revisions,
                                    differences, goal=goal)  # fmt: skip
            revisions.append("; ".join(errors))
            refused.append(decision.value)
            recorder.record_action(
                f"refused proposal {attempt + 1}: " + revisions[-1], proposal=decision.value
            )
        assert decision is not None
        reason = decision.reason
        # Every revision refused, or some refused and then the model failed (the review's m6):
        # the rules plan, a comparison staying a comparison.
        compared = self._fallback(facts, goal_arms, refused, recorder) if refused else None
        if compared is not None or decision.decided_by == "model":
            fallback = compared or rule_plan
            rule = _COMPARISON_RULE if compared is not None else rule
            reason = f"{len(revisions)} proposal(s) refused; the rules planned" + (
                f" the comparison of {', '.join(fallback.methods)}" if compared else ""
            )
            if decision.decided_by != "model":
                reason += f" (then the model failed: {decision.reason})"
            trace = recorder.record_decision(
                self.provider, task=base_task, decision=fallback, fell_back=True,
                reason=reason, rule=rule, thresholds=thresholds, tool_calls=[],
            )  # fmt: skip
            decision = Decision(fallback, "fallback", reason, trace)
        elif goal_obstacle is not None:
            # The model failed before proposing: the rules' fallback the loop recorded is
            # not planned either.
            self._refuse(facts, [goal_obstacle], recorder, after="the model failed")
        spec, validation, cost, errors = self.check(facts, decision.value)
        if spec is None or validation is None:
            raise ConfigError("the rules' plan is not a valid study: " + "; ".join(errors))
        differences = (
            self._differences(facts, decision, recorder) if rule == _COMPARISON_RULE else ()
        )
        return self._result(
            facts, decision, spec, validation, cost, revisions, differences, goal=goal
        )

    def rules_plan(self, facts: PlanFacts, goal: str) -> tuple[StudyProposal, list[str]]:
        """Return the rules' plan for a goal: the comparison it asks for, else :func:`rules`.

        The assistant's rules path plans with this, so that it reads a goal as the planner
        does (the re-review of H32's fix, m2). Also returns what :func:`match_strategies`
        changed in a comparison's arms, for the assistant to state ("matched").

        Raises
        ------
        PlanningRefused
            If the goal compares algorithms and no comparison of them fits the budget.
        """
        plan = rules(facts, goal, self.thresholds)
        arms = comparison_arms(facts, goal) if not plan.methods else {}
        if not arms:
            return plan, []
        fitted, why, matched = self._fit_comparison(facts, arms, "the goal compares the algorithms")
        if fitted is None:
            raise PlanningRefused(_refusal(facts, [why or ""]))
        return fitted, matched

    def _fit_comparison(
        self, facts: PlanFacts, arms: Mapping[str, MethodEntry], source: str
    ) -> tuple[StudyProposal | None, str | None, list[str]]:
        """Return the comparison of ``arms`` with the replicates the budget allows.

        The arms' strategies take the case's truncation energy where they leave it unset
        (:func:`match_strategies`, as the assistant's drafts do, #256). A study's cost is
        its arms' cost per replicate times the replicates, so one replicate is costed and
        the replicates are as many as fit, capped by ``max_replicates`` (the study's own
        refusal says the same: "To fit: run N replicates"). Returns the proposal, ``None``
        and what :func:`match_strategies` changed; ``(None, why, [])`` when the arms are no
        valid study or one replicate is over the budget.
        """
        labels = ", ".join(arms)
        one, matched = match_strategies(facts, _comparison_proposal(facts, arms, 1, source))
        spec, validation, cost, errors = self.check(facts, one)
        invalid = [e for e in errors if not e.startswith(OVER_BUDGET)]
        if invalid:
            return None, f"{labels}: not a valid study ({'; '.join(invalid)})", []
        if cost is not None and cost > facts.budget_simulator_runs:
            return None, f"{labels}: one replicate takes {cost} simulator runs", []
        fits = facts.budget_simulator_runs // cost if cost else 1
        replicates = max(1, min(self.thresholds.max_replicates, fits))
        arm_costs = self._arm_costs(facts, spec, validation)
        proposal = _comparison_proposal(
            facts, one.methods, replicates, source, cost, arm_costs, matched
        )
        return proposal, None, matched

    def _arm_costs(
        self, facts: PlanFacts, spec: StudySpec | None, validation: Validation | None
    ) -> dict[str, int | None] | None:
        """Return each method arm's simulator runs per replicate, by its cells' run ids.

        A run's plan is found by the run id of its cell's configuration (``run_id``), never
        by the order of the plans (the re-review's m3). ``None`` when a cell's plan is not
        found (another engine's arm, an invalid cell).
        """
        from apex.services.identity import run_id
        from apex.services.study import expand

        if spec is None or validation is None:
            return None
        by_id = {p.run_id: p.max_simulator_runs for p in validation.plans}
        cells = expand(spec, self.service.root, Path(facts.config_file).parent)
        costs: dict[str, int | None] = {}
        for cell in cells:
            key = run_id(cell.config)
            if cell.method is None or cell.engine is not None or key not in by_id:
                logger.debug(
                    "planner: no per-arm costs: cell %s has no plan of its own (run %s)",
                    cell.label, key,
                )  # fmt: skip
                return None
            runs, before = by_id[key], costs.get(cell.method, 0)
            costs[cell.method] = None if runs is None or before is None else before + runs
        return costs or None

    def _fallback(
        self,
        facts: PlanFacts,
        goal_arms: Mapping[str, MethodEntry],
        refused: Sequence[StudyProposal],
        recorder: CallRecorder,
    ) -> StudyProposal | None:
        """Return the comparison to plan after proposals were refused.

        A comparison stays a comparison (H32): the model's latest refused design with two
        or more method arms first (refused for its budget, it fits with fewer replicates),
        then the algorithms the goal names. ``None`` when nothing was to be compared (the
        rules' study of variants plans); a comparison that cannot be planned is refused
        (:meth:`_refuse`), never replaced by another study.
        """
        candidates: list[tuple[dict[str, MethodEntry], str]] = []
        for proposal in reversed(refused):
            if len(proposal.methods) >= 2:
                source = (
                    "the model's refused design's algorithms, with the replicates the budget allows"
                )
                candidates.append((dict(proposal.methods), source))
        if goal_arms:
            candidates.append((dict(goal_arms), "the goal names the algorithms"))
        if not candidates:
            return None
        obstacles: list[str] = []
        seen: list[dict[str, MethodEntry]] = []
        for arms, source in candidates:
            if arms in seen:
                continue
            seen.append(arms)
            fitted, why, _ = self._fit_comparison(facts, arms, source)
            if fitted is not None:
                return fitted
            if why is not None and why not in obstacles:
                obstacles.append(why)
        self._refuse(facts, obstacles, recorder)

    def _refuse(
        self,
        facts: PlanFacts,
        obstacles: Sequence[str],
        recorder: CallRecorder,
        *,
        after: str | None = None,
    ) -> NoReturn:
        """Refuse a comparison that cannot be planned, rather than plan another study.

        ``obstacles`` name each comparison tried (its arms) and why it could not be planned.
        Nothing is planned, so the refusal is recorded as an action, and no decision of a
        study is (the review's m4); ``after`` says what happened before (the model failed,
        after the loop had recorded its fallback).

        Raises
        ------
        PlanningRefused
            Always, saying why each comparison tried could not be planned.
        """
        message = _refusal(facts, obstacles)
        recorder.record_action(
            "refused: " + message, obstacles=list(obstacles), planned=None, after=after
        )
        raise PlanningRefused(message)

    def _differences(
        self, facts: PlanFacts, decision: Decision[StudyProposal], recorder: CallRecorder
    ) -> tuple[str, ...]:
        """Record how the model's compared algorithms differ from the case (a reported issue)."""
        differences = method_differences(facts, decision.value) if decision.value.methods else []
        if differences:
            recorder.record_action(
                "the compared algorithms differ from the case besides the algorithm",
                differences=differences,
            )
        return tuple(differences)

    def _result(
        self,
        facts: PlanFacts,
        decision: Decision[StudyProposal],
        spec: StudySpec,
        validation: Validation,
        cost: int | None,
        revisions: list[str],
        differences: tuple[str, ...] = (),
        *,
        goal: str,
    ) -> PlanResult:
        within = cost is not None and cost <= facts.budget_simulator_runs and validation.valid
        warnings = design_warnings(decision.value)
        by_model = decision.decided_by == "model"
        if not decision.value.methods and (
            missed := missed_comparison_warning(facts, goal, by_model=by_model)
        ):
            warnings.append(missed)
        if dropped := dropped_auxiliaries_warning(facts, goal, decision.value):
            warnings.append(dropped)
        return PlanResult(
            facts, decision.value, spec, validation, cost, within, decision.decided_by,
            decision.reason, decision.trace, tuple(revisions), differences, tuple(warnings),
        )  # fmt: skip


def submit(
    service: ApexService,
    study_file: Path,
    *,
    confirm: Callable[[str], bool] | None,
    client: str = "planner",
    model: str | None = None,
    approval_token: str | None = None,
) -> dict[str, Any]:
    """Submit a planned study through the tools, once a person agrees.

    Returns what happened: ``submitted`` (with the job), ``pending`` (the approval token a
    person must approve with ``apex approve``, then submit again with ``approval_token``),
    ``declined`` or ``refused`` (with the tools' error).
    """
    # Not confined to the tool clients' folders: the owner named the study at the terminal
    # (`apex agent plan CONFIG --submit`) and confirms the submission.
    session = ToolSession(service, client=client, model=model, confined=False)
    recorder = CallRecorder(service.root, "planner")
    if approval_token is not None:
        # An approved token from an earlier, pending submission; submit_study checks it
        # against this exact study (and refuses it if still pending or used).
        if confirm is None or not confirm(f"Submit study {study_file} with the approved token?"):
            recorder.record_action("declined: not submitted", study_file=str(study_file))
            return {"outcome": "declined"}
        return _submit(session, recorder, study_file, approval_token)
    checked = call("validate", {"config_file": str(study_file)}, session)
    if not checked["ok"]:
        recorder.record_action("refused: validation failed", result=checked)
        return {"outcome": "refused", "error": checked.get("error"), "hint": checked.get("hint")}
    result = checked["result"]
    token = result.get("approval_token")
    if not result.get("valid", True) or token is None:
        recorder.record_action("refused: the study is not valid", result=result)
        return {"outcome": "refused", "error": result.get("errors")}
    if result.get("approval") == "pending":
        recorder.record_action("pending approval", token=token)
        return {"outcome": "pending", "approval_token": token, "next": result.get("next")}
    runs = result.get("max_simulator_runs")
    question = f"Submit study {study_file} (at most {runs} simulator runs)?"
    if confirm is None or not confirm(question):
        recorder.record_action("declined: not submitted", study_file=str(study_file))
        return {"outcome": "declined"}
    return _submit(session, recorder, study_file, token)


def _submit(
    session: ToolSession, recorder: CallRecorder, study_file: Path, token: str
) -> dict[str, Any]:
    submitted = call(
        "submit_study", {"study_file": str(study_file), "approval_token": token}, session
    )
    if not submitted["ok"]:
        recorder.record_action("refused by submit_study", result=submitted)
        return {"outcome": "refused", "error": submitted.get("error")}
    recorder.record_action("submitted", result=submitted["result"])
    return {"outcome": "submitted", **submitted["result"]}
