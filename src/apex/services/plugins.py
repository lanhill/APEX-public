"""Capability discovery: every registered plugin, with the schema of its options.

Option schemas come from each factory's typed signature (APEX is strict-mypy, so every
option is annotated): the parameters become a strict pydantic model, whose JSON Schema
clients read and against which a configuration's options are checked before a run.
Parameters that APEX supplies itself (e.g. a method's state bounds) are listed apart. The
options of core's geophysical surveys are typed by the configuration instead and listed from
its models (:data:`_TYPED_OPTIONS`).

Each option that can hold a string declares what it names (``core.options``);
:func:`option_roles` returns those declarations for the service's ``[policy]``, with the
options the composition reads itself before it builds the plugin (:data:`COMPOSED`).
"""

import dataclasses
import inspect
import json
import re
import typing
from collections.abc import Callable, Mapping
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, create_model
from pydantic.errors import PydanticSchemaGenerationError, PydanticUserError

import apex.services.composition  # noqa: F401  (registers every built-in plugin)
from apex.algorithms.data_assimilation.registries import (
    chop_components,
    damping_schemes,
    gmac_constraint_metrics,
    gmac_constraints,
    gmac_norms,
    gmac_transforms,
    localizations,
    methods,
    update_strategies,
)
from apex.algorithms.field_operators import field_operators
from apex.algorithms.geophysics.registries import (
    avo_attributes,
    displacement_kernels,
    petro_elastic_models,
    reflectivity,
)
from apex.algorithms.optimization import objectives, optimizers, response_objectives, step_rules
from apex.core import plugins
from apex.core.audience import audience
from apex.core.errors import PluginError
from apex.core.geophysics import geophysical_surveys
from apex.core.options import INPUT, TEXT, Role, role_of
from apex.core.registry import Registry
from apex.core.surrogates import capabilities_of, serves
from apex.domain.config import HistoryMatchConfig, PluginSection, survey_options
from apex.domain.optimization import OptimizationConfig
from apex.domain.services import PluginInfo

#: The registries clients can configure, by the name used in schemas and errors.
REGISTRIES: dict[str, Registry[Any]] = {
    "methods": methods,
    "update_strategies": update_strategies,
    "localizations": localizations,
    "damping_schemes": damping_schemes,
    "gmac_transforms": gmac_transforms,
    "gmac_norms": gmac_norms,
    "gmac_constraints": gmac_constraints,
    "gmac_constraint_metrics": gmac_constraint_metrics,
    "priors": plugins.priors,
    "simulators": plugins.simulators,
    "executors": plugins.executors,
    "data_transforms": plugins.data_transforms,
    "parameterizations": plugins.parameterizations,
    "model_error_models": plugins.model_error_models,
    # observed field data computed from a run's states, `[[field_responses]]`.
    "field_operators": field_operators,
    "metrics": plugins.metrics,
    "stopping_rules": plugins.stopping_rules,
    "forecast_scores": plugins.forecast_scores,
    "optimizers": optimizers,
    "objectives": objectives,
    "response_objectives": response_objectives,
    "step_rules": step_rules,
    "figures": plugins.figures,
    "figure_presets": plugins.figure_presets,
    # the geophysical forward models' parts, configured with a geophysics
    # simulator (phase 2).
    "petro_elastic_models": petro_elastic_models,
    "reflectivity": reflectivity,
    "avo_attributes": avo_attributes,
    # Phase 3: seafloor displacement's kernels.
    "displacement_kernels": displacement_kernels,
    # The kinds of `[[geophysics.data]]` (core's avo, gravity, seafloor_displacement, and
    # other packages' by entry points apex.geophysical_surveys).
    "geophysical_surveys": geophysical_surveys,
    # CHOP's hyper-parameter components, `[method.options] components`.
    "chop_components": chop_components,
    # the case-converter's and the geomodeler's skills, and the variogram
    # estimators the geomodeler fits hard data with (`[agents.geomodeler] estimator`).
    "converter_skills": plugins.converter_skills,
    "geomodeling_skills": plugins.geomodeling_skills,
    "variogram_estimators": plugins.variogram_estimators,
    # What an agent running simulations knows of each simulator and technique; registered
    # by other packages' entry points (apex.simulation_skills).
    "simulation_skills": plugins.simulation_skills,
    # fitted models standing in for a simulator stack; registered by other
    # packages' entry points (apex.surrogate_models).
    "surrogate_models": plugins.surrogate_models,
    # a surrogate build's design plans, core's and adaptive ones (entry points
    # apex.surrogate_designs).
    "surrogate_designs": plugins.surrogate_designs,
    # readers of a simulated case's state, by simulator name (entry points
    # apex.case_state_readers); the services choose them, configurations name none.
    "case_state_readers": plugins.case_state_readers,
}

#: The workflow each registry serves, for front ends that group plugins (the web UI).
WORKFLOWS: dict[str, str] = {
    **dict.fromkeys(
        (
            "methods",
            "update_strategies",
            "localizations",
            "damping_schemes",
            "gmac_transforms",
            "gmac_norms",
            "gmac_constraints",
            "gmac_constraint_metrics",
            "priors",
            "data_transforms",
            "parameterizations",
            "model_error_models",
            "field_operators",
            "metrics",
            "stopping_rules",
            "chop_components",
        ),
        "history_matching",
    ),
    **dict.fromkeys(
        ("converter_skills", "geomodeling_skills", "variogram_estimators"), "case_building"
    ),
    "forecast_scores": "prediction",
    **dict.fromkeys(
        ("optimizers", "objectives", "response_objectives", "step_rules"), "optimization"
    ),
    "simulators": "simulation",
    "executors": "simulation",
    "simulation_skills": "simulation",
    "surrogate_models": "simulation",
    "surrogate_designs": "simulation",
    "case_state_readers": "simulation",
    **dict.fromkeys(
        (
            "petro_elastic_models",
            "reflectivity",
            "avo_attributes",
            "displacement_kernels",
            "geophysical_surveys",
        ),
        "simulation",
    ),
    "figures": "reporting",
    "figure_presets": "reporting",
}

#: Plugins that serve another workflow than their registry's: the control maps of
#: optimizations are ``parameterizations``, as history matching's are.
PLUGIN_WORKFLOWS: dict[tuple[str, str], str] = {
    ("parameterizations", "control_schedule"): "optimization",
    ("parameterizations", "control_scaling"): "optimization",
}

#: Parameters the composition supplies (not settable in a configuration's options).
SUPPLIED: dict[str, frozenset[str]] = {
    "methods": frozenset(
        {
            "strategy",
            "lower_bounds",
            "upper_bounds",
            "schedule",
            "max_iterations",
            "inner_method",
            "block_sizes",
        }
    ),
    "update_strategies": frozenset({"localization", "state_variables", "property_map"}),
    "localizations": frozenset({"block_sizes", "variable_names"}),
    "executors": frozenset({"pools"}),
    # A reader opens the case the services give it.
    "case_state_readers": frozenset({"case"}),
    # A survey is built from its `[[geophysics.data]]` entry and what the composition built
    # for it; core's kinds' options are typed by the configuration, a plugin's are its own.
    "geophysical_surveys": frozenset({"datum", "context"}),
}


#: Options the composition reads itself and does not pass on (``services/composition.py``):
#: a file it loads into the plugin's array, and the key of that array in the file.
COMPOSED: dict[str, dict[str, Role]] = {
    # A wrapping method's (CHOP) inner method, built by the composition.
    "methods": {"inner": TEXT},
    "metrics": {"actnum_file": INPUT, "actnum_key": TEXT},
    "priors": {"mean_file": INPUT, "mean_key": TEXT},
    "data_transforms": {"mask_file": INPUT, "mask_key": TEXT},
}


def _parameters(factory: Callable[..., object]) -> list[inspect.Parameter]:
    target = factory.__init__ if inspect.isclass(factory) else factory
    try:
        # include_extras keeps Annotated's roles; pydantic ignores them.
        hints = typing.get_type_hints(target, include_extras=True)
    except (NameError, TypeError):
        hints = {}
    result = []
    for parameter in inspect.signature(factory).parameters.values():
        if parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD):
            continue
        annotation = hints.get(parameter.name, parameter.annotation)
        result.append(parameter.replace(annotation=annotation))
    return result


def option_model(registry: str, name: str) -> type[BaseModel]:
    """Return the strict model of a plugin's configurable options.

    Raises
    ------
    KeyError
        If the registry is unknown.
    PluginError
        If the plugin is unknown.
    """
    factory = REGISTRIES[registry].factory(name)
    supplied = SUPPLIED.get(registry, frozenset())
    fields: dict[str, Any] = {}
    for parameter in _parameters(factory):
        if parameter.name in supplied:
            continue
        annotation = (
            Any if parameter.annotation is inspect.Parameter.empty else parameter.annotation
        )
        default = ... if parameter.default is inspect.Parameter.empty else parameter.default
        fields[parameter.name] = (annotation, default)
    if registry == "methods" and "inner_method" in {p.name for p in _parameters(factory)}:
        # A wrapper (CHOP) takes its wrapped method by name; the composition builds it.
        fields["inner"] = (
            Annotated[str, TEXT],
            Field(default="gies", description="The wrapped method's name (its options follow)."),
        )
    config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)
    model: type[BaseModel] = create_model(f"{registry}.{name}", __config__=config, **fields)
    return model


#: Registries of which some plugins' options are typed by the configuration, not named by the
#: factory's signature: the model of a plugin's options, or ``None`` (the signature's).
_TYPED_OPTIONS: dict[str, Callable[[str], type[BaseModel] | None]] = {
    "geophysical_surveys": survey_options,
}


#: A citation of a decision record in a description: "".
_DECISION = re.compile(r" \(ADR [^)]*\)")


def _listed_options(registry: str, name: str) -> dict[str, Any]:
    """Return the JSON Schema of the options a user may write for a plugin.

    :func:`option_model`'s, but for a plugin whose options the configuration types: its
    signature names none, so the list would say that it takes no options. Only the list
    reads this: the checks and the policy keep to :func:`option_model`, since the
    configuration has validated the typed ones.
    """
    typed_by = _TYPED_OPTIONS.get(registry)
    typed = None if typed_by is None else typed_by(name)
    if typed is None:
        return _schema(option_model(registry, name))
    schema = _schema(typed)
    # The options first: a reader that cuts a long schema loses the nested types' ends, not
    # an option. The classes' docstrings are for developers: a nested type's says what it is
    # in its first sentence.
    nested = {
        key: {**each, "description": _DECISION.sub("", _prose(text).split(". ")[0].rstrip("."))
              + "."} if (text := each.get("description")) else each
        for key, each in schema.get("$defs", {}).items()
    }  # fmt: skip
    return {
        "title": f"{registry}.{name}",
        "type": "object",
        "required": schema.get("required", []),
        "properties": schema["properties"],
        "additionalProperties": schema.get("additionalProperties", False),
        **({"$defs": nested} if nested else {}),
    }


def _schema(model: type[BaseModel]) -> dict[str, Any]:
    try:
        return model.model_json_schema()
    except (PydanticSchemaGenerationError, PydanticUserError, TypeError):
        # A parameter of a type JSON cannot describe (an array, an object): describe the
        # others, and mark these as given by other configuration or in Python only.
        properties: dict[str, Any] = {}
        for field_name, info in model.model_fields.items():
            try:
                one: dict[str, Any] = {field_name: (info.annotation, None)}
                single = create_model(
                    "one", __config__=ConfigDict(arbitrary_types_allowed=True), **one
                )
                properties[field_name] = single.model_json_schema()["properties"][field_name]
            except (PydanticSchemaGenerationError, PydanticUserError, TypeError):
                properties[field_name] = {"description": f"{info.annotation} (not JSON)"}
        return {"type": "object", "properties": properties, "additionalProperties": False}


#: A NumPy docstring's section heading: a title line underlined with dashes.
_HEADING = re.compile(r"^-{3,}\s*$")
#: Sphinx roles (``:class:`~a.b.C```) and literals (````x````) as Markdown code.
_ROLE = re.compile(r":[a-z]+:`~?(?:[\w.]+\.)?([^`]+)`")
_LITERAL = re.compile(r"``([^`]+)``")


#: An entry that only points at another class's: "See `OptimizerBase`."
_POINTER = re.compile(r"^See `(\w+)`\.?$")
#: A pointer into the code, dropped from a description: "(see `Entry`)", or its clause in
#: a parenthesis: "(m; see `Burden`)" becomes "(m)".
_ASIDE = re.compile(r" \(see `\w+`\)|; see `\w+`(?=\))")


def option_docs(factory: Callable[..., object]) -> dict[str, str]:
    """Return each option's description from the factory's NumPy "Parameters" sections.

    The docstrings of the class's bases, then the class's and its ``__init__``'s are read
    (later ones win); an entry may name several options (``a, b``, also over several lines,
    each but the last ending in a comma) and give a type after `` : ``. A description's
    lines, paragraphs, lists and literal blocks alike, are joined into one line, with
    Sphinx roles and literals as Markdown code. An entry that only says "See `Other`." takes
    ``Other``'s entry (a base class or a class of the plugin's module), and asides like
    "(see `Entry`)" are dropped: users read these, not the code.
    """
    found = _own_docs(factory)
    module = inspect.getmodule(factory)
    for option, text in list(found.items()):
        pointer = _POINTER.match(text)
        if pointer is None:
            found[option] = _ASIDE.sub("", text)
            continue
        target = getattr(module, pointer.group(1), None)
        resolved = _own_docs(target).get(option) if inspect.isclass(target) else None
        if resolved and not _POINTER.match(resolved):
            found[option] = _ASIDE.sub("", resolved)
        else:
            del found[option]  # no description beats a pointer into the code
    return found


def _own_docs(factory: object) -> dict[str, str]:
    """Return the "Parameters" entries of a class (with its bases') or a function."""
    sources: list[object] = [factory]
    if inspect.isclass(factory):
        sources = [c for c in reversed(inspect.getmro(factory)) if c is not object]
    found: dict[str, str] = {}
    for each in sources:
        found.update(_parameter_section(inspect.getdoc(each) or ""))
        init = vars(each).get("__init__") if inspect.isclass(each) else None
        if init is not None:
            found.update(_parameter_section(inspect.getdoc(init) or ""))
    return found


def _parameter_section(doc: str) -> dict[str, str]:
    lines = doc.splitlines()
    found: dict[str, str] = {}
    try:
        start = next(
            i for i in range(len(lines) - 1)
            if lines[i].strip() == "Parameters" and _HEADING.match(lines[i + 1])
        )  # fmt: skip
    except StopIteration:
        return found
    names: list[str] = []
    text: list[str] = []
    #: The entry's head goes on (it ended in a comma): the next line names more options.
    continued = False

    def flush() -> None:
        if names and text:
            description = " ".join(" ".join(text).split())
            description = _LITERAL.sub(r"`\1`", _ROLE.sub(r"`\1`", description))
            for each in names:
                found[each] = description

    for index in range(start + 2, len(lines)):
        line = lines[index]
        following = lines[index + 1] if index + 1 < len(lines) else ""
        if line.strip() and _HEADING.match(following):
            break  # the next section
        if line and not line[0].isspace():
            head = line.split(" : ", 1)[0]
            parts = [n.strip() for n in head.split(",") if n.strip()]
            if continued and not text and parts and all(n.isidentifier() for n in parts):
                names += parts  # a list of names wrapped onto the next line
                continued = head.rstrip().endswith(",")
                continue
            flush()
            # A head is names only: a prose paragraph in the section ("Labels: ...") is
            # no entry, and the text under it is dropped.
            names = parts if parts and all(n.isidentifier() for n in parts) else []
            continued = bool(names) and head.rstrip().endswith(",")
            text = []
        elif line.strip():
            more = [n.strip() for n in line.split(" : ", 1)[0].split(",") if n.strip()]
            if continued and more and all(n.isidentifier() for n in more):
                names += more  # a wrapped list of names
                continued = line.rstrip().endswith(",")
            else:
                continued = False
                text.append(line.strip())
    flush()
    return found


def _described(
    schema: dict[str, Any], docs: dict[str, str], factory: Callable[..., object]
) -> dict[str, Any]:
    """Return the schema with each option's docstring description where it has none.

    Nested types (``$defs``, e.g. a localization's entries) are described from the
    "Parameters" section of the class of that name in the plugin's module. The types' own
    descriptions (pydantic copies their docstrings whole) keep their prose only, as the
    options' (a reported issue, H8: raw "Parameters" sections and literals in ``--json``).
    """
    _fill(schema, docs)
    module = inspect.getmodule(factory)
    for name, nested in schema.get("$defs", {}).items():
        if not isinstance(nested, dict):
            continue
        found = getattr(module, name, None)
        if inspect.isclass(found):
            _fill(nested, option_docs(found))
        _clean_description(nested)
    _clean_description(schema)
    return schema


def _clean_description(schema: dict[str, Any]) -> None:
    """Keep a schema's description as prose, or drop it when it has none (all sections)."""
    if isinstance(schema.get("description"), str):
        text = _prose(schema["description"])
        if text:
            schema["description"] = text
        else:
            del schema["description"]


#: NumPy docstring sections that hold prose for users; the others (Parameters, Attributes,
#: Examples, ...) are lists the schema's own properties already give, or code.
_PROSE_SECTIONS = frozenset({"Notes", "Warnings"})


def _prose(doc: str) -> str:
    """Return a docstring's prose (opening text, Notes, Warnings) in one line, as Markdown."""
    lines = doc.splitlines()
    kept: list[str] = []
    keep = True
    for index, line in enumerate(lines):
        following = lines[index + 1] if index + 1 < len(lines) else ""
        if _HEADING.match(line):
            continue
        if line.strip() and _HEADING.match(following):
            keep = line.strip() in _PROSE_SECTIONS
            continue
        if keep:
            kept.append(line)
    text = " ".join(" ".join(kept).split())
    return _LITERAL.sub(r"`\1`", _ROLE.sub(r"`\1`", text))


def _fill(schema: dict[str, Any], docs: dict[str, str]) -> None:
    for option, prop in schema.get("properties", {}).items():
        if isinstance(prop, dict) and not prop.get("description") and option in docs:
            prop["description"] = docs[option]


def plugin_description(registry: str, name: str) -> str:
    """Return a plugin's whole prose, of which ``plugin_info``'s summary is the first line."""
    return _prose(inspect.getdoc(REGISTRIES[registry].factory(name)) or "")


def plugin_info(registry: str, name: str) -> PluginInfo:
    """Describe one plugin."""
    entries = REGISTRIES[registry]
    factory = entries.factory(name)
    status = getattr(factory, "status", None)
    doc = inspect.getdoc(factory) or ""
    # A name registered for a factory an earlier name already has is that plugin's alias.
    first = next(o for o in entries.registered() if entries.factory(o) is factory)
    # As the options' descriptions: Markdown's code spans, not reStructuredText's literals.
    summary = _LITERAL.sub(r"`\1`", _ROLE.sub(r"`\1`", doc.splitlines()[0])) if doc else ""
    if first != name:
        summary = f"An alias of {first!r}. {summary}".rstrip()
    return PluginInfo(
        registry=registry,
        name=name,
        workflow=PLUGIN_WORKFLOWS.get((registry, name), WORKFLOWS.get(registry)),  # type: ignore[arg-type]
        status=status if isinstance(status, str) else None,
        summary=summary,
        options=_described(_listed_options(registry, name), option_docs(factory), factory),
        supplied=sorted(
            p.name for p in _parameters(factory) if p.name in SUPPLIED.get(registry, frozenset())
        ),
        visibility="private" if is_private(registry, name) else "public",
        unavailable=_unavailable(factory),
        **_surrogate_capabilities(registry, factory),
    )


def _surrogate_capabilities(registry: str, factory: object) -> dict[str, Any]:
    """Return a surrogate model's ``capabilities`` and ``serves``.

    From the plugin's class (what it can do with some options); nothing for other registries.
    """
    if registry != "surrogate_models":
        return {}
    capabilities = capabilities_of(factory)
    return {"capabilities": capabilities.as_dict(), "serves": serves(capabilities)}


def missing_extra(factory: object) -> tuple[str, str] | None:
    """Return a module of a plugin's ``requires`` that is not installed, and its extra.

    ``requires`` maps importable module names to the extra providing them; the modules are
    looked up, not imported.
    """
    import importlib.util

    for module, extra in (getattr(factory, "requires", None) or {}).items():
        try:
            found = importlib.util.find_spec(module) is not None
        except (ImportError, ValueError):
            found = False
        if not found:
            return str(module), str(extra)
    return None


def _unavailable(factory: object) -> str | None:
    """Why a plugin cannot be used here: a module of its ``requires`` that is not installed."""
    missing = missing_extra(factory)
    return None if missing is None else f"needs {missing[0]} (the {missing[1]} extra)"


def unavailable_errors(registry: str, name: str) -> list[str]:
    """Return why a configuration's plugin cannot run in this environment (an extra missing).

    Said at validation, with the extra and how to install it, so that a run, a study cell
    or the assistant's plan is refused before it is launched rather than failing at its
    first update (#268, 2026-11-02: an ``ert_adaptive`` study launched where the ``ert``
    extra was not installed, and every cell failed with no reason shown). Unknown
    plugins are left to the option checks.
    """
    entries = REGISTRIES.get(registry)
    if entries is None or name not in entries.names():
        return []
    missing = missing_extra(entries.factory(name))
    if missing is None:
        return []
    module, extra = missing
    return [
        f"{registry} {name!r} needs {module} (the {extra} extra), which is not installed "
        f"here: install it with `uv sync --locked --inexact --extra {extra}` (`--inexact` "
        f"keeps what is already installed), or choose another plugin"
    ]


def plugin_audience(registry: str, name: str) -> str:
    """Return who a registered plugin is for (unknown, or registered in code: ``public``).

    ``private`` when the plugin says so (its ``visibility = "private"`` attribute), else
    the audience of the distribution that provides it (:func:`audience`):
    ``public``, ``norce``, ``lab`` or ``project:NAME``.
    """
    entries = REGISTRIES.get(registry)
    if entries is None or name not in entries.names():
        return "public"
    if getattr(entries.factory(name), "visibility", "public") == "private":
        return "private"
    origin = entries.origin(name)
    return "public" if origin is None else audience(origin)


def is_private(registry: str, name: str) -> bool:
    """Whether a registered plugin is private (unknown: no).

    Private: its ``visibility = "private"`` attribute, or a distribution whose audience is
    not public (:func:`plugin_audience`). Private plugins stay out of the public
    documentation and web-UI guests never see or use them (the user, 2026-10-13).
    """
    return plugin_audience(registry, name) != "public"


def plugin_doc_page(registry: str, name: str) -> str | None:
    """Return the page a plugin's family is taught on, if it declares one (else None).

    A plugin class may declare ``doc_page: ClassVar[str]``, a path relative to the
    documentation folder (``surrogate_models/coordinates.md``). It is a class attribute,
    not a constructor parameter, so it is never one of the plugin's options; it moves with
    the plugin, so no central table can drift from it.
    """
    entries = REGISTRIES.get(registry)
    if entries is None or name not in entries.names():
        return None
    found = getattr(entries.factory(name), "doc_page", None)
    return found if isinstance(found, str) and found else None


@dataclasses.dataclass(frozen=True)
class PluginBasis:
    """The published works a plugin's method is based on (:func:`plugin_basis`).

    Parameters
    ----------
    based_on
        The BibTeX keys of the works, in the order to cite them (keys of the documentation's
        ``references.bib``).
    own_method
        The method as a whole is APEX's own (it may still build on the works).
    own_parts
        The parts that are APEX's own when the method itself is published ("" for none).
    based_on_notes
        A qualifier per key, cited after the work ("as inspiration"); keys of ``based_on``.
    """

    based_on: tuple[str, ...] = ()
    own_method: bool = False
    own_parts: str = ""
    based_on_notes: Mapping[str, str] = dataclasses.field(default_factory=dict)


def plugin_basis(registry: str, name: str) -> PluginBasis | None:
    """Return what a plugin's method is based on, if it declares it (else None).

    A plugin class may declare ``based_on: ClassVar[tuple[str, ...]]`` with
    ``own_method: ClassVar[bool]``, ``own_parts: ClassVar[str]`` and, for a work that needs a
    qualifier, ``based_on_notes: ClassVar[Mapping[str, str]]``. Like ``doc_page``
    (:func:`plugin_doc_page`) they are class attributes, never options, and move with the
    plugin. Only what a class declares itself counts: a preset does not inherit its base's
    works, so each plugin states its own.
    """
    entries = REGISTRIES.get(registry)
    if entries is None or name not in entries.names():
        return None
    factory = entries.factory(name)
    own: Mapping[str, object] = vars(factory) if isinstance(factory, type) else {}
    keys = own.get("based_on")
    if not isinstance(keys, tuple) or not all(isinstance(k, str) for k in keys):
        return None
    notes = own.get("based_on_notes") or {}
    return PluginBasis(
        based_on=keys,
        own_method=bool(own.get("own_method", False)),
        own_parts=str(own.get("own_parts", "") or ""),
        based_on_notes=(
            {str(k): str(v) for k, v in notes.items()} if isinstance(notes, Mapping) else {}
        ),
    )


def all_plugins() -> list[PluginInfo]:
    """Describe every registered plugin, by registry and name."""
    return [
        plugin_info(registry, name)
        for registry, entries in REGISTRIES.items()
        for name in entries.names()
    ]


class SurveySection(PluginSection):
    """A registered survey kind's datum as a plugin section.

    ``origin`` is the ``[[geophysics.data]]`` entry whose ``options`` these are, so that a
    ``[policy]`` judges them once, by their declarations, and not also by their names.
    """

    origin: Any = Field(default=None, exclude=True)


def geophysics_sections(config: HistoryMatchConfig) -> list[tuple[str, PluginSection]]:
    """Return ``[geophysics]``'s plugin sections, each with its registry's name."""
    section = config.geophysics
    if section is None:
        return []
    sections: list[tuple[str, PluginSection]] = []
    if section.pem is not None:
        # An option set by a state variable ({ state = ... }) is checked by the composition;
        # any other table (standard's fluid_fits) is an ordinary option.
        fixed = {
            k: v
            for k, v in section.pem.options.items()
            if not (isinstance(v, dict) and "state" in v)
        }
        sections.append(("petro_elastic_models", section.pem.model_copy(update={"options": fixed})))
    for datum in section.data:
        if datum.kind == "avo":
            options = datum.avo()
            sections.append(("reflectivity", options.reflectivity))
            attribute = "trace" if options.form == "traces" else options.attribute
            sections.append(("avo_attributes", PluginSection(name=attribute)))
        elif datum.kind == "seafloor_displacement":
            sections.append(("displacement_kernels", datum.displacement().kernel))
        elif (table := datum.plugin_options()) is not None:
            # A registered kind: its name is checked against the registry, its options
            # against its factory's (core's kinds' options are typed by the configuration).
            sections.append(
                ("geophysical_surveys", SurveySection(name=datum.kind, options=table, origin=datum))
            )
    return sections


#: A wavelet transform's layout options, which the composition gives an AVO field itself.
_LAYOUT = frozenset({"grid", "mask_file", "mask", "order"})


def _transform_section(config: HistoryMatchConfig, section: PluginSection) -> PluginSection:
    """Return a data transform's section as the plugin receives it.

    A ``wavelet`` entry for an AVO field of ``[geophysics]`` that gives no layout gets the
    traces' own from the composition, so its ``grid`` counts as given;
    the composition checks the layout itself (sparse lattices, partial layouts).
    """
    geophysics = config.geophysics
    if section.name != "wavelet" or geophysics is None or _LAYOUT & set(section.options):
        return section
    fields = {name for datum in geophysics.data for name in datum.datatypes()}
    if section.options.get("datatype") not in fields:
        return section
    return section.model_copy(update={"options": {**section.options, "grid": [1]}})


def plugin_sections(config: HistoryMatchConfig) -> list[tuple[str, PluginSection]]:
    """Return a configuration's plugin sections, each with its registry's name."""
    sections: list[tuple[str, PluginSection]] = [
        ("methods", config.method),
        ("simulators", config.simulator),
        ("executors", config.execution),
        ("priors", config.prior.generator),
        *(("priors", section) for section in config.prior.variables.values()),
        *(("priors", section) for section in config.prior.groups.values()),
        *(("data_transforms", _transform_section(config, s)) for s in config.data_transforms),
        *(("parameterizations", section) for section in config.parameterizations),
        *((("model_error_models", config.model_error),) if config.model_error else ()),
        *geophysics_sections(config),
        *(("field_operators", r.plugin()) for r in config.field_responses),
        # "data_mismatch" names the objective, always recorded, not a plugin.
        *(("metrics", s) for s in config.metrics or [] if s.name != "data_mismatch"),
    ]
    if config.method.strategy is not None:
        sections.append(("update_strategies", config.method.strategy))
    if config.method.localization is not None:
        sections.append(("localizations", config.method.localization))
    if config.method.damping is not None:
        sections.append(("damping_schemes", config.method.damping))
    if config.validation is not None:
        sections.append(("stopping_rules", config.validation.stopping_rule()))
    return sections


def option_roles(registry: str, name: str) -> dict[str, Role | None]:
    """Return what each option of a plugin names (``None``: undeclared), composed included.

    Raises
    ------
    KeyError
        If the registry is unknown.
    PluginError
        If the plugin is unknown.
    """
    model = option_model(registry, name)
    roles: dict[str, Role | None] = {
        field: role_of(info.rebuild_annotation()) for field, info in model.model_fields.items()
    }
    return {**roles, **COMPOSED.get(registry, {})}


def wrapped(
    registry: str, name: str, options: Mapping[str, Any]
) -> tuple[dict[str, Any], str, dict[str, Any]] | None:
    """Split a wrapping method's options (CHOP): its own, the inner's name, the rest.

    ``None`` when the plugin wraps nothing. As the composition does
    (``composition._wrapped_method``): the wrapper's own options are those its signature
    names, ``inner`` names the wrapped method (default ``gies``), the rest are the inner's.
    """
    if registry != "methods" or name not in REGISTRIES[registry].names():
        return None
    parameters = inspect.signature(REGISTRIES[registry].factory(name)).parameters
    if "inner_method" not in parameters:
        return None
    own = {k: v for k, v in options.items() if k in parameters}
    rest = {k: v for k, v in options.items() if k not in parameters and k != "inner"}
    return own, str(options.get("inner", "gies")), rest


def iterated_method(name: str, options: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    """Return the method that runs a method's steps, and its options.

    A wrapper's (CHOP's) inner method, followed through every wrapper; the method itself
    otherwise. Whether ``max_iterations`` applies, or ES-MDA's inflation sets the steps, is
    this method's, not the wrapper's.
    """
    split = wrapped("methods", name, options)
    if split is None:
        return name, dict(options)
    _, inner, rest = split
    return iterated_method(inner, rest)


def control_name(name: str, options: Mapping[str, Any]) -> str:
    """Return what an iterative method's per-trial parameter is called (``damping`` default).

    ``IterationRecord.damping`` holds GIES's and LM-EnRML's damping lambda but GN-EnRML's step
    length gamma; tables and figures label it by the method that runs the steps
    (``control_name``), so a step length is not shown as a damping.
    """
    target, _ = iterated_method(name, options)
    if target not in REGISTRIES["methods"].names():
        return "damping"
    label = getattr(REGISTRIES["methods"].factory(target), "control_name", "damping")
    return label if isinstance(label, str) else "damping"


def takes_max_iterations(name: str, options: Mapping[str, Any]) -> bool:
    """Return whether a method (or the method a wrapper runs) takes ``max_iterations``."""
    target, _ = iterated_method(name, options)
    if target not in REGISTRIES["methods"].names():
        return False
    return "max_iterations" in inspect.signature(REGISTRIES["methods"].factory(target)).parameters


def check_options(registry: str, name: str, options: Mapping[str, Any]) -> list[str]:
    """Return what is wrong with a plugin's options (empty when they are valid).

    The options the composition reads itself (:data:`COMPOSED`) are accepted: they used to
    be refused here, so the service refused configurations ``apex run`` accepted. A
    wrapping method's options are checked as its own and its inner method's.
    """
    split = wrapped(registry, name, options)
    if split is not None:
        own, inner, rest = split
        return _check_model(registry, name, own) + check_options(registry, inner, rest)
    return _check_model(registry, name, options)


def _check_model(registry: str, name: str, options: Mapping[str, Any]) -> list[str]:
    try:
        model = option_model(registry, name)
    except PluginError:
        known = ", ".join(REGISTRIES[registry].names()) or "none installed"
        return [f"unknown {registry} plugin {name!r}; available: {known}"]
    composed = COMPOSED.get(registry, {})
    options = {k: v for k, v in options.items() if k not in composed}
    try:
        model.model_validate(dict(options))
    except ValidationError as error:
        return [
            f"{registry} {name!r}: {'.'.join(str(p) for p in e['loc']) or 'options'}: "
            f"{_option_message(e)}"
            for e in error.errors()
        ]
    return []


def _option_message(error: Mapping[str, Any]) -> str:
    """Return a validation error's message in the configuration's terms.

    Pydantic's own words for a string given where a list belongs ("'str' instances are not
    allowed as a Sequence value", release tester H37) name its internals, not the fix.
    """
    if error.get("type") == "sequence_str":
        value = error.get("input")
        listed = json.dumps(value, ensure_ascii=False)
        return f"a list is needed, e.g. [{listed}], not the single string {value!r}"
    return str(error["msg"])


def objective_plugins(config: OptimizationConfig) -> list[tuple[str, PluginSection]]:
    """Return an optimization's objectives with their registries.

    ``[objective]`` or each entry of ``[[objectives]]``: ``response_objectives`` for a
    simulated one, ``objectives`` otherwise. Used wherever plugins are checked or listed.
    """
    simulated = set(REGISTRIES["response_objectives"].names())
    return [
        ("response_objectives" if section.name in simulated else "objectives", section)
        for section in config.objective_sections
    ]


def takes_localization(method: str | None) -> bool:
    """Return whether ``method`` may take ``[method.localization]`` (CHOP refuses any).

    ``True`` for a method that is not known: nothing is said against it.
    """
    try:
        factory = REGISTRIES["methods"].factory(method or "")
    except (PluginError, ImportError):
        return True
    return getattr(factory, "takes_localization", True) is not False


def strategy_localization(
    strategy: object, localization: object, method: object = None
) -> str | None:
    """Return how a method's localization reads when its strategy, or itself, localizes.

    A reported issue (#261): a local analysis (``local_analysis``, ``local_rlmmac``,
    ``adaptive_rows``) or ERT's ``ert_adaptive``/``ert_localized`` localizes its update
    whether or not ``[method.localization]`` is set (the strategy class's ``localizes``), yet
    plans, reports and diagnoses read the unset section as no localization. ``strategy``
    and ``localization`` are the method's sections as in a configuration snapshot (dicts or
    ``None``). ``None`` when the localization is set, the strategy does not localize or is
    not known (e.g. its extra is missing).

    ``method``: the ``[method]`` section, for a method that localizes whatever its strategy
    (its class's ``own_localization(options)``, CHOP's length scales; #324: a study of CHOP
    against ES-MDA read as both arms without localization).
    """
    if localization is not None:
        return None
    name = strategy.get("name") if isinstance(strategy, Mapping) else None
    if isinstance(name, str):
        try:
            localizes = getattr(REGISTRIES["update_strategies"].factory(name), "localizes", False)
        except (PluginError, ImportError):
            localizes = False
        if localizes is True:
            return f"within the strategy {name} (it localizes by itself)"
    chosen = method.get("name") if isinstance(method, Mapping) else None
    if not isinstance(method, Mapping) or not isinstance(chosen, str):
        return None
    options = method.get("options") or {}
    try:
        describe = getattr(REGISTRIES["methods"].factory(chosen), "own_localization", None)
    except (PluginError, ImportError):
        return None
    what = describe(options) if callable(describe) and isinstance(options, Mapping) else None
    return None if what is None else f"within the method {chosen} ({what})"
