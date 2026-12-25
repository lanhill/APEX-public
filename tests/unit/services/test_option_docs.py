"""Plugin options are described from their NumPy docstrings (a release tester's H5).

`apex plugins`, the web UI's Plugins page and the generated reference show an option's
description; it comes from the plugin's "Parameters" section, so every public option must
have one, and none may send the user to the code.
"""

import re

import pytest
from pydantic import ValidationError

from apex.domain.config import GeophysicsDataSection, survey_options
from apex.services.plugins import (
    all_plugins,
    is_private,
    option_docs,
    option_model,
    plugin_info,
)

#: Descriptions that send the reader to the code instead of saying what the option does.
CODE_POINTERS = re.compile(
    r"the module|\bsee `|\(see |:class:|:func:|:data:|``|EPF_DEFAULTS|tsvdCut", re.IGNORECASE
)


class _Base:
    """A base.

    Parameters
    ----------
    alpha, beta : float
        Two options at once, with a ``literal`` and a :class:`~a.b.Thing`.
    gamma
        Its first line
        and its second.
    """


class _Child(_Base):
    """A child.

    Parameters
    ----------
    gamma
        Said again (see `Entry`).
    delta
        See `_Base`.
    epsilon
        See `_Nowhere`.

    Notes
    -----
    zeta
        Not a parameter.
    """


def test_entries_are_parsed_and_inherited() -> None:
    docs = option_docs(_Child)

    assert docs["alpha"] == docs["beta"] == "Two options at once, with a `literal` and a `Thing`."
    assert docs["gamma"] == "Said again."  # the child's wins, its pointer aside dropped
    assert "delta" not in docs  # a pointer to a class without that entry: none
    assert "epsilon" not in docs
    assert "zeta" not in docs


def test_every_public_option_says_what_it_does() -> None:
    missing, pointing = [], []
    for info in all_plugins():
        if is_private(info.registry, info.name):
            continue
        for option, schema in info.options.get("properties", {}).items():
            text = schema.get("description") or ""
            where = f"{info.registry}:{info.name}.{option}"
            if not text:
                missing.append(where)
            elif CODE_POINTERS.search(text):
                pointing.append(f"{where}: {text[:80]}")

    assert missing == [], f"options without a description: {missing}"
    assert pointing == [], f"descriptions pointing at the code: {pointing}"


def test_summaries_do_not_point_at_the_code() -> None:
    """Nor keep reStructuredText's literals (the tester's H7: ``.DATA`` in `apex plugins`)."""
    public = [i for i in all_plugins() if not is_private(i.registry, i.name)]
    pointing = [f"{i.registry}:{i.name}: {i.summary}" for i in public
                if CODE_POINTERS.search(i.summary)]  # fmt: skip

    assert pointing == []


def test_wls_says_what_it_does() -> None:
    """The tester's H4: wls's summary and its two options."""
    info = plugin_info("variogram_estimators", "wls")
    properties = info.options["properties"]

    assert "see the module" not in info.summary
    assert properties["n_lags"]["description"]
    assert "half the data's horizontal extent" in properties["max_lag"]["description"]


def test_nested_types_are_described_too() -> None:
    """A localization's entries are a nested type: its fields have descriptions as well."""
    options = plugin_info("localizations", "distance_entries").options
    entry = options["$defs"]["Entry"]["properties"]

    assert all(field.get("description") for field in entry.values()), entry


class _Wrapped:
    """Options named over two lines, and a prose paragraph in the section.

    Parameters
    ----------
    first, second,
    third
        Three at once (m; see `Burden`).
    Labels: a paragraph, not an entry
        Its text belongs to nothing.
    """


def test_wrapped_names_prose_and_asides() -> None:
    docs = option_docs(_Wrapped)

    assert docs == dict.fromkeys(("first", "second", "third"), "Three at once (m).")


@pytest.mark.parametrize(
    ("kind", "required"),
    [
        ("avo", {"angles", "wavelet", "overburden", "times"}),
        ("gravity", {"baseline", "stations"}),
        ("seafloor_displacement", {"baseline", "stations"}),
    ],
)
def test_a_survey_kind_lists_the_options_its_configuration_types(
    kind: str, required: set[str]
) -> None:
    """The list said that core's survey kinds take no options (their factories name none),
    and a page of the guide told users to leave ``options`` empty."""
    listed = plugin_info("geophysical_surveys", kind)
    typed = survey_options(kind)
    entry = {"kind": kind, "datatype": "obs", "vintages": ["2020-01-01"], "options": {}}

    assert typed is not None
    assert set(listed.options["properties"]) == set(typed.model_fields)
    assert set(listed.options["required"]) == required
    assert listed.options["additionalProperties"] is False
    assert f'kind = "{kind}"' in listed.summary
    with pytest.raises(ValidationError) as refused:
        GeophysicsDataSection.model_validate(entry)
    assert all(f"options.{name}" in str(refused.value) for name in required)
    # The options come before the nested types, which a reader may cut; no developers' notes.
    assert list(listed.options).index("properties") < list(listed.options).index("$defs")
    assert "ADR" not in str(listed.options)
    # The checks and the policy do not read the list: the configuration validates these.
    assert option_model("geophysical_surveys", kind).model_fields == {}


def test_a_displacements_conditional_option_says_when_it_is_required() -> None:
    options = plugin_info("geophysical_surveys", "seafloor_displacement").options
    entry = {"kind": "seafloor_displacement", "datatype": "obs", "vintages": ["2020-01-01"],
             "options": {"baseline": "2019-01-01", "stations": {"spacing": 500.0}}}  # fmt: skip

    with pytest.raises(ValidationError, match="needs compressibility"):
        GeophysicsDataSection.model_validate(entry)
    assert "required with volume_change" in options["properties"]["compressibility"]["description"]
