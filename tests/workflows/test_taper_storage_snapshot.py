"""Runs started before the low-memory taper (snapshot version 7) resume with the dense one.

``adaptive``/``adaptive_prior`` keep their taper packed or recomputed and form the gain in
blocks by default since 2026-11-27, which agrees with the old dense computation up to
rounding only; an older snapshot is pinned to ``taper_storage = "dense"``,
``block_rows = 0`` so that its resume stays identical.
"""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from apex.algorithms.data_assimilation.localization import PriorAdaptiveLocalization
from apex.core import machine
from apex.core.errors import ConfigError
from apex.domain.config import MethodSection
from apex.domain.state import StateLayout, StateVariable
from apex.services import composition
from apex.storage.run_directory import SNAPSHOT_VERSION, RunDirectory
from apex.testing import CaseFactory

DENSE = {"taper_storage": "dense", "block_rows": 0}


@pytest.mark.parametrize(
    ("method", "expected"),
    [
        (  # the method's localization, as a table and by its bare name
            {"name": "esmda", "localization": {"name": "adaptive_prior", "options": {}}},
            {"name": "esmda", "localization": {"name": "adaptive_prior", "options": DENSE}},
        ),
        (
            {"name": "gies", "localization": "adaptive"},
            {"name": "gies", "localization": {"name": "adaptive", "options": DENSE}},
        ),
        (  # the user's own options win; the others are pinned
            {"name": "gies", "localization": {"name": "adaptive", "options": {"block_rows": 9}}},
            {
                "name": "gies",
                "localization": {
                    "name": "adaptive",
                    "options": {"taper_storage": "dense", "block_rows": 9},
                },
            },
        ),
        (  # CHOP's hyper-parameter localization
            {"name": "chop", "options": {"hyper_localization": {"name": "adaptive_prior"}}},
            {
                "name": "chop",
                "options": {"hyper_localization": {"name": "adaptive_prior", "options": DENSE}},
            },
        ),
        (  # other localizations are not touched
            {"name": "esmda", "localization": {"name": "adaptive_per_update"}},
            {"name": "esmda", "localization": {"name": "adaptive_per_update"}},
        ),
        ({"name": "esmda"}, {"name": "esmda"}),
    ],
)
def test_old_snapshots_keep_the_dense_taper(
    method: dict[str, Any], expected: dict[str, Any]
) -> None:
    raw = {"method": json.loads(json.dumps(method))}

    composition._migrate_taper_storage(raw)

    assert raw["method"] == expected


def test_a_version_6_run_is_read_with_the_dense_taper(linear_case: CaseFactory) -> None:
    method = (
        'name = "esmda"\noptions = { inflation = [2, 2] }\n'
        'strategy = { name = "approx", options = { energy = 1.0 } }\n'
        'localization = { name = "adaptive_prior", options = { taper = "soft" } }'
    )
    case = linear_case(name="old", method=method, ensemble_size=20)
    run_dir = case.directory / "runs" / "old"
    composition.start(case.config, max_steps=0)
    assert SNAPSHOT_VERSION >= 7
    new = composition.snapshot_config(RunDirectory(run_dir)).method.localization
    assert new is not None
    assert "taper_storage" not in new.options  # the new defaults
    (run_dir / "snapshot_version").write_text("6\n")

    old = composition.snapshot_config(RunDirectory(run_dir)).method.localization

    assert old is not None
    assert old.options == {"taper": "soft", "threshold": "universal", "noise_rows": "all", **DENSE}


def test_an_older_run_resumes_as_the_dense_computation(linear_case: CaseFactory) -> None:
    """End to end: a run that an older APEX started (the dense taper, no options in its
    snapshot, version 6) resumes exactly as a run of the dense computation."""
    dense = (
        'name = "esmda"\noptions = { inflation = [2, 2] }\n'
        'strategy = { name = "approx", options = { energy = 1.0 } }\n'
        'localization = { name = "adaptive_prior", options = { taper = "soft", '
        'threshold = "universal", taper_storage = "dense", block_rows = 0 } }'
    )
    reference = composition.start(linear_case(name="ref", method=dense, ensemble_size=30).config)
    case = linear_case(name="old", method=dense, ensemble_size=30)
    run_dir = case.directory / "runs" / "old"
    composition.start(case.config, max_steps=1)
    # What an older APEX wrote: none of these options in the snapshot, version 6.
    snapshot = json.loads((run_dir / "config.json").read_text())
    options = snapshot["method"]["localization"]["options"]
    del options["taper_storage"], options["block_rows"], options["threshold"]
    (run_dir / "config.json").write_text(json.dumps(snapshot))
    (run_dir / "snapshot_version").write_text("6\n")

    resumed = composition.resume(run_dir)

    np.testing.assert_array_equal(resumed.posterior, reference.posterior)
    assert resumed.history == reference.history


def test_a_computers_default_changes_neither_the_run_nor_its_resume(
    linear_case: CaseFactory, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``machine-options.toml`` decides unasked; a stop and a resume under another one agree."""
    built: list[bool | None] = []
    original = PriorAdaptiveLocalization._keeps_rows

    def recorded(self: PriorAdaptiveLocalization) -> bool:
        built.append(self.keep_taper)
        return original(self)

    monkeypatch.setattr(PriorAdaptiveLocalization, "_keeps_rows", recorded)

    def computer(keeps: bool | None) -> None:
        folder = tmp_path / str(keeps) / "apex"
        folder.mkdir(parents=True, exist_ok=True)
        if keeps is not None:
            text = f"[localization]\nkeep_taper = {str(keeps).lower()}\n"
            (folder / machine.OPTIONS_FILE).write_text(text, encoding="utf-8")
        monkeypatch.setenv("XDG_CONFIG_HOME", str(folder.parent))

    def case(name: str, more: str = "") -> Any:  # noqa: ANN401
        method = (
            'name = "esmda"\noptions = { inflation = [3, 3, 3] }\n'
            'strategy = { name = "approx", options = { energy = 1.0 } }\n'
            f'localization = {{ name = "adaptive_prior", options = {{ taper = "soft"{more} }} }}'
        )
        return linear_case(name=name, method=method, ensemble_size=20)

    computer(keeps=False)
    whole = case("whole")
    composition.start(whole.config)
    assert built
    assert set(built) == {False}
    built.clear()

    computer(keeps=None)
    parted = case("parted")
    composition.start(parted.config, max_steps=1)
    assert set(built) == {None}
    built.clear()
    run_dir = parted.directory / "runs" / "parted"
    assert "keep_taper" not in (run_dir / "config.json").read_text()
    computer(keeps=False)
    composition.resume(run_dir)
    assert set(built) == {False}
    built.clear()

    last = "checkpoints/iter_3.npz"
    with (
        np.load(whole.directory / "runs" / "whole" / last) as a,
        np.load(run_dir / last) as b,
    ):
        assert a.files == b.files
        assert all(a[k].tobytes() == b[k].tobytes() for k in a.files)

    # The configuration's own choice wins.
    composition.start(case("asked", ", keep_taper = true").config)
    assert set(built) == {True}


def _soft(name: str) -> dict[str, Any]:
    localization = {"name": "adaptive_prior", "options": {"taper": "soft"}}
    return {"name": name, "strategy": {"name": "rlmmac"}, "localization": localization}


@pytest.mark.parametrize(
    ("section", "one_update", "expected"),
    [
        (_soft("gies"), False, True),
        (_soft("gies"), True, False),  # nothing to keep it for
    ],
)
def test_the_computers_default_reaches_the_methods(
    section: dict[str, Any],
    one_update: bool,
    expected: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    found: list[object] = []
    original = composition._default_keep_taper

    def recorded(localization: object, one_update: bool) -> None:
        original(localization, one_update)
        found.append(localization)

    monkeypatch.setattr(composition, "_default_keep_taper", recorded)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    file = tmp_path / "apex" / machine.OPTIONS_FILE
    file.parent.mkdir()
    file.write_text("[localization]\nkeep_taper = true\n", encoding="utf-8")
    layout = StateLayout([StateVariable("x", 5)])

    def build(raw: dict[str, Any]) -> PriorAdaptiveLocalization:
        method = MethodSection.model_validate(raw)
        composition.build_method(method, layout, one_update=one_update)
        assert isinstance(found[-1], PriorAdaptiveLocalization)
        return found[-1]

    assert build(section).keep_taper is expected

    # A broken file stops a run that would read it, with its path, and no other.
    file.write_text("[localization]\nkeep_taper = 1\n", encoding="utf-8")
    if not one_update:
        with pytest.raises(ConfigError, match=machine.OPTIONS_FILE):
            build(section)
    hard = json.loads(json.dumps(section).replace("soft", "hard"))
    assert build(hard).keep_taper is None
