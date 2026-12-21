"""Runs started before ``3/sqrt(N)`` was the adaptive localizations' default threshold.

snapshot version 9: an older snapshot that left the threshold to the
default is read with the estimated one it ran with, so that its resume stays identical.
"""

import json
from typing import Any

import numpy as np
import pytest

from apex.core.errors import ConfigError, SimulationError
from apex.domain.config import HistoryMatchConfig
from apex.services import composition
from apex.storage.run_directory import SNAPSHOT_VERSION, RunDirectory
from apex.testing import CaseFactory

ALL = {"noise_rows": "all"}  # the old noise level counted constant rows too
UNIVERSAL = {"threshold": "universal", **ALL}
OWN = {"taper": "hard", "taper_storage": "dense", "block_rows": 0}


def _loc(name: str, **options: object) -> dict[str, Any]:
    return {"name": name, "options": options}


@pytest.mark.parametrize(
    ("method", "expected"),
    [
        ({"localization": "adaptive"}, {"localization": _loc("adaptive", **UNIVERSAL)}),
        (
            {"localization": _loc("adaptive_per_update", taper="soft")},
            {"localization": _loc("adaptive_per_update", taper="soft", **UNIVERSAL)},
        ),
        (
            {"localization": {"name": "adaptive_projected"}},
            {"localization": _loc("adaptive_projected", threshold="adaptive", cutoff=0.3, **ALL)},
        ),
        (  # fixed without a cutoff was 0.3 in the projected one
            {"localization": _loc("adaptive_projected", threshold="fixed")},
            {"localization": _loc("adaptive_projected", threshold="fixed", cutoff=0.3, **ALL)},
        ),
        (  # what the user gave stays
            {"localization": _loc("adaptive_prior", threshold="fixed", cutoff=0.2)},
            {"localization": _loc("adaptive_prior", threshold="fixed", cutoff=0.2, **ALL)},
        ),
        (
            {"options": {"hyper_localization": "adaptive_prior"}},
            {"options": {"hyper_localization": _loc("adaptive_prior", **UNIVERSAL)}},
        ),
        (  # a local analysis selects with a localization of its own
            {"strategy": {"name": "local_analysis"}},
            {
                "strategy": {"name": "local_analysis"},
                "localization": _loc("adaptive_prior", **UNIVERSAL, **OWN),
            },
        ),
        (
            {"strategy": {"name": "local_rlmmac"}, "localization": {"name": "distance"}},
            {"strategy": {"name": "local_rlmmac"}, "localization": {"name": "distance"}},
        ),
        ({"strategy": {"name": "approx"}}, {"strategy": {"name": "approx"}}),
    ],
)
def test_old_snapshots_keep_the_estimated_threshold(
    method: dict[str, Any], expected: dict[str, Any]
) -> None:
    raw = {"method": json.loads(json.dumps(method))}
    composition._migrate_localization_threshold(raw)
    assert raw["method"] == expected


@pytest.mark.parametrize(
    ("strategy", "localization"),
    [
        ("approx", 'localization = { name = "adaptive_prior", options = { %s } }'),
        # Tapers rebuilt on resume, where the checkpoint does not hold them.
        (
            "approx",
            'localization = { name = "adaptive_prior", options = { taper = "sigmoid", '
            'taper_storage = "recompute"%s } }',
        ),
        ("approx", 'localization = { name = "adaptive_per_update", options = { %s } }'),
        ("approx", 'localization = { name = "adaptive_projected", options = { %s } }'),
        ("local_analysis", ""),
    ],
)
def test_an_older_run_resumes_with_its_own_threshold(
    linear_case: CaseFactory, strategy: str, localization: str
) -> None:
    """A run an older APEX started resumes exactly as one with the estimated threshold; the
    default is another (else the test would show nothing)."""

    def method(options: str) -> str:
        # After other options, a comma (TOML allows none at the end of an inline table).
        given = f", {options}" if options and "taper =" in localization else options
        text = localization % given if localization else ""
        if strategy == "local_analysis" and options:
            text = (
                'localization = { name = "adaptive_prior", options = { threshold = "universal" } }'
            )
        return (
            'name = "esmda"\noptions = { inflation = [2, 2] }\n'
            f'strategy = {{ name = "{strategy}", options = {{ energy = 1.0 }} }}\n{text}'
        )

    # The projected one's old default is PET's, 0.3 times the noise level.
    estimated = "adaptive" if "projected" in localization else "universal"
    old = method(f'threshold = "{estimated}"')
    reference = composition.start(linear_case(name="ref", method=old, ensemble_size=12).config)
    default = composition.start(linear_case(name="new", method=method(""), ensemble_size=12).config)
    assert not np.array_equal(default.posterior, reference.posterior)

    case = linear_case(name="old", method=old, ensemble_size=12)
    run_dir = case.directory / "runs" / "old"
    composition.start(case.config, max_steps=1)
    snapshot = json.loads((run_dir / "config.json").read_text())
    if strategy == "local_analysis":
        snapshot["method"]["localization"] = None
    else:
        del snapshot["method"]["localization"]["options"]["threshold"]
    (run_dir / "config.json").write_text(json.dumps(snapshot))
    (run_dir / "snapshot_version").write_text("8\n")
    assert SNAPSHOT_VERSION >= 9
    assert RunDirectory(run_dir).snapshot_version() == 8

    resumed = composition.resume(run_dir)

    np.testing.assert_array_equal(resumed.posterior, reference.posterior)


def test_an_older_run_with_constant_rows_counts_them_when_it_resumes(
    linear_case: CaseFactory,
) -> None:
    """The old noise level counted inactive cells: its resume must, though a new run does not."""

    def case(label: str, options: str) -> Any:  # noqa: ANN401 (the fixture's case)
        made = linear_case(
            name=label, ensemble_size=12,
            method='name = "esmda"\noptions = { inflation = [2, 2] }\n'
            'strategy = { name = "approx", options = {} }\n'
            f'localization = {{ name = "adaptive_per_update", options = {{ {options} }} }}',
        )  # fmt: skip
        document = composition.load_config(made.config).model_dump(mode="json", exclude_none=True)
        rng = np.random.default_rng(0)
        variables = document["state"]["variables"]
        arrays = {v["name"]: rng.standard_normal((v["size"], 12)) for v in variables}
        for values in arrays.values():
            values[0] = 0.5  # of three: with two, both rules would give a threshold of 0
        np.savez(made.directory / "stored.npz", **arrays)  # type: ignore[arg-type]
        options_ = {"ensemble_file": str(made.directory / "stored.npz")}
        document["prior"] = {"generator": {"name": "file", "options": options_}}
        return made, HistoryMatchConfig.model_validate(document)

    universal = 'threshold = "universal"'
    _, config = case("ref", universal + ', noise_rows = "all"')
    reference = composition.start_config(config).posterior
    _, config = case("new", universal)
    assert not np.array_equal(composition.start_config(config).posterior, reference)
    made, config = case("old", universal + ', noise_rows = "all"')
    composition.start_config(config, max_steps=1)
    run_dir = made.directory / "runs" / "old"
    snapshot = json.loads((run_dir / "config.json").read_text())
    del snapshot["method"]["localization"]["options"]["noise_rows"]
    (run_dir / "config.json").write_text(json.dumps(snapshot))
    (run_dir / "snapshot_version").write_text("8\n")
    np.testing.assert_array_equal(composition.resume(run_dir).posterior, reference)


def test_a_small_ensemble_is_refused_before_it_runs(linear_case: CaseFactory) -> None:
    """Nine members: ``3/sqrt(N)`` keeps nothing; the message names the ways out."""
    method = (
        'name = "esmda"\noptions = { inflation = [2, 2] }\n'
        'strategy = { name = "approx", options = {} }\n'
        'localization = { name = "adaptive_prior", options = {} }'
    )
    case = linear_case(name="small", method=method, ensemble_size=9)
    with pytest.raises(ConfigError, match=r"\[method.localization\].*give cutoff below 1, or"):
        composition.start(case.config)


def test_a_small_stored_prior_is_refused_before_it_runs(linear_case: CaseFactory) -> None:
    """A file gives the ensemble its size, so [prior] ensemble_size is unset; nine members were
    refused only at the first update, after their forecast (the coder's review)."""
    method = (
        'name = "esmda"\noptions = { inflation = [2, 2] }\n'
        'strategy = { name = "approx", options = {} }\n'
        'localization = { name = "adaptive_per_update", options = {} }'
    )
    case = linear_case(name="stored", method=method, ensemble_size=9)
    config = composition.load_config(case.config)
    rng = np.random.default_rng(0)
    stored = case.directory / "stored.npz"
    # The first array has another number of columns: the variable's own is read.
    arrays: dict[str, Any] = {"a_first": np.zeros((2, 50))}
    arrays |= {v.name: rng.standard_normal((v.size, 9)) for v in config.state.variables}
    np.savez(stored, **arrays)
    prior = {"generator": {"name": "file", "options": {"ensemble_file": str(stored)}}}
    document = config.model_dump(mode="json", exclude_none=True) | {"prior": prior}
    sized = type(config).model_validate(document)
    assert sized.prior.ensemble_size is None
    with pytest.raises(ConfigError, match="keeps nothing with 9 members"):
        composition.build_run(sized)


def test_a_snapshot_of_a_newer_apex_is_refused(linear_case: CaseFactory) -> None:
    """Its unset options mean the defaults of the version that wrote it."""
    case = linear_case(name="newer", ensemble_size=12)
    composition.start(case.config, max_steps=1)
    run_dir = case.directory / "runs" / "newer"
    (run_dir / "snapshot_version").write_text(f"{SNAPSHOT_VERSION + 1}\n")
    with pytest.raises(ConfigError, match="started by a newer APEX"):
        composition.resume(run_dir)


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ("", "fixed, 0.866 (3/sqrt(N)), 12 members"),
        ("cutoff = 0.4", "fixed, 0.4 (cutoff), 12 members"),
        ("threshold_scale = 0.5", "estimated (universal, threshold_scale = 0.5), 12 members"),
    ],
)
def test_the_chosen_threshold_is_logged_once(
    linear_case: CaseFactory, caplog: pytest.LogCaptureFixture, options: str, expected: str
) -> None:
    method = (
        'name = "esmda"\noptions = { inflation = [2, 2] }\n'
        'strategy = { name = "approx", options = {} }\n'
        f'localization = {{ name = "adaptive_per_update", options = {{ {options} }} }}'
    )
    case = linear_case(name="logged", method=method, ensemble_size=12)
    with caplog.at_level("INFO", logger="apex"):
        composition.start(case.config)
    lines = [r.getMessage() for r in caplog.records if "correlation threshold" in r.getMessage()]
    assert lines == [f"AdaptiveLocalization: correlation threshold {expected}"]


@pytest.mark.parametrize(
    ("name", "universal"),
    [
        ("adaptive_per_update", 'threshold = "universal"'),
        ("adaptive_projected", 'threshold = "universal", cutoff = 1.0'),
        ("adaptive_prior", 'threshold = "universal"'),
        ("adaptive_prior", 'taper_storage = "recompute", threshold = "universal"'),
    ],
)
def test_a_run_left_with_fewer_than_ten_members_goes_on(
    linear_case: CaseFactory, caplog: pytest.LogCaptureFixture, name: str, universal: str
) -> None:
    """Twelve members, of which three fail: the updates are those of the universal threshold,
    with a warning, and a resume is identical (the user's decision, 2026-12-16)."""

    def case(label: str, options: str) -> Any:  # noqa: ANN401 (the fixture's case)
        return linear_case(
            name=label,
            method='name = "esmda"\noptions = { inflation = [2, 2] }\n'
            'strategy = { name = "approx", options = {} }\n'
            f'localization = {{ name = "{name}", options = {{ {options} }} }}',
            ensemble_size=12, simulator_extra="fail_members = [1, 2, 3]",
            failures="[failures]\nmin_success_fraction = 0.5",
        )  # fmt: skip

    default = universal.partition("threshold =")[0].rstrip(", ")
    with caplog.at_level("WARNING", logger="apex"):
        left = composition.start(case("lost", default).config).posterior
    assert "9 members are left" in caplog.text
    assert left.shape[-1] == 9
    named = composition.start(case("named", universal).config).posterior
    np.testing.assert_array_equal(left, named)
    part = case("part", default)
    composition.start(part.config, max_steps=1)
    resumed = composition.resume(part.directory / "runs" / "part").posterior
    np.testing.assert_array_equal(resumed, left)


@pytest.mark.parametrize("strategy", ["adaptive_rows", "ert_adaptive"])
def test_the_per_row_strategies_go_on_with_fewer_than_ten_members(
    linear_case: CaseFactory, caplog: pytest.LogCaptureFixture, strategy: str
) -> None:
    """As the adaptive localizations (the user, 2026-12-16): they get the variables' sizes and
    the localization stream, whose state the checkpoint keeps, so a resume is identical."""
    if strategy == "ert_adaptive":
        pytest.importorskip("iterative_ensemble_smoother")

    def case(label: str) -> Any:  # noqa: ANN401 (the fixture's case)
        return linear_case(
            name=label,
            method='name = "esmda"\noptions = { inflation = [2, 2] }\n'
            f'strategy = {{ name = "{strategy}", options = {{}} }}',
            ensemble_size=12, simulator_extra="fail_members = [1, 2, 3]",
            failures="[failures]\nmin_success_fraction = 0.5",
        )  # fmt: skip

    with caplog.at_level("WARNING", logger="apex"):
        whole = composition.start(case("whole").config).posterior
    assert f"{strategy}: 9 members are left" in caplog.text
    assert whole.shape[-1] == 9
    part = case("part")
    composition.start(part.config, max_steps=1)
    resumed = composition.resume(part.directory / "runs" / "part").posterior
    np.testing.assert_array_equal(resumed, whole)


def test_a_high_default_threshold_is_warned_about(
    linear_case: CaseFactory, caplog: pytest.LogCaptureFixture
) -> None:
    """12 members: 3/sqrt(N) = 0.87; not with a cutoff of the user's, nor at 36."""
    warned = []
    for label, n, options in (("few", 12, ""), ("own", 12, "cutoff = 0.9"), ("more", 36, "")):
        method = (
            'name = "esmda"\noptions = { inflation = [2, 2] }\n'
            'strategy = { name = "approx", options = {} }\n'
            f'localization = {{ name = "adaptive_per_update", options = {{ {options} }} }}'
        )
        caplog.clear()
        with caplog.at_level("WARNING", logger="apex"):
            composition.start(linear_case(name=label, method=method, ensemble_size=n).config)
        warned.append("keeps only strong correlations" in caplog.text)
    assert warned == [True, False, False]


@pytest.mark.parametrize("name", ["adaptive_per_update", "adaptive_prior"])
def test_members_lost_at_a_later_update(
    linear_case: CaseFactory, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """Twelve at the first update, nine at the second: only the second taper is the universal
    one, and the prior localization keeps the taper it made with twelve."""
    from apex.algorithms.data_assimilation.localization import _AdaptiveBase
    from apex.simulation.analytic import LinearModel

    used: list[tuple[int, float | None]] = []
    fixed = _AdaptiveBase._fixed_or_none

    def recorded(self: _AdaptiveBase, members: int) -> float | None:
        used.append((members, fixed(self, members)))
        return used[-1][1]

    runs = LinearModel.run
    calls = []

    def failing(self: LinearModel, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        calls.append(1)
        if 12 < len(calls) <= 15:  # three members of the second forecast
            raise SimulationError("lost")
        return runs(self, *args, **kwargs)

    monkeypatch.setattr(_AdaptiveBase, "_fixed_or_none", recorded)
    monkeypatch.setattr(LinearModel, "run", failing)
    case = linear_case(
        name="later",
        method='name = "esmda"\noptions = { inflation = [2, 2] }\n'
        'strategy = { name = "approx", options = {} }\n'
        f'localization = {{ name = "{name}", options = {{}} }}',
        ensemble_size=12, failures="[failures]\nmin_success_fraction = 0.5",
    )  # fmt: skip
    result = composition.start(case.config)
    assert result.posterior.shape[-1] == 9
    first = (12, pytest.approx(3 / np.sqrt(12)))
    assert used == ([first] if name == "adaptive_prior" else [first, (9, None)])
