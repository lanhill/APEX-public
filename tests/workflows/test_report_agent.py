"""The report agent, on linear cases and scripted models (no live model).

Independent reference: the template's numbers are compared with the run's history
(``history.json``), which the report's facts do not read directly.
"""

import json
import re
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Literal, Protocol
from zipfile import BadZipFile

import pytest
from typer.testing import CliRunner

from apex.agents.common import close
from apex.agents.providers.stub import StubProvider
from apex.agents.reporter import (
    ComparedRun,
    DataComparison,
    KeyNumber,
    NarrativeReport,
    Reporter,
    RunChecks,
    RunReportFacts,
    Section,
    StopReason,
    StudyReportFacts,
    compare_data,
    fact_numbers,
    hold_warnings,
    reconcile,
    run_facts,
    run_rules,
    run_setup,
    run_stop,
    run_warnings,
    study_rules,
    warnings_section,
)
from apex.cli.main import app
from apex.core.llm import LLMUnavailable
from apex.domain.services import (
    Comparison,
    MetricComparison,
    PairedDifference,
    RunSteps,
    RunSummary,
    VariantStats,
)
from apex.services import composition
from apex.services.api import ApexService
from apex.storage.run_directory import RunDirectory


class Case(Protocol):
    """What the ``linear_case`` fixture (conftest.py) returns."""

    directory: Path
    config: Path


CaseFactory = Callable[..., Case]


def _run(linear_case: CaseFactory) -> Path:
    case = linear_case(ensemble_size=20)
    composition.start(case.config)
    return case.directory / "runs" / "case"


def test_the_template_reports_the_trajectory(tmp_path: Path, linear_case: CaseFactory) -> None:
    run_dir = _run(linear_case)

    result = Reporter(ApexService(tmp_path / "service"), None).run_report(run_dir)

    history = RunDirectory(run_dir).history()
    first, last = history[0].metrics, history[-1].metrics
    assert first is not None
    assert last is not None
    numbers = {n.name: n.value for n in result.report.key_numbers}
    assert numbers["rmse at step 0"] == pytest.approx(first["rmse"]["all"])
    assert numbers["rmse at step 4"] == pytest.approx(last["rmse"]["all"])
    assert numbers["data_mismatch at step 4"] == pytest.approx(history[-1].data_mismatch_mean)
    assert result.decided_by == "rules"
    assert "# History matching of case" in result.text
    assert "## Key numbers" in result.text
    assert "Corrections" not in result.text


def test_a_run_report_opens_with_a_summary_and_gives_the_setup(
    tmp_path: Path, linear_case: CaseFactory
) -> None:
    """A reported issue (#178): asked for the setup and parameters, the report had none, and it
    could not compare with another run."""
    run_dir = _run(linear_case)
    config = json.loads((run_dir / "config.json").read_text())

    result = Reporter(ApexService(tmp_path / "service"), None).run_report(run_dir)

    headings = [s.heading for s in result.report.sections]
    assert headings[:3] == ["Summary", "Overview", "Setup"]
    setup = next(s.text for s in result.report.sections if s.heading == "Setup")
    # Prose, not JSON (release-tester U8).
    assert f"**Method**: {config['method']['name']} (inflation = [" in setup
    assert '{"' not in setup
    assert "**Ensemble size**: 20" in setup
    assert "**Prior**" in setup
    assert "**Simulator**" in setup
    assert "Comparison" not in headings

    compared = Reporter(ApexService(tmp_path / "service"), None).run_report(run_dir, run_dir)

    text = next(s.text for s in compared.report.sections if s.heading == "Comparison")
    assert "The setups agree." in text
    seed = config["run"]["seed"]
    assert (
        f"Both runs used seed {seed}, with the same method, ensemble size and prior: the "
        "same prior ensemble."
    ) in text  # #237
    assert "- **rmse**:" in text
    # One data type: its mismatch is the total's, listed once (#325).
    assert "- **data_mismatch**:" in text
    assert "data_mismatch (y)" not in text

    other = tmp_path / "other_run"
    shutil.copytree(run_dir, other)
    changed = json.loads((other / "config.json").read_text())
    changed["simulator"]["name"] = "another"
    changed["run"]["seed"] = seed + 1
    (other / "config.json").write_text(json.dumps(changed))
    against = Reporter(ApexService(tmp_path / "service"), None).run_report(run_dir, other)
    text = next(s.text for s in against.report.sections if s.heading == "Comparison")
    assert "Setup differences: simulator." in text
    assert f"The seeds differ ({seed} here, {seed + 1} there)." in text
    original = config["simulator"]["name"]
    assert f"- simulator: {original} here, another there." in text  # #274: both values

    # #274 (2026-11-02): "localization and strategy differ" without the other run's values.
    changed["method"]["localization"] = {"name": "adaptive_prior"}
    changed["method"]["strategy"] = {"name": "approx", "options": {"energy": 0.9}}
    (other / "config.json").write_text(json.dumps(changed))
    against = Reporter(ApexService(tmp_path / "service"), None).run_report(run_dir, other)
    text = next(s.text for s in against.report.sections if s.heading == "Comparison")
    assert "- localization.name: not set here, adaptive_prior there." in text
    assert "- strategy.options.energy: " in text
    assert "0.9 there." in text


def _comparison(result: NarrativeReport) -> str:
    return next(s.text for s in result.sections if s.heading == "Comparison")


def test_a_comparison_says_whether_the_runs_used_the_same_data(
    tmp_path: Path, linear_case: CaseFactory
) -> None:
    """#325: a comparison left open whether both runs used the same observations."""
    case = linear_case(ensemble_size=20)
    composition.start(case.config)
    ours = case.directory / "runs" / "case"
    data = case.directory / "observations.csv"
    rows = [row.split(",") for row in data.read_text().splitlines()]
    reporter = Reporter(ApexService(tmp_path / "service"), None)

    def against(name: str, changed: list[list[str]], extra: str = "") -> str:
        (case.directory / f"{name}.csv").write_text("\n".join(map(",".join, changed)) + "\n")
        text = case.config.read_text().replace('name = "case"', f'name = "{name}"', 1)
        text = text.replace('"observations.csv"', f'"{name}.csv"') + extra
        (case.directory / f"{name}.toml").write_text(text)
        composition.start(case.directory / f"{name}.toml")
        return _comparison(reporter.run_report(ours, case.directory / "runs" / name).report)

    same = "Both runs used the same observations and error variances."
    assert same in _comparison(reporter.run_report(ours, ours).report)
    assert same in against("reordered", [rows[0], *reversed(rows[1:])])
    other = [*rows[:1], [*rows[1][:2], "9.0", rows[1][3]], *rows[2:]]
    assert "did not use the same observations" in against("values", other)
    looser = [rows[0], *([*r[:3], "1.0"] for r in rows[1:])]
    assert "with different error variances" in against("variances", looser)
    held = '\n[validation]\ntest = { datatypes = ["y"], times = ["t0"] }\n'
    assert "held out different data" in against("split", rows, held)

    # The same observations in another space: said as what it is, not as other observations.
    config = json.loads((ours / "config.json").read_text())
    moved = case.directory / "runs" / "transformed"
    shutil.copytree(ours, moved)
    config["data_transforms"] = [{"name": "wavelet", "options": {"threshold": 0.1}}]
    (moved / "config.json").write_text(json.dumps(config))
    assert "transformed them differently" in _comparison(reporter.run_report(ours, moved).report)
    (moved / "provenance.json").unlink()
    text = _comparison(reporter.run_report(ours, moved).report)
    assert "transformed has no record of what its observation files held" in text

    # The file has changed since the run read it: no claim about what it was.
    data.write_text(data.read_text().replace(rows[1][2], "9.0"))
    text = _comparison(reporter.run_report(ours, ours).report)
    assert "could not be checked: the observation file observations.csv has changed" in text
    data.unlink()
    assert "could not be read again" in _comparison(reporter.run_report(ours, ours).report)


def test_a_damaged_field_file_does_not_stop_a_report(
    tmp_path: Path, linear_case: CaseFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = _run(linear_case)

    def damaged(section: object) -> None:
        raise BadZipFile("File is not a zip file")

    monkeypatch.setattr("apex.agents.reporter.read_observation_section", damaged)
    data = compare_data(run_dir, run_dir)
    assert data.same_observations is None
    assert data.unknown == "the observations of case could not be read again"
    # A file's name is no result: a number in it cannot back a key number.
    named = data.model_copy(update={"unknown": "the observation file obs-1994.csv has changed"})
    assert 1994.0 not in set(fact_numbers(named))


def test_mismatches_that_rank_the_runs_differently_are_explained(
    tmp_path: Path, linear_case: CaseFactory
) -> None:
    """#325: a lower data_mismatch beside a higher normalized one was left unexplained."""
    run_dir = _run(linear_case)
    facts = run_facts(ApexService(tmp_path / "service"), run_dir)
    there = facts.summary.model_copy(deep=True)
    data = compare_data(run_dir, run_dir)
    facts.compared_with = ComparedRun(summary=there, setup={}, data=data)
    here = facts.summary.posterior_metrics
    here["data_mismatch"]["all"] = 16.7
    here["normalized_data_mismatch"]["all"] = 1.52
    there.posterior_metrics["data_mismatch"]["all"] = 18.5
    there.posterior_metrics["normalized_data_mismatch"]["all"] = 1.34

    text = _comparison(run_rules(facts))

    assert "The two mismatches rank the runs differently." in text
    assert "each member's own perturbed observations" in text
    advice = "On the same data, normalized_data_mismatch is the better one"
    assert advice in text
    facts.compared_with.data = DataComparison(same_observations=False, same_variances=None)
    text = _comparison(run_rules(facts))
    assert "rank the runs differently" in text
    assert advice not in text
    here["normalized_data_mismatch"]["all"] = float("nan")
    assert "rank the runs differently" not in _comparison(run_rules(facts))
    here["normalized_data_mismatch"]["all"] = 1.52
    there.posterior_metrics["normalized_data_mismatch"]["all"] = 1.6
    assert "rank the runs differently" not in _comparison(run_rules(facts))


def test_a_run_setup_shows_no_server_paths_and_names_prior_groups(tmp_path: Path) -> None:
    """The review of #178: paths nested in options (GMAC's constraints, lists of files)
    reached the report; grouped variables showed the default generator."""
    config = {
        "method": {"name": "gies", "strategy": {"name": "gmac", "options": {
            "constraints": [{"function": {"options": {"reference_file": "/srv/x/ref.npz"}}}],
            "files": ["/srv/x/a.npz", "relative/b.npz"]}}},
        "prior": {"ensemble_size": 10, "generator": {"name": "gaussian"},
                  "groups": {"latent": {"name": "gstools_pgs", "variables": ["z1", "z2"],
                                        "options": {"grid_file": "/srv/x/grid.npz"}}}},
        "simulator": {"name": "opm_flow"},
    }  # fmt: skip
    (tmp_path / "config.json").write_text(json.dumps(config))

    setup = run_setup(tmp_path)

    assert "/srv" not in json.dumps(setup)
    options = setup["strategy"]["options"]  # type: ignore[index]
    assert options["files"] == ["a.npz", "relative/b.npz"]  # only absolute paths reduced
    groups = setup["prior"]["groups"]  # type: ignore[index]
    assert groups["latent"]["name"] == "gstools_pgs"
    assert groups["latent"]["variables"] == ["z1", "z2"]


def test_numbers_the_facts_do_not_hold_are_dropped_and_shown(
    tmp_path: Path, linear_case: CaseFactory
) -> None:
    run_dir = _run(linear_case)
    history = RunDirectory(run_dir).history()
    rmse = history[-1].metrics["rmse"]["all"]  # type: ignore[index]
    answer = NarrativeReport(
        title="Case results",
        sections=[Section(heading="Result", text=f"The RMSE fell to {rmse:.3g}.")],
        key_numbers=[
            KeyNumber(name="posterior rmse", value=float(f"{rmse:.3g}"), source="steps"),
            KeyNumber(name="invented", value=123456.0, source="nowhere"),
        ],
    )
    stub = StubProvider([answer.model_dump_json()])

    service = ApexService(tmp_path / "service")

    result = Reporter(service, stub).run_report(run_dir)

    assert result.decided_by == "model"
    near = [n for n in fact_numbers(run_facts(service, run_dir)) if close(123456.0, n, 0.005)]
    assert not near, f"the invented number matches the facts' {near}"  # H47: says which
    assert [n.name for n in result.report.key_numbers] == ["posterior rmse"]  # rounded: kept
    assert "invented" in result.corrections[0]
    assert "## Corrections" in result.text
    assert "invented = 123456" in result.text
    assert result.trace.parent == run_dir / "agents"
    [request] = stub.requests
    assert "submit_run" not in [t.name for t in request.tools]


def test_reconcile_uses_a_relative_tolerance() -> None:
    report = NarrativeReport(
        title="t",
        sections=[Section(heading="h", text="x")],
        key_numbers=[
            KeyNumber(name="a", value=1.004, source="s"),
            KeyNumber(name="b", value=1.006, source="s"),
            KeyNumber(name="zero", value=0.0, source="s"),
        ],
    )

    kept, dropped = reconcile(report, [1.0, 0.0])

    assert [n.name for n in kept.key_numbers] == ["a", "zero"]
    assert len(dropped) == 1


def test_numbers_in_the_findings_evidence_are_facts() -> None:
    """Release-tester N30: the monitor's and the diagnosis' findings state their numbers in
    their evidence; a key number citing them is true and kept."""
    from pydantic import BaseModel

    class Facts(BaseModel):
        monitor: dict[str, object]
        causes: list[dict[str, str]]

    collapse = {"code": "ensemble_collapse", "evidence": "below 0.05: permx 0.0338"}
    facts = Facts(
        monitor={"findings": [collapse]},
        causes=[{"code": "overcorrection", "evidence": "permx 78.8% (> 10%)"}],
    )
    report = NarrativeReport(
        title="t",
        sections=[Section(heading="h", text="x")],
        key_numbers=[
            KeyNumber(name="spread", value=0.0338, source="monitor.findings"),
            KeyNumber(name="beyond 3 std (%)", value=78.8, source="causes"),
            KeyNumber(name="invented", value=0.5, source="nowhere"),
        ],
    )

    kept, dropped = reconcile(report, fact_numbers(facts))

    assert [n.name for n in kept.key_numbers] == ["spread", "beyond 3 std (%)"]
    assert len(dropped) == 1


@pytest.mark.parametrize("named", [False, True])
def test_what_identifies_a_run_is_no_fact(
    tmp_path: Path, linear_case: CaseFactory, named: bool
) -> None:
    """Release-tester H47: a run in a folder ``run-123412`` made an invented 123456 true.

    ``named``: the folder is the run's name, as it is by default, which the monitor's text
    repeats; also as the run a report compares with.
    """
    if named:
        case = linear_case(ensemble_size=20)
        text = case.config.read_text()
        assert 'name = "case"' in text
        case.config.write_text(text.replace('name = "case"', 'name = "run-123412"'))
        composition.start(case.config)
        [run_dir] = [p.parent for p in case.directory.rglob("run-123412/config.json")]
    else:
        run_dir = tmp_path / "run-123412" / "case"
        shutil.copytree(_run(linear_case), run_dir)

    facts = run_facts(ApexService(tmp_path / "service"), run_dir)

    assert "run-123412" in facts.summary.path  # the folder is in the facts...
    said = str(facts.monitor["summary"])
    assert ("run-123412" in said) is named
    assert facts.summary.provenance is not None
    facts.summary.provenance["start"]["host"]["name"] = "node-123457"
    facts.summary = facts.summary.model_copy(update={"run_id": "case-123458"})
    facts.compared_with = ComparedRun(summary=facts.summary, setup={})
    numbers = fact_numbers(facts)
    assert not [n for n in numbers if close(123456.0, n, 0.005)]  # ...its digits are no fact
    assert float(facts.summary.simulator_runs) in numbers  # the results still are
    figures = [float(x) for x in re.findall(r"\d+\.\d+", said.replace("run-123412", ""))]
    assert figures  # the data mismatch before and after, in the monitor's words
    assert set(figures) <= set(numbers)


def test_a_study_s_names_are_no_facts() -> None:
    comparison = Comparison(
        study="study-123412",
        replicates=3,
        reference="default",
        metrics=[],
        missing=["case-123413 / default / seed 7"],
        notes=["study-123412 has 2 cells left"],
    )
    comparison = comparison.model_copy(
        update={"metrics": [MetricComparison(case="case-123413", metric="rmse", variants=[],
                                             differences=[])]}
    )  # fmt: skip

    numbers = set(fact_numbers(StudyReportFacts(comparison=comparison)))
    assert numbers == {1.0, 2.0, 3.0, 7.0}  # 1: the schema version


def test_a_name_that_is_a_number_does_not_hide_the_text_s_numbers() -> None:
    from pydantic import BaseModel

    class Facts(BaseModel):
        name: str
        text: str

    assert fact_numbers(Facts(name="100", text="run 100: 100 members")) == [100.0, 100.0]
    assert fact_numbers(Facts(name="run 3", text="run 3 of 20, run 30, run 3.5")) == [
        20.0,
        30.0,
        3.5,
    ]


def test_a_path_in_a_findings_text_is_no_fact_but_its_numbers_are() -> None:
    from pydantic import BaseModel

    class Facts(BaseModel):
        evidence: list[str]

    facts = Facts(
        evidence=[
            "3 of 20 members failed in /srv/run-123412/case, 78.8% done",
            "see ~/cases/run-123413 (0.05)",
            "5/20 members, 12.5 sm3/day, ratio 1.5 / 2.5",
            "/4disk/run-123414/x: (3)/40,done 100%/50%;x",
        ]
    )

    assert fact_numbers(facts) == [
        3.0,
        20.0,
        78.8,
        0.05,
        5.0,
        20.0,
        12.5,
        1.5,
        2.5,
        3.0,
        40.0,
        100.0,
        50.0,
    ]


def test_a_study_report_marks_significant_differences() -> None:
    comparison = Comparison(
        study="loc",
        replicates=5,
        reference="baseline",
        metrics=[
            MetricComparison(
                case="c",
                metric="rmse:all",
                variants=[
                    VariantStats(variant="baseline", n=5, mean=0.5, std=0.1, minimum=0.4,
                                 maximum=0.6, values=[0.4, 0.5, 0.5, 0.5, 0.6]),
                    VariantStats(variant="adaptive", n=5, mean=0.3, std=0.05, minimum=0.25,
                                 maximum=0.35, values=[0.25, 0.3, 0.3, 0.3, 0.35]),
                ],
                differences=[
                    PairedDifference(variant="adaptive", reference="baseline", n=5,
                                     mean_difference=-0.2, standard_error=0.02, p_value=0.031),
                ],
            )
        ],
    )  # fmt: skip

    report = study_rules(StudyReportFacts(comparison=comparison))

    text = report.sections[1].text
    assert "adaptive minus baseline: -0.2, p = 0.031 (significant)" in text
    assert {n.value for n in report.key_numbers} == {-0.2, 0.5, 0.3}


def test_an_unavailable_model_gets_the_template(tmp_path: Path, linear_case: CaseFactory) -> None:
    run_dir = _run(linear_case)
    service = ApexService(tmp_path / "service")

    result = Reporter(service, StubProvider([LLMUnavailable("down")])).run_report(run_dir)

    assert result.decided_by == "fallback"
    assert "template, the model failed" in result.text


def test_the_command_writes_the_narrative(tmp_path: Path, linear_case: CaseFactory) -> None:
    run_dir = _run(linear_case)

    result = CliRunner().invoke(
        app, ["agent", "report", str(run_dir), "--no-llm", "--root", str(tmp_path / "service")]
    )

    assert result.exit_code == 0, result.output
    narrative = run_dir / "report" / "narrative.md"
    assert narrative.read_text().startswith("# History matching of case")
    both = CliRunner().invoke(app, ["agent", "report", str(run_dir), "--study", "x", "--no-llm"])
    assert both.exit_code == 1
    decision = next((run_dir / "agents").glob("report-*-decision.json"))
    assert json.loads(decision.read_text())["decided_by"] == "rules"


def _gies_run(linear_case: CaseFactory, max_iterations: int) -> Path:
    """Run GIES on the linear case for ``max_iterations`` (1: it cannot converge)."""
    case = linear_case(
        ensemble_size=20,
        method=f'name = "gies"\nmax_iterations = {max_iterations}\n'
        'strategy = { name = "rlmmac" }',
    )
    composition.start(case.config)
    return case.directory / "runs" / "case"


def test_a_run_that_did_not_converge_says_why_and_warns(
    tmp_path: Path, linear_case: CaseFactory
) -> None:
    """A reported issue (#259): a report said a run did not converge while its Warnings said
    "None were reported", and the assistant gave a cause no record held. The stop reason is
    a fact read from the run, and not converging is a warning in code."""
    run_dir = _gies_run(linear_case, max_iterations=1)
    service = ApexService(tmp_path / "service")

    facts = run_facts(service, run_dir)

    assert facts.summary.converged is False
    assert facts.stop is not None
    assert (facts.stop.code, facts.stop.recorded) == ("iteration_budget", True)
    assert "max_iterations = 1" in facts.stop.text
    assert facts.warnings[0].startswith("The run did not converge. It used its whole iteration")

    result = Reporter(service, None).run_report(run_dir)

    sections = {s.heading: s.text for s in result.report.sections}
    assert facts.stop.text in sections["Overview"]
    assert sections["Warnings"].startswith("- The run did not converge.")
    assert "None" not in sections["Warnings"]


def test_a_converged_or_scheduled_run_has_no_stop_warning(
    tmp_path: Path, linear_case: CaseFactory
) -> None:
    """#259: ES-MDA has no convergence test; its end is its schedule, not a warning."""
    run_dir = _run(linear_case)

    facts = run_facts(ApexService(tmp_path / "service"), run_dir)

    assert facts.stop is not None
    assert facts.stop.code == "schedule_complete"
    assert "fixed schedule of 4 update step(s)" in facts.stop.text
    assert not any("did not" in w for w in facts.warnings)


def _write_run(
    path: Path,
    *,
    complete: bool,
    converged: bool | None,
    events: list[dict[str, object]],
    method: dict[str, object] | None = None,
    last_accepted: bool = True,
    damping: float | None = None,
) -> Path:
    """Write the records :func:`run_stop` reads: four records, the last ``last_accepted``."""
    path.mkdir()
    method = method or {"name": "gies", "max_iterations": 5, "damping": {
        "name": "rlmmac", "options": {"data_mismatch_tolerance": 0.02}}}  # fmt: skip
    (path / "config.json").write_text(json.dumps({"method": method}))
    (path / "summary.json").write_text(json.dumps({"complete": complete, "converged": converged}))
    (path / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    history = [{"iteration": k, "data_mismatch_mean": 1.0, "data_mismatch_std": 0.1,
                "n_members": 10, "accepted": k < 3 or last_accepted} for k in range(4)]  # fmt: skip
    (path / "history.json").write_text(json.dumps(history))
    (path / "state.json").write_text(json.dumps({"algorithm": {"damping": damping}}))
    return path


def _summary(state: Literal["complete", "stopped"], converged: bool | None) -> RunSummary:
    return RunSummary(
        run_id=None, path="", name="r", method="gies", state=state, converged=converged,
        iterations=[0, 1, 2, 3], accepted_iterations=[0, 1, 3], posterior_iteration=3,
        selected_iteration=None, members=10, data_mismatch={}, metrics={},
        posterior_metrics={}, simulator_runs=40,
    )  # fmt: skip


def test_the_stop_reason_comes_from_the_records_or_is_not_recorded(tmp_path: Path) -> None:
    """#259: each way a run ends is read from its records; an unrecorded one says so."""
    stalled = _write_run(tmp_path / "stalled", complete=True, converged=True,
                         events=[{"event": "trial", "iteration": 3},
                                 {"event": "stalled", "iteration": 3, "stalls": 3}])  # fmt: skip
    assert run_stop(stalled, _summary("complete", True)).code == "stalled"

    stopped = _write_run(tmp_path / "stopped", complete=False, converged=False, events=[])
    stop = run_stop(stopped, _summary("stopped", False))
    assert (stop.code, stop.recorded) == ("stopped", False)
    assert "not recorded" in stop.text
    assert run_warnings(_summary("stopped", False), stop, [])[0].startswith(
        "The run did not finish."
    )

    asked = _write_run(tmp_path / "asked", complete=False, converged=False,
                       events=[{"event": "stopped_on_request", "iteration": 3}])  # fmt: skip
    assert run_stop(asked, _summary("stopped", False)).code == "stopped_on_request"
    resumed = _write_run(tmp_path / "resumed", complete=False, converged=False,
                         events=[{"event": "stopped_on_request"}, {"event": "resume"}])  # fmt: skip
    assert run_stop(resumed, _summary("stopped", False)).code == "stopped"
    limit = _write_run(tmp_path / "limit", complete=False, converged=False,
                       events=[{"event": "max_steps", "iteration": 3, "max_steps": 2}])  # fmt: skip
    stop = run_stop(limit, _summary("stopped", False))
    assert (stop.code, stop.recorded) == ("step_limit", True)
    assert "--max-steps" in stop.text


def test_a_converged_run_says_which_test_stopped_it(tmp_path: Path) -> None:
    """The review of #259: "converged" is not always an improving trial within the
    tolerance: a rejected one may be (converge_on_rejection, GN-EnRML's fixed step), and LM
    stops at its maximum damping. Each is told from the records."""
    improved = run_stop(_write_run(tmp_path / "improved", complete=True, converged=True,
                                   events=[]), _summary("complete", True))  # fmt: skip
    assert improved.text == ("It met its convergence test (relative data-mismatch tolerance 0.02).")
    twice = run_stop(_write_run(tmp_path / "twice", complete=True, converged=True,
                                events=[{"event": "converged", "iteration": 3}]),
                     _summary("complete", True))  # fmt: skip
    assert twice.text.endswith("two small improving trials in a row.")

    rejected = _write_run(tmp_path / "rejected", complete=True, converged=True, events=[],
                          last_accepted=False)  # fmt: skip
    stop = run_stop(rejected, _summary("complete", True))
    assert stop.text.startswith("A rejected trial changed the mean data mismatch")
    gn = _write_run(tmp_path / "gn", complete=True, converged=True, events=[],
                    method={"name": "gn_enrml", "max_iterations": 5},
                    last_accepted=False)  # fmt: skip
    assert run_stop(gn, _summary("complete", True)).text.startswith("A rejected trial")

    lm = {"name": "lm_enrml", "max_iterations": 5}
    at_max = _write_run(tmp_path / "lm_max", complete=True, converged=True, events=[],
                        method=lm, damping=1e10)  # fmt: skip
    stop = run_stop(at_max, _summary("complete", True))
    assert stop.code == "damping_maximum"
    assert "1e+10 >= 1e+10" in stop.text
    below = _write_run(tmp_path / "lm_below", complete=True, converged=True, events=[],
                       method=lm, damping=0.5)  # fmt: skip
    assert run_stop(below, _summary("complete", True)).code == "converged"

    # Events before the last resume belong to an earlier process (a crash).
    crashed: list[dict[str, object]] = [{"event": "stalled", "iteration": 3}, {"event": "resume"}]
    stale = _write_run(tmp_path / "stale", complete=True, converged=True, events=crashed)
    assert run_stop(stale, _summary("complete", True)).code == "converged"
    # cv_stop alone (before its checkpoint) is no stop; summary.json's flag decides.
    cv = _write_run(tmp_path / "cv", complete=True, converged=False,
                    events=[{"event": "cv_stop", "iteration": 3}])  # fmt: skip
    assert run_stop(cv, _summary("complete", False)).code == "iteration_budget"


def _steps() -> RunSteps:
    return RunSteps(workflow="history_matching", name="r", path="", method="gies",
                    status="stopped", forecasts=4, steps=[], metrics=[])  # fmt: skip


def test_a_running_run_is_not_reported_as_stopped(tmp_path: Path) -> None:
    """The review of #259: a run still running has complete = false, and was reported as
    stopped for an unrecorded reason, with a "did not finish" warning."""
    from apex.storage.locks import exclusive

    run = _write_run(tmp_path / "running", complete=False, converged=False, events=[])
    with exclusive(run):
        stop = run_stop(run, _summary("stopped", False))
        assert (stop.code, stop.recorded, stop.text) == (
            "running", True, "The run is still running.",
        )  # fmt: skip
        assert run_warnings(_summary("stopped", False), stop, []) == []
        # The report says running throughout (the re-review of #259).
        facts = RunReportFacts(summary=_summary("stopped", False), steps=_steps(), monitor={},
                               causes=[], stop=stop, warnings=[])  # fmt: skip
        text = {x.heading: x.text for x in run_rules(facts).sections}
        assert text["Summary"].startswith("gies on 10 members, still running")
        assert "stopped" not in text["Summary"]
        assert "did not converge" not in text["Summary"]
        assert text["Overview"].startswith("gies run **r** is running:")
        assert text["Overview"].endswith("The run is still running.")
        assert text["Warnings"].startswith("None so far: the run is still running")
    assert run_stop(run, _summary("stopped", False)).code == "stopped"


def test_the_warnings_say_what_was_checked(tmp_path: Path, linear_case: CaseFactory) -> None:
    """#321: a saved report said "None", and only the chat said what that rested on (the
    events, the spread). Code lists it, in a model's report too."""
    run_dir = _run(linear_case)
    service = ApexService(tmp_path / "service")
    answer = NarrativeReport(
        title="Report", sections=[Section(heading="Warnings", text="None were reported.")]
    )

    for provider in (None, StubProvider([answer.model_dump_json()])):
        result = Reporter(service, provider).run_report(run_dir)
        text = {s.heading: s.text for s in result.report.sections}["Warnings"]
        assert text.startswith("None: the run ended as planned")
        assert "**In the run's log**: no errors; no warnings." in text
        assert "**Members**: 20 left at the last accepted step, of 20." in text
        checks = run_facts(service, run_dir).checks
        assert checks is not None
        assert set(checks.spread_ratio) == {"x"}
        assert f"relative to the prior's: x {checks.spread_ratio['x']:.4g}." in text
        assert "fixed schedule" not in text  # how it ended is the overview's
        overview = next(s.text for s in result.report.sections if s.heading == "Overview")
        assert "It ran its fixed schedule of 4 update step(s)" in overview


def test_logged_warnings_are_not_reported_as_none(tmp_path: Path, linear_case: CaseFactory) -> None:
    """The run's own log holds warnings the rules do not judge; by name only, since a message
    may hold a path a guest must not see."""
    run_dir = _run(linear_case)
    with (run_dir / "events.jsonl").open("a") as log:
        for event in (
            {"level": "WARNING", "event": "diagnostics_override", "message": "m"},
            {"level": "WARNING", "event": "diagnostics_override", "message": "m"},
            {"level": "WARNING", "message": "cannot read /srv/secret/file"},
            {"level": "ERROR", "message": "final_ensemble_failed"},
        ):
            log.write(json.dumps(event) + "\n")

    result = Reporter(ApexService(tmp_path / "service"), None).run_report(run_dir)

    text = {s.heading: s.text for s in result.report.sections}["Warnings"]
    assert "None" not in text
    assert "the run logged warnings or errors (below)" in text
    assert "1 error: final_ensemble_failed (1); " in text
    assert "3 warnings: diagnostics_override (2), unnamed (1)." in text
    assert "/srv/secret" not in result.text


def test_errors_before_a_resume_are_told_apart(tmp_path: Path, linear_case: CaseFactory) -> None:
    """A run that failed, was resumed and finished did not fail; a report says when."""
    run_dir = _run(linear_case)
    log = run_dir / "events.jsonl"
    failed = [{"level": "ERROR", "event": "run_failed"}, {"level": "INFO", "event": "resume"}]
    log.write_text("".join(json.dumps(e) + "\n" for e in failed) + log.read_text())

    result = Reporter(ApexService(tmp_path / "service"), None).run_report(run_dir)

    text = {s.heading: s.text for s in result.report.sections}["Warnings"]
    assert "**In the run's log since it was last resumed**: no errors; no warnings." in text
    assert "**In the log before that**: 1 error: run_failed (1); no warnings." in text
    assert not text.startswith("None")


def _checked_facts(checks: RunChecks) -> RunReportFacts:
    stop = StopReason(code="converged", recorded=True, text="It met its test.", evidence=[])
    return RunReportFacts(summary=_summary("complete", True), steps=_steps(), monitor={},
                          causes=[], stop=stop, warnings=[], checks=checks)  # fmt: skip


def test_what_could_not_be_checked_is_said() -> None:
    checks = RunChecks(has_log=False, logged_warnings={}, logged_errors={}, members_prior=98,
                       members_now=98, members_configured=False, spread_ratio={},
                       spread_unknown=["z"])  # fmt: skip

    text = warnings_section(_checked_facts(checks)).text

    assert "The run's log** is missing or empty, so it was not checked." in text
    assert "of 98 that the prior's forecast kept." in text
    assert "z not known (no spread in the prior)" in text


def test_how_often_the_log_names_an_event_is_no_fact() -> None:
    checks = RunChecks(has_log=True, logged_warnings={"member_retry": 137}, logged_errors={},
                       members_prior=50, members_now=49, spread_ratio={"x": 0.27})  # fmt: skip

    numbers = fact_numbers(_checked_facts(checks))

    assert 137.0 not in numbers
    assert {49.0, 0.27} <= set(numbers)


@pytest.mark.parametrize("said", ["Prose.", "- a\n  wrapped", "1. a\n2. b", "| 1 | 2 |", "  \n"])
def test_the_stop_reason_is_a_paragraph_of_its_own(said: str) -> None:
    """It read as the end of a list's last item; a blank section must not fail the report."""
    checks = RunChecks(has_log=True, logged_warnings={}, logged_errors={}, members_prior=9,
                       members_now=9, spread_ratio={})  # fmt: skip
    report = NarrativeReport(title="T", sections=[
        Section(heading="Warnings", text="None."),
        Section(heading="Results", text=said)])  # fmt: skip

    held, _ = hold_warnings(report, _checked_facts(checks))

    warnings, results = held.sections
    assert "It met its test." not in warnings.text
    assert results.text == f"{said.rstrip()}\n\nIt met its test."


def test_a_step_limited_run_says_so(tmp_path: Path, linear_case: CaseFactory) -> None:
    """The review of #259: a run stopped by --max-steps read "not recorded"; the workflow
    logs the limit as an event."""
    case = linear_case(ensemble_size=20, method='name = "gies"\nmax_iterations = 5\n'
                       'strategy = { name = "rlmmac" }')  # fmt: skip
    composition.start(case.config, max_steps=1)
    run_dir = case.directory / "runs" / "case"

    facts = run_facts(ApexService(tmp_path / "service"), run_dir)

    assert facts.stop is not None
    assert (facts.stop.code, facts.stop.recorded) == ("step_limit", True)
    assert facts.warnings[0].startswith("The run did not finish. It stopped after its step")


def test_a_cross_validation_stop_is_no_convergence_warning(
    tmp_path: Path, well_case: Callable[..., Case]
) -> None:
    """The review of #259: a run stopped by cross validation (converged false) was warned
    of as not converging, and the model's report then got a false correction."""
    case = well_case(validation='[validation]\ncv = { wells = ["P7", "P8"] }\n'
                     'stopping = { name = "patience", options = { patience = 2 } }')  # fmt: skip
    composition.start(case.config)
    run_dir = case.directory / "runs" / "case"
    service = ApexService(tmp_path / "service")

    facts = run_facts(service, run_dir)

    assert facts.stop is not None
    assert facts.stop.code == "cross_validation"
    assert not any(w.startswith("The run did not") for w in facts.warnings)
    answer = NarrativeReport(title="Report", sections=[
        Section(heading="Overview", text="Cross validation stopped it."),
        Section(heading="Warnings", text="None."),
    ])  # fmt: skip
    stub = StubProvider([answer.model_dump_json()])
    result = Reporter(service, stub).run_report(run_dir)
    assert not any("did not converge" in c for c in result.corrections)


def test_an_adaptive_rows_run_reports_its_localization(tmp_path: Path) -> None:
    """The review of #261: the setup of an adaptive_rows run showed no localization."""
    run = tmp_path / "rows"
    run.mkdir()
    (run / "config.json").write_text(json.dumps({"method": {
        "name": "esmda", "strategy": {"name": "adaptive_rows", "options": {}},
        "localization": None}}))  # fmt: skip

    setup = run_setup(run)

    assert list(setup)[:3] == ["method", "strategy", "localization"]
    assert setup["localization"] == "within the strategy adaptive_rows (it localizes by itself)"


def test_a_chop_run_reports_its_own_localization(tmp_path: Path) -> None:
    """#324: CHOP's length scales localize its update; its set-up showed no localization."""
    run = tmp_path / "chop"
    run.mkdir()
    (run / "config.json").write_text(json.dumps({"method": {
        "name": "chop", "options": {}, "strategy": None, "localization": None}}))  # fmt: skip

    assert str(run_setup(run)["localization"]).startswith("within the method chop (")


def test_a_model_report_saying_no_warnings_gets_the_recorded_ones(
    tmp_path: Path, linear_case: CaseFactory
) -> None:
    """#259: the model's "Warnings: None were reported" of a run that did not converge is
    replaced by the facts' warnings, and listed as a correction."""
    run_dir = _gies_run(linear_case, max_iterations=1)
    answer = NarrativeReport(
        title="Report",
        sections=[
            Section(heading="Summary", text="The run did not converge."),
            Section(heading="Warnings", text="None were reported."),
        ],
    )
    stub = StubProvider([answer.model_dump_json()])

    result = Reporter(ApexService(tmp_path / "service"), stub).run_report(run_dir)

    assert result.decided_by == "model"
    sections = {s.heading: s.text for s in result.report.sections}
    assert sections["Warnings"].startswith("- The run did not converge. It used its whole")
    assert "None were reported" not in result.text
    assert any("left out recorded warnings" in c for c in result.corrections)
    [request] = stub.requests
    assert "stop.recorded" in request.messages[0].content


def test_a_model_report_keeps_the_stop_reason_and_accurate_warnings(
    tmp_path: Path, linear_case: CaseFactory
) -> None:
    """The review of #259: the model's overview gets the facts' stop reason; a warnings
    section that mentions every warning keeps its prose; "converged" is not "did not
    converge"."""
    run_dir = _gies_run(linear_case, max_iterations=1)
    service = ApexService(tmp_path / "service")
    facts = run_facts(service, run_dir)
    assert facts.stop is not None
    others = [w for w in facts.warnings if not w.startswith("The run did not")]
    codes = " ".join(w.split(" (")[0] for w in others)

    def answer(warning: str) -> str:
        return NarrativeReport(title="Report", sections=[
            Section(heading="Overview", text="A GIES run."),
            Section(heading="Warnings", text=f"{warning} {codes}".strip()),
        ]).model_dump_json()  # fmt: skip

    stub = StubProvider([answer("The run did not converge; more iterations may help.")])
    result = Reporter(service, stub).run_report(run_dir)
    sections = {s.heading: s.text for s in result.report.sections}
    assert sections["Overview"] == f"A GIES run.\n\n{facts.stop.text}"
    assert sections["Warnings"].startswith("- The run did not converge. It used")
    # The model's warning prose is dropped, even when complete: it may carry an inferred
    # cause, the #259 failure (the re-review).
    assert "more iterations may help" not in result.text
    assert not any("left out" in c for c in result.corrections)

    stub = StubProvider([answer("It converged.")])
    result = Reporter(service, stub).run_report(run_dir)
    assert any("left out recorded warnings" in c for c in result.corrections)


def test_a_budget_stop_says_how_its_trials_split_and_what_the_budget_counts(
    tmp_path: Path,
) -> None:
    """A reported issue (2026-11-15): a GIES run with max_iterations = 4 made 4 trials, 2
    accepted and 2 rejected; the report said "2 steps after the prior" and "its whole
    iteration budget (max_iterations = 4)", and the assistant read a stop before the budget.
    The stop and the overview say the trials; GIES's counting is said only where it holds."""
    # _summary's records: 3 trials after the prior, 2 accepted (iterations 1 and 3).
    gies = {"name": "gies", "max_iterations": 3, "strategy": {"name": "rlmmac"}}
    run = _write_run(tmp_path / "gies", complete=True, converged=False, events=[], method=gies)
    stop = run_stop(run, _summary("complete", False))
    assert stop.code == "iteration_budget"
    assert "It made 3 update trials after the prior: 2 accepted, 1 rejected." in stop.text
    assert "GIES's max_iterations counts trials, accepted or rejected" in stop.text
    assert stop.text.endswith("these 3 trials were the budget.")
    assert "result is step" not in stop.text  # cross validation may select another (review)
    # CHOP on GIES's loop (its default inner method) counts the same way.
    chop = {"name": "chop", "max_iterations": 3, "options": {}}
    run = _write_run(tmp_path / "chop", complete=True, converged=False, events=[], method=chop)
    assert "counts trials" in run_stop(run, _summary("complete", False)).text

    # Outer iterations (max_trials_per_iteration): the split, but no claim about counting.
    outer = {**gies, "options": {"max_trials_per_iteration": 3}}
    run = _write_run(tmp_path / "outer", complete=True, converged=False, events=[], method=outer)
    stop = run_stop(run, _summary("complete", False))
    assert "2 accepted, 1 rejected." in stop.text
    assert "counts trials" not in stop.text
    # Another budget than the trials made: no claim either.
    other = {**gies, "max_iterations": 5}
    run = _write_run(tmp_path / "other", complete=True, converged=False, events=[], method=other)
    assert "counts trials" not in run_stop(run, _summary("complete", False)).text

    # The overview names the rejected trials, as the run page does.
    facts = RunReportFacts(summary=_summary("complete", False), steps=_steps(), monitor={},
                           causes=[], stop=stop, warnings=[])  # fmt: skip
    overview = {x.heading: x.text for x in run_rules(facts).sections}["Overview"]
    assert "after the prior (1 rejected trial), " in overview
    # An older summary without accepted iterations says nothing of the split.
    older = _summary("complete", False).model_copy(update={"accepted_iterations": []})
    run = _write_run(tmp_path / "older", complete=True, converged=False, events=[], method=gies)
    assert "trials" not in run_stop(run, older).text
