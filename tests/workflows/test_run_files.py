"""Smaller run directories, end to end on generated linear cases.

References in the algorithm's state, intermediate iterates in float32, and no resume state
after the end. The reference is the same run with every file kept: a run must end with the
same posterior and history either way, a resume must stay bit-identical, and a compacted
iterate must hold exactly the float32 rounding of the full one.
"""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from apex.core.errors import WorkflowError
from apex.services import composition
from apex.storage.run_directory import FLOAT32_KEY, REFERENCE_PREFIX, RunDirectory
from apex.testing import CaseFactory, WellCaseFactory
from apex.workflows import history_matching

GIES_METHOD = (
    'name = "gies"\nstrategy = { name = "rlmmac", options = { energy = 1.0 } }\n'
    "schedule = { data_mismatch_tolerance = 1e-9 }\nmax_iterations = 40"
)
KEEP_ALL = '[output]\nintermediate_iterates = "float64"\nkeep_resume_state = true'
SELECT = '[validation]\ncv = { wells = ["P7", "P8"] }\nstopping = { name = "select" }'
#: The CV minimum of ``well_case`` (tests/workflows/test_cross_validation.py).
MINIMUM = 2


def _iterates(run_dir: Path) -> dict[int, dict[str, Any]]:
    """Each saved iterate's arrays, read raw (as written: references and float32 unresolved)."""
    found = {}
    for path in (run_dir / "checkpoints").glob("iter_*.npz"):
        with np.load(path) as data:
            found[int(path.stem.removeprefix("iter_"))] = {k: data[k] for k in data.files}
    return found


def _compacted(run_dir: Path) -> set[int]:
    return {k for k, arrays in _iterates(run_dir).items() if FLOAT32_KEY in arrays}


@pytest.fixture
def references_for_every_array(monkeypatch: pytest.MonkeyPatch) -> None:
    """References for arrays of any size (the linear cases' are far below 1 MiB)."""
    monkeypatch.setattr(history_matching, "REFERENCE_MIN_BYTES", 0)


@pytest.mark.usefixtures("references_for_every_array")
@pytest.mark.parametrize("method", ["esmda", "gies"])
def test_a_resumed_run_with_references_and_compaction_is_identical(
    linear_case: CaseFactory, method: str
) -> None:
    kwargs: dict[str, Any] = {"method": GIES_METHOD} if method == "gies" else {}
    whole = linear_case(name="whole", ensemble_size=40, **kwargs)
    parts = linear_case(name="parts", ensemble_size=40, **kwargs)
    kept = linear_case(name="kept", ensemble_size=40, failures=KEEP_ALL, **kwargs)

    reference = composition.start(whole.config)
    first = composition.start(parts.config, max_steps=2)
    run_dir = parts.directory / "runs" / "parts"
    # Stopped by --max-steps: the resume state stays, with its state a reference.
    [state_file] = (run_dir / "checkpoints").glob("algorithm_state_*.npz")
    with np.load(state_file) as data:
        assert any(k.startswith(REFERENCE_PREFIX) for k in data.files)
    resumed = composition.resume(run_dir)
    unchanged = composition.start(kept.config)

    assert not first.complete
    np.testing.assert_array_equal(resumed.posterior, reference.posterior)
    assert resumed.history == reference.history
    np.testing.assert_array_equal(unchanged.posterior, reference.posterior)
    assert unchanged.history == reference.history
    # Every intermediate iterate compacted; the prior and the last kept whole.
    full = _iterates(kept.directory / "runs" / "kept")
    last = max(full)
    assert last >= 3
    for directory in (whole.directory / "runs" / "whole", run_dir):
        assert _compacted(directory) == set(full) - {0, last}
        loaded = RunDirectory(directory)
        for k, arrays in full.items():
            state = loaded.load_arrays(f"iter_{k}")["state"]
            assert state.dtype == np.float64
            expected = arrays["state"]
            if k not in (0, last):
                expected = expected.astype(np.float32).astype(np.float64)
            np.testing.assert_array_equal(state, expected)
            np.testing.assert_array_equal(
                loaded.load_arrays(f"iter_{k}")["predicted"], arrays["predicted"]
            )
    assert _compacted(kept.directory / "runs" / "kept") == set()


def test_a_completed_run_drops_its_resume_state_and_resumes_to_its_result(
    linear_case: CaseFactory,
) -> None:
    case = linear_case(method=GIES_METHOD, ensemble_size=30)
    kept = linear_case(name="kept", method=GIES_METHOD, ensemble_size=30, failures=KEEP_ALL)

    result = composition.start(case.config)
    composition.start(kept.config)

    run_dir = case.directory / "runs" / "case"
    assert result.complete
    assert not list((run_dir / "checkpoints").glob("algorithm_state_*.npz"))
    assert json.loads((run_dir / "state.json").read_text())["resume_state"] == "removed"
    history = RunDirectory(run_dir).history_dicts()
    # A resume of a complete run continues nothing and gives its result, as it always did.
    resumed = composition.resume(run_dir)
    np.testing.assert_array_equal(resumed.posterior, result.posterior)
    np.testing.assert_array_equal(resumed.member_ids, result.member_ids)
    assert resumed.history == result.history
    assert (resumed.converged, resumed.complete) == (result.converged, True)
    assert RunDirectory(run_dir).history_dicts() == history
    # The results need none of it: the run's own reader still loads everything.
    results = composition.load_results(run_dir)
    assert results.iterate(results.final_iteration).state_float32 is False
    assert results.iterate(1).state_float32 is True
    kept_dir = kept.directory / "runs" / "kept"
    assert list((kept_dir / "checkpoints").glob("algorithm_state_*.npz"))
    assert "resume_state" not in json.loads((kept_dir / "state.json").read_text())


def test_the_cross_validation_selection_stays_whole(well_case: WellCaseFactory) -> None:
    """The minimum-CV iterate is the posterior: it is never compacted, the later ones are."""
    case = well_case(validation=SELECT)

    result = composition.start(case.config)

    run_dir = case.directory / "runs" / "case"
    assert result.selected_iteration == MINIMUM
    resumed = composition.resume(run_dir)  # the resume state removed: the stored result
    assert resumed.selected_iteration == MINIMUM
    assert resumed.stopped_by_cv == result.stopped_by_cv
    np.testing.assert_array_equal(resumed.posterior, result.posterior)
    compacted = _compacted(run_dir)
    saved = set(_iterates(run_dir))
    assert not compacted & {0, MINIMUM, max(saved)}
    assert compacted == saved - {0, MINIMUM, max(saved)}
    posterior = RunDirectory(run_dir).load_arrays("posterior")
    np.testing.assert_array_equal(posterior["x"], _iterates(run_dir)[MINIMUM]["state"])


def test_a_stopping_rule_defers_compaction_to_the_end(well_case: WellCaseFactory) -> None:
    """The rule is replayed over the surviving members at every accepted iterate, so a
    member dropped later can make an earlier iterate its selection again: nothing is rounded
    before the run completes (a regression of the first draft, found in review)."""
    case = well_case(validation=SELECT)
    run_dir = case.directory / "runs" / "case"

    composition.start(case.config, max_steps=MINIMUM + 2)
    assert len(_iterates(run_dir)) > MINIMUM + 1
    assert _compacted(run_dir) == set()
    composition.resume(run_dir)

    saved = set(_iterates(run_dir))
    assert _compacted(run_dir) == saved - {0, MINIMUM, max(saved)}


def test_a_run_of_an_older_snapshot_keeps_every_file(linear_case: CaseFactory) -> None:
    """Snapshot version 7: resumed, it keeps float64 iterates and its resume state."""
    case = linear_case(method=GIES_METHOD, ensemble_size=30)
    run_dir = case.directory / "runs" / "case"
    composition.start(case.config, max_steps=1)
    # As written before revision 2: no new options in the snapshot, version 7.
    snapshot = json.loads((run_dir / "config.json").read_text())
    for key in ("intermediate_iterates", "keep_resume_state"):
        snapshot["output"].pop(key)
    (run_dir / "config.json").write_text(json.dumps(snapshot))
    (run_dir / "snapshot_version").write_text("7\n")

    result = composition.resume(run_dir)

    assert result.complete
    assert _compacted(run_dir) == set()
    assert list((run_dir / "checkpoints").glob("algorithm_state_*.npz"))


def test_references_resolve_and_fail_loudly(tmp_path: Path) -> None:
    run_dir = RunDirectory(tmp_path / "run")
    state = np.arange(12.0).reshape(4, 3)
    run_dir.save_arrays("iter_1", {"state": state})
    run_dir.save_arrays("algorithm_state_1", {"other": np.ones(2)}, {"state": "iter_1:state"})

    loaded = run_dir.load_arrays("algorithm_state_1")
    np.testing.assert_array_equal(loaded["state"], state)
    assert set(loaded) == {"state", "other"}
    with pytest.raises(ValueError, match="may not start"):
        run_dir.save_arrays("bad", {REFERENCE_PREFIX + "x": state})
    # A compacted target is refused: its values are no longer the state's.
    assert run_dir.compact_iterate("iter_1")
    with pytest.raises(WorkflowError, match="compacted"):
        run_dir.load_arrays("algorithm_state_1")
    (run_dir.checkpoints / "iter_1.npz").unlink()
    with pytest.raises(WorkflowError, match="cannot be read"):
        run_dir.load_arrays("algorithm_state_1")


def test_compaction_leaves_values_float32_cannot_hold(tmp_path: Path) -> None:
    run_dir = RunDirectory(tmp_path / "run")
    run_dir.save_arrays("iter_2", {"state": np.array([[1e300, 1.0]])})
    run_dir.save_arrays("iter_3", {"state": np.array([[np.nan, -0.0, 1.0 / 3.0]])})

    assert not run_dir.compact_iterate("iter_2")
    assert run_dir.compact_iterate("iter_3")
    assert not run_dir.compact_iterate("iter_3")  # once only
    loaded = run_dir.load_arrays("iter_3")
    assert loaded["state"].dtype == np.float64
    assert np.isnan(loaded["state"][0, 0])
    assert np.signbit(loaded["state"][0, 1])
    assert loaded["state"][0, 2] == np.float64(np.float32(1.0 / 3.0))
    assert [str(k) for k in loaded[FLOAT32_KEY]] == ["state"]


def test_the_defaults_keep_less() -> None:
    from apex.domain.config import OutputSection

    output = OutputSection()
    assert output.keep_simulations == "failed_and_last"
    assert output.intermediate_iterates == "float32"
    assert output.keep_resume_state is False


def test_an_iterate_whose_member_decks_are_kept_stays_whole(tmp_path: Path) -> None:
    """``apex runstore import`` files such members under their inputs: those must be the ones
    they ran with. A failed member's folder, or one without deck files (a remote member's
    note, a simulator writing none), does not count."""
    run_dir = RunDirectory(tmp_path / "run")
    member = run_dir.simulation_dir(2, 0)
    member.mkdir(parents=True)
    (member / "REMOTE.json").write_text("{}")
    assert not history_matching.members_kept(run_dir, 2)
    (member / "MODEL.DATA").write_text("RUNSPEC\n")
    assert history_matching.members_kept(run_dir, 2)
    run_dir.mark_failed(2, 0, "diverged")
    assert not history_matching.members_kept(run_dir, 2)
    assert not history_matching.members_kept(run_dir, 3)


@pytest.mark.parametrize("policy", ["all", "failed", "failed_and_last"])
def test_member_folders_without_decks_do_not_stop_compaction(
    linear_case: CaseFactory, policy: str
) -> None:
    case = linear_case(
        ensemble_size=8,
        simulator_extra="write_files = true\nfail_members = [3]",
        failures="[failures]\nmin_success_fraction = 0.5\n\n"
        f'[output]\nkeep_simulations = "{policy}"',
    )
    composition.start(case.config)

    assert _compacted(case.directory / "runs" / "case") == {1, 2, 3}


def test_runstore_import_refuses_a_compacted_iterate(linear_case: CaseFactory) -> None:
    """Its members' states, read for the import (a linear run itself has no version to file)."""
    from apex.core.errors import ConfigError
    from apex.services import run_store

    case = linear_case(ensemble_size=8)
    composition.start(case.config)

    run_dir = case.directory / "runs" / "case"
    config = composition.load_config(case.config)
    layout = composition.build_layout(config)
    assert 2 in _compacted(run_dir)
    with pytest.raises(ConfigError, match="stored in float32"):
        run_store._member_states(run_dir, config, layout, 2, None)
    states, _ = run_store._member_states(run_dir, config, layout, 0, None)
    assert states["x"].dtype == np.float64


def test_values_below_float32s_normal_range_stay_whole(tmp_path: Path) -> None:
    run_dir = RunDirectory(tmp_path / "run")
    run_dir.save_arrays("iter_4", {"state": np.array([[1e-40, 1.0, 0.0]])})

    assert not run_dir.compact_iterate("iter_4")
    assert run_dir.load_arrays("iter_4")["state"][0, 0] == 1e-40
