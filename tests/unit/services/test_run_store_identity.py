"""The run store's stack id: the program by its version, the deck by content."""

import shutil
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from apex.core.errors import ConfigError
from apex.core.simulation import MemberInput
from apex.domain import DataKey
from apex.domain.config import HistoryMatchConfig
from apex.services import composition
from apex.services.run_store import refuse_remote, stack_identity


class _Flow:
    """Stands for the deck simulator: only its reported version is asked."""

    def __init__(self, version: str | None) -> None:
        self._version = version

    def version(self) -> str | None:
        return self._version

    def run(self, member: MemberInput, keys: Sequence[DataKey]) -> NDArray[np.float64]:
        raise AssertionError("never run")


def _case(folder: Path, *, wrapper: str = "#!/bin/sh\nexec flow \"$@\"\n",
          deck: str = "RUNSPEC\n", args: str = "[]") -> HistoryMatchConfig:  # fmt: skip
    model = folder / "model"
    model.mkdir(parents=True, exist_ok=True)
    (model / "MODEL.DATA").write_text(deck)
    (model / "flow_wrapper.sh").write_text(wrapper)
    (folder / "observations.csv").write_text(
        "time,datatype,value,variance\n2024-02-01,WOPR:P1,1.0,0.01\n"
    )
    path = folder / "case.toml"
    path.write_text(f"""
[run]
name = "case"
seed = 1

[[state.variables]]
name = "poro"
size = 3

[prior]
ensemble_size = 4
generator = {{ name = "gaussian", options = {{ mean = 0.2, std = 0.01 }} }}

[observations]
file = "observations.csv"

[case]
kind = "real"

[simulator]
name = "opm_flow"

[simulator.options]
deck_template_file = "model/MODEL.DATA"
executable = "{model}/flow_wrapper.sh"
flow_args = {args}

[execution]
name = "serial"

[method]
name = "es"
""")
    return composition.load_config(path)


def test_a_changed_wrapper_script_keeps_the_stack_and_a_changed_deck_does_not(
    tmp_path: Path,
) -> None:
    """A wrapper's retry policy changes which runs succeed, not their values."""
    flow = _Flow("flow 2026.04")
    first = stack_identity(_case(tmp_path / "a"), flow)
    retries = stack_identity(_case(tmp_path / "b", wrapper="#!/bin/sh\n# 3 attempts\n"), flow)
    assert retries.stack_id == first.stack_id
    assert first.programs == ((tmp_path / "a" / "model" / "flow_wrapper.sh").resolve(),)
    assert first.version == "flow 2026.04"

    deck = stack_identity(_case(tmp_path / "c", deck="RUNSPEC\nOIL\n"), flow)
    assert deck.stack_id != first.stack_id
    version = stack_identity(_case(tmp_path / "a"), _Flow("flow 2026.10"))
    assert version.stack_id != first.stack_id
    arguments = stack_identity(_case(tmp_path / "d", args='["--threads-per-process=2"]'), flow)
    assert arguments.stack_id != first.stack_id


def test_a_copied_case_is_the_same_stack(tmp_path: Path) -> None:
    flow = _Flow("flow 2026.04")
    first = stack_identity(_case(tmp_path / "a"), flow)
    shutil.copytree(tmp_path / "a", tmp_path / "copy")
    toml = tmp_path / "copy" / "case.toml"
    toml.write_text(toml.read_text().replace(str(tmp_path / "a"), str(tmp_path / "copy")))
    copy = composition.load_config(toml)
    assert stack_identity(copy, flow).stack_id == first.stack_id


def test_a_simulator_without_a_version_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="reports no version"):
        stack_identity(_case(tmp_path), _Flow(None))


def test_a_remote_executor_is_refused() -> None:
    class Remote:
        remote = True

    with pytest.raises(ConfigError, match='mode = "files"'):
        refuse_remote(Remote())  # type: ignore[arg-type]
    refuse_remote(object())  # type: ignore[arg-type]


def test_a_builds_recorder_goes_innermost_and_remote_mode_is_refused(tmp_path: Path) -> None:
    """surrogate_case(record=...) wraps the deck simulator first (collect builds its stack so)."""
    from apex.services import surrogates
    from apex.simulation.opm_flow import OPMFlowSimulator

    config = _case(tmp_path)
    keys, variances = surrogates.case_keys(config, "observations")
    wrapped: list[object] = []

    def record(simulator: object, executor: object) -> object:
        wrapped.append(simulator)
        return ("recorded", simulator)

    case = surrogates.surrogate_case(
        config, keys, variances, execution=None, output_dir=tmp_path / "out",
        record=record,  # type: ignore[arg-type]
    )  # fmt: skip
    assert len(wrapped) == 1
    assert isinstance(wrapped[0], OPMFlowSimulator)
    assert case.simulator == ("recorded", wrapped[0])  # type: ignore[comparison-overlap]  # no parameterizations
    plain = surrogates.surrogate_case(config, keys, variances, execution=None,
                                      output_dir=tmp_path / "out")  # fmt: skip
    assert isinstance(plain.simulator, OPMFlowSimulator)

    class Remote:
        remote = True

    from apex.core.plugins import executors

    real = executors.create

    def create(name: str, **options: object) -> object:
        return Remote() if name == "serial" else real(name, **options)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(executors, "create", create)
        with pytest.raises(ConfigError, match='mode = "files"'):
            surrogates.surrogate_case(config, keys, variances, execution=None,
                                      output_dir=tmp_path / "out", record=record)  # type: ignore[arg-type]  # fmt: skip


def test_the_stack_id_depends_on_the_simulator_section_only(tmp_path: Path) -> None:
    """A collect (raw case) and surrogate_case's copy (deck alone, its own [execution] and
    output folder) must agree, as must an import of the same case's run."""
    flow = _Flow("flow 2026.04")
    config = _case(tmp_path)
    first = stack_identity(config, flow).stack_id
    changed = config.model_copy(
        update={
            "run": config.run.model_copy(update={"output_dir": tmp_path / "elsewhere"}),
            "execution": config.execution.model_copy(update={"name": "process"}),
        }
    )
    assert stack_identity(changed, flow).stack_id == first


def test_stores_and_collections_in_the_deck_folder_leave_the_stack_and_other_files_do_not(
    tmp_path: Path,
) -> None:
    """Runs stored beside the deck must not change the stack's id (an integration finding)."""
    import numpy as np

    from apex.services.run_store import recording
    from apex.storage.run_store import RunStore, StoredRunMeta, input_digest

    flow = _Flow("flow 2026.04")
    config = _case(tmp_path)
    first = stack_identity(config, flow).stack_id
    model = tmp_path / "model"
    store = RunStore(model / "store")
    inputs = {"poro": np.ones(3)}
    (tmp_path / "MODEL.SMSPEC").write_bytes(b"x")
    store.put(StoredRunMeta(stack_id=first, input_digest=input_digest(inputs), producer="t",
                            source="prior", case_name="MODEL", created="now"),
              inputs, [tmp_path / "MODEL.SMSPEC"])  # fmt: skip
    (model / "collections" / "c1").mkdir(parents=True)
    (model / "collections" / "c1" / "collect.json").write_text("{}")
    (model / "collections" / "c1" / "collect.jsonl").write_text("{}\n")
    assert stack_identity(config, flow).stack_id == first

    (model / "notes.txt").write_text("a stray file is the deck folder's: it counts")
    assert stack_identity(config, flow).stack_id != first

    with pytest.raises(ConfigError, match="inside the deck's folder"):
        recording(config, flow, store, producer="t", source="prior")


def test_options_that_never_change_a_run_leave_the_stack(tmp_path: Path) -> None:
    """The reviewer's finding: keep_files or a time limit must not hide stored runs."""
    flow = _Flow("flow 2026.04")
    config = _case(tmp_path)
    first = stack_identity(config, flow).stack_id
    assert config.simulator is not None
    for change in ({"keep_files": False}, {"timeout_s": 99.0},
                   {"transient_patterns": ["licence"]}):  # fmt: skip
        options = {**config.simulator.options, **change}
        changed = config.model_copy(
            update={"simulator": config.simulator.model_copy(update={"options": options})}
        )
        assert stack_identity(changed, flow).stack_id == first, change


def test_fidelity_levels_are_refused(tmp_path: Path) -> None:
    config = _case(tmp_path)
    assert config.simulator is not None
    options = {**config.simulator.options, "levels": [{"first": 0, "size": 2}]}
    leveled = config.model_copy(
        update={"simulator": config.simulator.model_copy(update={"options": options})}
    )
    with pytest.raises(ConfigError, match="fidelity levels"):
        stack_identity(leveled, _Flow("flow 2026.04"))


def test_the_version_is_the_one_where_members_run(tmp_path: Path) -> None:
    """With the ssh executor the hosts' program names the stack, not this machine's."""

    class Hosts:
        def __init__(self, version: str | None) -> None:
            self.version = version

        def program_version(self, simulator: object) -> str | None:
            return self.version

    config = _case(tmp_path)
    here = stack_identity(config, _Flow("flow 2026.10"))
    hosts = stack_identity(config, _Flow("flow 2026.10"), Hosts("flow 2026.04"))  # type: ignore[arg-type]
    assert hosts.version == "flow 2026.04"
    assert hosts.stack_id != here.stack_id
    assert hosts.stack_id == stack_identity(config, _Flow("flow 2026.04")).stack_id
    with pytest.raises(ConfigError, match="different ones"):
        stack_identity(config, _Flow("flow 2026.10"), Hosts(None))  # type: ignore[arg-type]
