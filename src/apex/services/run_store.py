"""The run store's identities and recording, as workflows compose them.

:func:`stack_identity` names a simulator stack by what decides its results, and nothing
else: the simulator, the version its program reports, its options and its deck template's
folder by content. The stored files are the deck simulator's own, so nothing outside the
``[simulator]`` section counts: not ``[execution]`` or ``[run]``, nor a ``[model_error]`` or
``[geophysics]`` stacked over the deck (the recorder stands innermost, under them). A collect
and an import of a run of the same case therefore agree on the id. Unlike a surrogate's provenance
(:func:`apex.services.surrogates.stack_provenance`), the program itself is left out, both as
an option (the role ``executable``) and as a file in the template's folder: a wrapper script
that retries or falls back is identified by the version it reports (``--version``, which it
must pass through), and each run records its attempts and solver fallback. The APEX commit is
left out too, so runs survive code changes.
"""

import hashlib
import json
import logging
import os
import re
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from apex.core.errors import ConfigError
from apex.core.service_files import is_service_file, service_roots
from apex.core.simulation import Executor, MemberInput, Simulator
from apex.domain.config import HistoryMatchConfig
from apex.domain.observations import DataKey
from apex.domain.optimization import OptimizationConfig
from apex.domain.run_store import input_digest
from apex.domain.state import StateLayout
from apex.services.identity import OUTPUT_DIRS, code_version
from apex.services.plugins import option_roles
from apex.simulation.recording import DefaultMeta, RecordingSimulator, recorder, summary_files
from apex.storage.provenance import file_hash
from apex.storage.run_store import STORE_MARKER, HalfMirroredRun, RunStore

logger = logging.getLogger(__name__)

#: Bumped when what a stack id hashes changes.
_STACK_FORMAT = 2


@dataclass(frozen=True)
class StackIdentity:
    """A simulator stack's id in the run store, and the provenance it was computed from.

    Attributes
    ----------
    stack_id
        SHA-256 in hexadecimal.
    version
        The version the program reported where the members run.
    programs
        The program files left out of the deck's digest.
    """

    stack_id: str
    version: str
    programs: tuple[Path, ...]


def _digest(document: object) -> str:
    return hashlib.sha256(
        json.dumps(document, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


#: Options that never change a run's values: where files are kept, time limits, the
#: transient failures retried, licences. A simulator plugin adds its own in
#: ``result_neutral_options``.
NEUTRAL_OPTIONS = frozenset({"keep_files", "timeout_s", "transient_patterns", "licenses"})


def _left_out_options(simulator: str) -> set[str]:
    """Options left out of the stack's id: programs (named by version) and neutral ones."""
    from apex.core.plugins import simulators

    programs = {name for name, role in option_roles("simulators", simulator).items()
                if role is not None and role.kind in {"executable", "remote_program"}}  # fmt: skip
    declared = getattr(simulators.factory(simulator), "result_neutral_options", ())
    return programs | NEUTRAL_OPTIONS | set(declared)


#: Files marking a folder that holds outputs of the store's producers, never inputs: a run
#: store's root (written by :class:`~apex.storage.run_store.RunStore`) and a collection's.
_OUTPUT_MARKERS = (STORE_MARKER, "collect.json")


def _folder_digest(folder: Path, left_out: set[Path]) -> str:
    """SHA-256 of the folder's input files, as run identity's tree hash, but ``left_out``.

    Output folders (run identity's, and any run store or collection, by their markers) and
    hidden files are skipped, so storing a run never changes the stack it is stored under.
    Any other file added to the folder does change it: the folder is the deck's.
    """
    digest = hashlib.sha256()
    services = service_roots(folder)
    for root, dirs, files in os.walk(folder):
        here = Path(root)
        dirs[:] = sorted(
            d for d in dirs
            if d not in OUTPUT_DIRS and not d.startswith(".")
            and not any((here / d / m).exists() for m in _OUTPUT_MARKERS)
        )  # fmt: skip
        for name in sorted(files):
            path = here / name
            if name.startswith(".") or not path.is_file() or path.resolve() in left_out:
                continue
            if is_service_file(path, services):
                continue
            digest.update(str(path.relative_to(folder)).encode())
            digest.update(file_hash(path).encode())
    return digest.hexdigest()


def _contents(value: object, left_out: set[Path]) -> object:
    if isinstance(value, dict):
        return {k: _contents(v, left_out) for k, v in sorted(value.items())}
    if isinstance(value, list):
        return [_contents(v, left_out) for v in value]
    if isinstance(value, str) and ("/" in value or value.endswith((".npz", ".npy", ".csv"))):
        path = Path(value)
        if path.is_file():
            return {"file_sha256": file_hash(path)}
        if path.is_dir():
            return {"dir_sha256": _folder_digest(path, left_out)}
    return value


def stack_identity(
    case: HistoryMatchConfig | OptimizationConfig,
    simulator: Simulator,
    executor: Executor | None = None,
    *,
    version: str | None = None,
) -> StackIdentity:
    """Return the run-store id of the case's simulator stack.

    ``version``: the program's version the runs were made with, when known otherwise (an
    import of past runs takes the run's recorded one); else it is asked as below.

    ``simulator`` is the stack's innermost simulator. The program's version is asked of
    ``executor`` where it runs members elsewhere (its ``program_version``: the ssh executor's
    hosts), else of the simulator here.

    Raises
    ------
    ConfigError
        If the case has no simulator, its program reports no version (runs of another
        program could be taken for its runs), or it has fidelity levels (``levels``,
        ``upscale``: a member's id picks its deck, which its inputs do not show).
    """
    if case.simulator is None:
        raise ConfigError("the run store needs a [simulator]")
    options = json.loads(case.simulator.model_dump_json())["options"]
    if options.get("levels") or options.get("upscale"):
        raise ConfigError(
            "the run store does not keep runs of fidelity levels yet (levels, upscale): a "
            "member's id picks its deck, so equal inputs need not give equal runs"
        )
    probe = getattr(executor, "program_version", None)
    if version is not None:
        pass
    elif callable(probe):
        version = probe(simulator)
    else:
        asked = getattr(simulator, "version", None)
        version = asked() if callable(asked) else None
    if not version:
        raise ConfigError(
            f"the simulator {case.simulator.name!r} reports no version where its members run "
            "(or the hosts report different ones): the run store identifies the program by "
            "it (a wrapper script must pass --version through)"
        )
    programs: set[Path] = set()
    for name in _left_out_options(case.simulator.name):
        value = options.pop(name, None)
        if isinstance(value, str) and "/" in value and Path(value).is_file():
            programs.add(Path(value).resolve())
    template = options.get("deck_template_file")
    if template is not None and not Path(str(template)).is_file():
        raise ConfigError(f"the deck template {template} does not exist")
    if template is not None and "member_id" in Path(str(template)).read_text(errors="replace"):
        logger.warning(
            "the deck template %s mentions member_id: if a run depends on it, equal inputs "
            "need not give equal runs, and the run store would take one for the other",
            template, extra={"event": "run_store_member_id"},
        )  # fmt: skip
    document = {
        "format": _STACK_FORMAT,
        "simulator": case.simulator.name,
        "simulator_version": str(version),
        "options": _contents(options, programs),
        "deck": None if template is None else _folder_digest(Path(str(template)).parent, programs),
    }
    return StackIdentity(_digest(document), str(version), tuple(sorted(programs)))


def refuse_remote(executor: Executor) -> None:
    """Refuse an executor that runs whole stacks elsewhere (the ssh executor's remote mode).

    There the simulator runs on the hosts and its files never come back, so nothing could
    be recorded here; the ssh executor's ``files`` mode brings them back.

    Raises
    ------
    ConfigError
        If ``executor`` is remote.
    """
    if getattr(executor, "remote", False):
        raise ConfigError(
            "the run store records runs whose files come back to this machine: the ssh "
            'executor\'s remote mode runs whole stacks on the hosts; use mode = "files"'
        )


def recording(
    case: HistoryMatchConfig | OptimizationConfig,
    simulator: Simulator,
    store: RunStore,
    *,
    executor: Executor | None = None,
    producer: str,
    source: str,
    run: str | None = None,
    extra: Mapping[str, str | int | float | bool] | None = None,
) -> RecordingSimulator:
    """Wrap a stack's innermost simulator so that each successful run is stored.

    Use it innermost, over the deck simulator, before fields and parameterizations
    (``surrogate_case(record=...)``): the stored inputs and their digest are the member's
    state as the deck simulator gets it.

    ``executor`` is where the members run (the program's version is asked of it).

    Raises
    ------
    ConfigError
        As :func:`stack_identity`, if ``simulator`` leaves no files to store, or if the
        store lies inside the deck's folder.
    """
    identity = stack_identity(case, simulator, executor)
    template = case.simulator.options.get("deck_template_file") if case.simulator else None
    if template is not None:
        deck = Path(str(template)).parent.resolve()
        if store.root.resolve().is_relative_to(deck):
            raise ConfigError(
                f"the run store {store.root} lies inside the deck's folder {deck}: keep it "
                "elsewhere (the folder is the stack's identity, and the store is no input)"
            )
    meta = DefaultMeta(
        stack_id=identity.stack_id,
        producer=producer,
        source=source,
        run=run,
        apex_commit=code_version()["commit"],
        extra=dict(extra or {}),
    )
    try:
        return recorder(simulator, store, meta)
    except TypeError as error:
        raise ConfigError(str(error)) from error


@dataclass(frozen=True)
class ImportResult:
    """What :func:`import_run` did.

    Attributes
    ----------
    stack_id
        The stack the runs were stored under.
    stored
        Members stored now.
    present
        Members the store already held.
    skipped
        Members left out, with the reason (failed, unfinished, missing).
    """

    stack_id: str
    stored: tuple[int, ...]
    present: tuple[int, ...]
    skipped: Mapping[int, str]


#: OPM Flow's and Eclipse's last line of a run that ended normally, in its PRT.
_NORMAL_END = re.compile(r"End of simulation|Normal end of ECLIPSE", re.IGNORECASE)


def _files_of(deck: Simulator, case: Path) -> list[Path]:
    """Return a case's files to store: the simulator's ``stored_files``, else its summaries."""
    files_of = getattr(deck, "stored_files", None)
    return list(files_of(case)) if callable(files_of) else summary_files(case)


#: Simulators that always write a PRT: a member of theirs without one did not run through.
_WRITES_PRT = frozenset({"opm_flow", "eclipse"})


def _unfinished(
    case: Path, deck: Simulator, keys: Sequence[DataKey], last: str | None, simulator: str
) -> str:
    """Return why a member's kept files are not a finished run ("" when they are)."""
    prt = case.with_suffix(".PRT")
    if simulator in _WRITES_PRT and not prt.is_file():
        return f"no PRT ({simulator} always writes one)"
    if prt.is_file():
        with prt.open("rb") as handle:
            handle.seek(max(0, prt.stat().st_size - 65536))
            tail = handle.read().decode(errors="replace")
        if not _NORMAL_END.search(tail):
            return "its PRT does not end normally"
    if not _files_of(deck, case):
        return "no summary files"
    read = getattr(deck, "read", None)
    if not callable(read):
        return "the simulator reads no files"
    wanted = list(keys) + ([DataKey(last, "TIME")] if last is not None else [])
    try:
        values = np.asarray(read(case, wanted), dtype=np.float64)
    except Exception as error:  # noqa: BLE001 (any unreadable summary is an unfinished run)
        return f"its summary does not give every key to the schedule's end ({error})"
    if not np.all(np.isfinite(values)):
        return "its summary holds non-finite values"
    return ""


def import_run(
    run_dir: Path,
    store: RunStore,
    *,
    iteration: int = 0,
    ensemble_file: Path | None = None,
    source: str | None = None,
) -> ImportResult:
    """Store the finished member runs a history-matching run kept.

    Its ``simulations/iter_<iteration>/member_<id>/`` folders, each member's state from the
    iterate's checkpoint, else (iteration 0) the run's prior drawn again from its
    configuration, else ``ensemble_file`` (one ``(size, n)`` array per state variable, the
    columns being member ids), which also overrides the others. A member is stored only if
    it finished: no failure marker, a PRT that ends normally (when there is one), and a
    summary that gives the case's observation keys and the schedule's last report date. Its
    attempts are counted from the ``<case>.attempt<N>.PRT`` files a wrapper keeps of failed
    attempts. The run's lock is held throughout, so a live run is refused.

    Raises
    ------
    ConfigError
        As :func:`stack_identity`, or if the run is not a history-matching run's folder or
        its members' states cannot be found.
    DirectoryLocked
        If the run is live.
    """
    from apex.core.plugins import executors
    from apex.services import composition
    from apex.services.surrogates import _deck_alone as deck_alone
    from apex.simulation.deck import DECK_NAME, schedule_summary
    from apex.storage.inputs import read_observation_section
    from apex.storage.locks import exclusive
    from apex.storage.run_directory import RunDirectory
    from apex.workflows.parameterization import PropertyMap

    directory = RunDirectory(run_dir)
    if not (directory.path / "config.json").is_file():
        raise ConfigError(f"{run_dir} is not a history-matching run's folder (no config.json)")
    with exclusive(directory.path, "runstore import"):
        snapshot = composition.snapshot_config(directory)
        if snapshot.model_error is not None:
            raise ConfigError(
                "a run with [model_error] is not imported yet: its state holds the model "
                "error's parameters, which the deck's runs never saw"
            )
        made_with = _recorded_version(directory.path, snapshot)
        config = deck_alone(snapshot)
        layout = composition.build_layout(config)
        properties = PropertyMap(composition.build_parameterizations(config), layout)
        states, ids = _member_states(directory.path, config, layout, iteration, ensemble_file)
        deck = composition.forecast_stack(config, layout, checks=False).simulator
        assert config.execution is not None
        executor = executors.create(config.execution.name, **config.execution.options)
        identity = stack_identity(config, deck, executor, version=made_with)
        keys = [k for k in read_observation_section(config.observations).keys if k.index is None]
        template = config.simulator.options.get("deck_template_file") if config.simulator else None
        last = None
        if template is not None:
            case_dir = config.simulator.options.get("case_dir") if config.simulator else None
            summary = schedule_summary(
                Path(str(template)), None if case_dir is None else Path(str(case_dir))
            )
            dates = summary.get("dates")
            last = str(dates[-1]) if isinstance(dates, list) and dates else None
            if summary.get("tstep"):
                logger.warning(
                    "the deck's schedule has TSTEP: its last DATES may not be its end, so a "
                    "member stopped after it would pass the end check",
                    extra={"event": "runstore_import_tstep"},
                )
        meta = DefaultMeta(
            stack_id=identity.stack_id, producer="import",
            source=source or ("prior" if iteration == 0 else "iterate"),
            run=directory.path.name, apex_commit=code_version()["commit"],
        )  # fmt: skip
        stored, present, skipped = [], [], {}
        for column, member in enumerate(ids):
            folder = directory.simulation_dir(iteration, member)
            case = folder / DECK_NAME
            if not folder.is_dir():
                skipped[member] = "no kept folder"
                continue
            if (folder / directory.FAILED_MARKER).exists():
                skipped[member] = "marked failed"
                continue
            simulator = config.simulator.name if config.simulator is not None else ""
            why = _unfinished(case, deck, keys, last, simulator) or _other_version(case, made_with)
            if why:
                skipped[member] = why
                continue
            state = {name: block[:, column] for name, block in states.items()}
            inputs = properties.member(state)
            digest = input_digest(inputs)
            if store.has(identity.stack_id, digest):
                present.append(member)
                continue
            attempts = 1 + len(list(folder.glob(f"{DECK_NAME}.attempt*.PRT")))
            described = meta(MemberInput(member, inputs), digest, DECK_NAME).model_copy(
                update={"attempts": attempts}
            )
            try:
                store.put(described, inputs, _files_of(deck, case))
            except HalfMirroredRun as error:  # the other copy holds it; the mirror completes it
                skipped[member] = f"not stored: {error}"
                continue
            stored.append(member)
    return ImportResult(identity.stack_id, tuple(stored), tuple(present), skipped)


#: OPM Flow's version line in a PRT's banner.
_PRT_VERSION = re.compile(r"Flow Version\s*=\s*(\S+)")


def _recorded_version(run_dir: Path, config: HistoryMatchConfig) -> str:
    """Return the program version a run was made with, from its ``provenance.json``.

    The hosts' one where members ran elsewhere (all the same), else the simulator's; the
    run's input files (deck template, prior, observations) must be unchanged since. Files
    the deck includes are not recorded by a run, so their changes are not seen (a limit).

    Raises
    ------
    ConfigError
        If the run recorded no version, its hosts several, or an input file has changed.
    """
    from apex.services.composition import _input_files as input_files

    path = run_dir / "provenance.json"
    if not path.is_file():
        raise ConfigError(f"{run_dir} has no provenance.json: the runs' program is unknown")
    document = json.loads(path.read_text())
    # The start and every resume: a resume on another version leaves the run's members of
    # two programs, so it is refused; likewise inputs that differ from any record's.
    records = [document.get("start") or {}, *(document.get("resumes") or [])]
    versions: set[str] = set()
    for record in records:
        hosts = (record.get("execution") or {}).get("hosts") or []
        found = {str(h["version"]) for h in hosts if h.get("version")}
        if not found and (record.get("simulator") or {}).get("version"):
            found = {str(record["simulator"]["version"])}
        versions |= found
    if len(versions) > 1:
        raise ConfigError(
            f"{run_dir} ran with different program versions (start, resumes, hosts): "
            f"{sorted(versions)}; its members cannot be filed under one"
        )
    if not versions:
        raise ConfigError(f"{run_dir} recorded no program version: its runs cannot be filed")
    version = versions.pop()
    # Every record's: members simulated before a resume used the start's inputs.
    current = {
        name: file_hash(Path(path)) if Path(path).is_file() else "missing"
        for name, path in input_files(config).items()
    }
    changed = sorted({
        name
        for record in records
        for name, before in (record.get("inputs") or {}).items()
        if name in current and before != current[name]
    })  # fmt: skip
    if changed:
        raise ConfigError(
            f"{run_dir}: these inputs changed since the run ({', '.join(changed)}); "
            "its members' runs are not the case's as it is now"
        )
    return str(version)


def _other_version(case: Path, version: str) -> str:
    """Return why a member's PRT names another program version ("" when it agrees)."""
    prt = case.with_suffix(".PRT")
    if not prt.is_file():
        return ""
    with prt.open("rb") as handle:
        head = handle.read(65536).decode(errors="replace")
    found = _PRT_VERSION.search(head)
    if found is None or found.group(1) == version.split()[-1]:
        return ""
    return f"its PRT names Flow {found.group(1)}, not the run's {version}"


def _member_states(
    run_dir: Path,
    config: HistoryMatchConfig,
    layout: StateLayout,
    iteration: int,
    ensemble_file: Path | None,
) -> tuple[dict[str, NDArray[np.float64]], list[int]]:
    """Return the members' states ``{name: (size, n)}`` and their ids, as import_run says."""
    from apex.services import composition
    from apex.storage.run_results import RunResults

    if ensemble_file is not None:
        if Path(ensemble_file).suffix != ".npz":
            raise ConfigError(f"{ensemble_file}: give an .npz with one array per state variable")
        try:
            loaded = np.load(ensemble_file, allow_pickle=False)
        except (OSError, ValueError, zipfile.BadZipFile) as error:
            raise ConfigError(f"{ensemble_file} cannot be read: {error}") from error
        if not isinstance(loaded, np.lib.npyio.NpzFile):
            raise ConfigError(f"{ensemble_file}: give an .npz with one array per state variable")
        with loaded as arrays:
            missing = [v.name for v in layout.variables if v.name not in arrays.files]
            if missing:
                raise ConfigError(f"{ensemble_file} lacks the state variables {missing}")
            states = {v.name: np.asarray(arrays[v.name], dtype=np.float64)
                      for v in layout.variables}  # fmt: skip
        shapes = {name: block.shape for name, block in states.items()}
        sizes = {v.name: v.size for v in layout.variables}
        columns = {shape[-1] for shape in shapes.values() if len(shape) == 2}
        if any(len(s) != 2 or s[0] != sizes[n] for n, s in shapes.items()) or len(columns) != 1:
            raise ConfigError(
                f"{ensemble_file}: each variable must be (size, n) with one n; got {shapes}"
            )
        return states, list(range(columns.pop()))
    from apex.storage.run_directory import RunDirectory

    checkpointed = (Path(run_dir) / "checkpoints" / f"iter_{iteration}.npz").is_file()
    if checkpointed and RunDirectory(run_dir).history():
        iterate = RunResults(run_dir, layout).iterate(iteration)  # its errors are loud
        if iterate.state_float32:
            # The members ran on the unrounded state; filing their
            # outputs under the rounded inputs would give them inputs they were not run with.
            raise ConfigError(
                f"{run_dir}: iterate {iteration}'s state is stored in float32 (an intermediate "
                "iterate, [output] intermediate_iterates), not the inputs its members ran with; "
                "import the prior, the posterior or the last iterate, or give the members' "
                "states (--ensemble)"
            )
        return dict(iterate.state), [int(m) for m in iterate.member_ids]
    if iteration != 0:
        raise ConfigError(
            f"{run_dir} kept no iterate {iteration}; give its members' states (--ensemble)"
        )
    # The run stopped before its prior forecast was checkpointed: its prior drawn again from
    # the run's configuration and seed, the first draw of its prior stream, as the run's.
    logger.warning(
        "%s kept no checkpoint of iterate 0: its prior is drawn again from its configuration",
        run_dir, extra={"event": "runstore_import_prior_redrawn"},
    )  # fmt: skip
    run = composition.build_run(config, surrogate=False)
    ensemble = composition.draw_prior(run)
    return layout.split(np.asarray(ensemble, dtype=np.float64)), list(range(ensemble.shape[1]))


@dataclass(frozen=True)
class MirrorResult:
    """What :func:`mirror` copied, each way: the runs (their ``meta.json``) new there."""

    to_target: int
    to_source: int


#: A stored run's description, by its place under a store's root.
_META_PATH = "/*/runs/*/*/meta.json"


def _rsync(
    source: str, target: str | None, ssh: str, *options: str, listed: str | None = None
) -> list[str]:
    """Run one rsync ``source`` → ``target`` (``None``: list only); return its output lines."""
    import subprocess

    ends = [f"{source.rstrip('/')}/"] + ([] if target is None else [f"{target.rstrip('/')}/"])
    command = ["rsync", "-rlt", "-s", "--ignore-existing", "-e", ssh, *options, *ends]
    completed = subprocess.run(
        command, capture_output=True, text=True, check=False,
        input=listed, stdin=None if listed is not None else subprocess.DEVNULL,
    )  # fmt: skip
    if completed.returncode != 0:
        partial = " (a partial transfer: run the mirror again)" if completed.returncode in (
            23, 24) else ""  # fmt: skip
        raise ConfigError(
            f"rsync {source} → {target or '(list)'} failed ({completed.returncode}){partial}: "
            f"{completed.stderr.strip()[-500:]}"
        )
    return completed.stdout.splitlines()


def _copy_runs(source: str, target: str, ssh: str) -> int:
    """Copy runs ``source`` → ``target``; return how many runs arrived.

    The source's finished runs (their ``meta.json``) are listed first; then every file but
    the runs' ``meta.json`` is copied; then the listed ``meta.json`` files alone. Each listed
    run was whole before the copy of files began, so its files are there before its
    ``meta.json``, which ``has`` reads; a run finished meanwhile waits for the next mirror.
    (Within one pass rsync's delayed renames follow its file list, where a folder's files
    precede its subfolders: ``meta.json`` would come before ``files/``.)
    """
    only_meta = ["--include", "*/", "--include", _META_PATH, "--exclude", "*",
                 "--prune-empty-dirs"]  # fmt: skip
    # Plain sizes: a locale's digit grouping (a space, U+202F) would split the path's field.
    listing = _rsync(source, None, ssh, "--list-only", "--no-human-readable", *only_meta)
    finished = [line.split(None, 4)[4] for line in listing
                if line.startswith("-") and line.endswith("/meta.json")]  # fmt: skip
    _rsync(source, target, ssh, "--delay-updates", "--exclude", "/*/tmp/",
           "--exclude", _META_PATH)  # fmt: skip
    if not finished:
        return 0
    lines = _rsync(source, target, ssh, "--itemize-changes", "--files-from=-",
                   listed="\n".join(finished) + "\n")  # fmt: skip
    return sum(1 for line in lines
               if line[:2] in {">f", "<f"} and line.rstrip().endswith("/meta.json"))  # fmt: skip


def mirror(source: str, target: str, *, ssh: str = "ssh -o BatchMode=yes") -> MirrorResult:
    """Make two copies of a run store hold the same runs, each way.

    ``source`` and ``target`` are folders, either one ``host:path`` (rsync's form). Runs are
    content-keyed and never rewritten, so a run either side lacks is copied and none is
    replaced or removed (``--ignore-existing``, no ``--delete``); stores' temporary folders
    are left out, and each direction copies the runs' files first and their ``meta.json``
    (which ``has`` reads) after, so a run is found only once it is whole. An interrupted
    mirror is completed by running it again: only what is missing is copied, its partial
    files resumed.

    Raises
    ------
    ConfigError
        If both ends are remote (rsync copies between a local and a remote end), or rsync
        fails.
    """
    if _remote(source) and _remote(target):
        raise ConfigError("mirror between a local folder and a host:path, not two hosts")
    return MirrorResult(_copy_runs(source, target, ssh), _copy_runs(target, source, ssh))


def _remote(location: str) -> bool:
    """Whether ``location`` is rsync's ``host:path`` (a ``:`` before any ``/``)."""
    head, colon, _ = location.partition(":")
    return bool(colon) and "/" not in head
