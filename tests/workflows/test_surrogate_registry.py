"""Versioned surrogates updated from the run store.

A model built from a store's runs is registered as v1; once enough new runs reach the store,
an update builds v2 from all of them, keeps v1's held-out runs held out, records v1's error
on the new runs, and promotes v2 when its gate passes. Nothing is changed in place.
"""

import importlib.util
import itertools
import json
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from apex.core.errors import ConfigError
from apex.core.plugins import simulators, surrogate_models
from apex.services import surrogates
from apex.services.surrogate_registry import register, update
from apex.storage.surrogate_directory import load_snapshots
from apex.storage.surrogate_registry import SurrogateRegistry


def _load(name: str) -> ModuleType:
    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"_{name}_registry", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


plan = _load("test_surrogate_store_plan")


@pytest.fixture(autouse=True)
def _registered() -> Iterator[None]:
    simulators.register("test_file_linear")(plan.FileLinear)
    surrogate_models.register("test_store_affine")(plan.cases.Affine)
    try:
        yield
    finally:
        simulators.remove("test_file_linear")
        surrogate_models.remove("test_store_affine")


def test_a_model_is_updated_from_new_runs_and_versions_are_kept(tmp_path: Path) -> None:
    store, _ = plan._filled_store(tmp_path, 40)
    first = surrogates.build(plan._build(tmp_path, store, training=30, held_out=10))
    assert first.summary.passed
    root = tmp_path / "registry"

    v1 = register(first.path, root, "lin")

    assert v1.name == "v1"
    assert v1.model_file.is_file()
    assert update(root, "lin", store).version is None  # nothing new
    plan._filled_store_more(tmp_path, 12)
    few = update(root, "lin", store)
    assert few.new_runs == 12
    assert few.version is None  # under the threshold of 20
    plan._filled_store_more(tmp_path, 10, seed=7)

    result = update(root, "lin", store)

    assert result.new_runs == 22
    assert result.version is not None
    assert result.promoted
    registry = SurrogateRegistry(root, "lin")
    current = registry.current()
    assert current is not None
    assert current.name == "v2"
    assert [v.name for v in registry.versions()] == ["v1", "v2"]
    lineage = json.loads((current.path / "lineage.json").read_text())
    assert lineage["parent"] == "v1"
    assert lineage["runs"] == 62
    assert lineage["added"] == 22
    assert lineage["drift"]["runs"] == 22
    assert lineage["drift"]["relative_rms"] < 1e-6  # v1 is exact on a linear case
    # v1 is untouched: a running workflow naming its model file keeps it.
    assert (v1.path / "model" / "surrogate.json").is_file()
    assert registry.versions()[0].record["status"] == "promoted"


def test_an_unregistered_model_and_an_unpassed_build_are_refused(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="no version"):
        update(tmp_path / "registry", "none", tmp_path / "store")
    with pytest.raises(ConfigError, match="no finished surrogate build"):
        register(tmp_path, tmp_path / "registry", "x")


def test_a_build_whose_summary_is_not_its_models_is_refused(tmp_path: Path) -> None:
    """A refit killed after its model leaves the last build's summary, and its verdict."""
    store, _ = plan._filled_store(tmp_path, 40)
    built = surrogates.build(plan._build(tmp_path, store, training=30, held_out=10)).path
    root = tmp_path / "registry"
    state, summary = built / "state.json", built / "summary.json"
    whole = {p: p.read_text() for p in (state, summary)}
    state.write_text(json.dumps({**json.loads(whole[state]), "complete": False}))
    with pytest.raises(ConfigError, match="is not complete"):
        register(built, root, "lin")
    state.write_text(whole[state])
    summary.write_text(json.dumps({**json.loads(whole[summary]), "identity": "0" * 64}))
    with pytest.raises(ConfigError, match="is another model's"):
        register(built, root, "lin")
    assert not SurrogateRegistry(root, "lin").versions()
    # A build made before the summary named its model, or the state what it kept apart.
    summary.write_text(json.dumps({k: v for k, v in json.loads(whole[summary]).items()
                                   if k != "identity"}))  # fmt: skip
    assert "models_kept_apart" not in json.loads(whole[state])
    assert register(built, root, "lin").name == "v1"


def test_a_plugin_not_refitted_from_pooled_runs_is_refused() -> None:
    """refits_from_runs = "none" refuses an update (a design's own runs)."""
    from apex.core.surrogates import SurrogateCapabilities
    from apex.services.surrogate_registry import _refuse_unrefittable

    class Designed(plan.cases.Affine):  # type: ignore[name-defined,misc]
        capabilities = SurrogateCapabilities(inputs=frozenset({"state"}), refits_from_runs="none")

    surrogate_models.register("test_designed")(Designed)
    try:
        with pytest.raises(ConfigError, match="not refitted from pooled runs"):
            _refuse_unrefittable("test_designed")
        _refuse_unrefittable("test_store_affine")  # the default: refit
    finally:
        surrogate_models.remove("test_designed")


def test_a_damaged_stored_run_does_not_stop_updates(tmp_path: Path) -> None:
    """The review: a stored run without finite values at the keys counts as failed, not as a
    run the next version must take."""
    import numpy as np

    from apex.storage.run_store import RunStore, StoredRunMeta, input_digest

    store, stack_id = plan._filled_store(tmp_path, 40)
    first = surrogates.build(plan._build(tmp_path, store, training=30, held_out=10))
    root = tmp_path / "registry"
    register(first.path, root, "lin")
    damaged = tmp_path / "damaged" / "MODEL.npy"
    damaged.parent.mkdir()
    np.save(damaged, np.full(len(plan.cases.keys_in_order()), np.nan))
    inputs = {"x": np.full(plan.cases.N_STATE, 0.25)}
    RunStore(store).put(StoredRunMeta(stack_id=stack_id, input_digest=input_digest(inputs),
                                      producer="t", source="prior", case_name="MODEL",
                                      created="now"), inputs, [damaged])  # fmt: skip
    plan._filled_store_more(tmp_path, 21, seed=3)

    result = update(root, "lin", store)

    assert result.promoted
    assert result.new_runs == 21  # the damaged run is no usable run


def _held(version_path: Path) -> tuple[set[str], set[str]]:
    """The digests a version's build held out and trained on, from its own files."""
    from apex.services.surrogate_registry import _roles

    roles = _roles(version_path)
    return set(roles["held_out"]), set(roles["training"])


@pytest.mark.parametrize("recorded", [True, False])
def test_no_run_changes_role_from_version_to_version(tmp_path: Path, recorded: bool) -> None:
    """Three versions over a growing store: what one trained on no later one is gated on, and
    the share held out stays; also from a version made before roles were recorded. The old
    rule (all runs ranked again) moved runs across the cut on this very store."""
    store, _ = plan._filled_store(tmp_path, 40)
    first = surrogates.build(plan._build(tmp_path, store, training=30, held_out=10))
    root = tmp_path / "registry"
    v1 = register(first.path, root, "lin")
    if not recorded:
        path = v1.path / "lineage.json"
        lineage = json.loads(path.read_text())
        del lineage["roles"]
        path.write_text(json.dumps(lineage))
    for seed in (7, 8):
        plan._filled_store_more(tmp_path, 24, seed=seed)
        assert update(root, "lin", store).promoted

    sets = [_held(v.path) for v in SurrogateRegistry(root, "lin").versions()]

    assert [(len(h), len(t)) for h, t in sets] == [(10, 30), (16, 48), (22, 66)]
    for (held, trained), (later_held, later_trained) in itertools.pairwise(sets):
        assert held <= later_held
        assert trained <= later_trained
        assert not later_held & later_trained
    current = SurrogateRegistry(root, "lin").current()
    assert current is not None
    roles = json.loads((current.path / "lineage.json").read_text())["roles"]
    assert (set(roles["held_out"]), set(roles["training"])) == sets[-1]


def test_new_runs_are_divided_and_old_ones_kept() -> None:
    """By hand: 4 of 10 usable runs known; held-out wanted 3 (1 known and here), calibration
    2 (1 known): two new held out, one new for calibration, the last three train. A known
    run gone from the store keeps its role and is not counted."""
    from apex.services.surrogate_registry import _divide

    roles = {"held_out": ["a", "gone"], "calibration": ["b"], "training": ["c", "d"]}
    usable = list("abcdefghij")
    got = _divide(roles, usable, 3, 2, seed=0)
    assert got["held_out"][:2] == ["a", "gone"]
    assert got["calibration"][0] == "b"
    assert got["training"][:2] == ["c", "d"]
    assert [len(got[r]) for r in ("held_out", "calibration", "training")] == [4, 2, 5]
    everything = [d for role in got.values() for d in role]
    assert sorted(everything) == sorted([*usable, "gone"])
    assert _divide(roles, usable[::-1], 3, 2, seed=0) == got  # the store's order is nothing
    # No more held out than wanted is taken back: an old held-out run never trains.
    assert _divide(roles, list("abcd"), 0, 0, seed=0) == roles


def test_fixed_roles_are_checked(tmp_path: Path) -> None:
    """A named run the store lacks, a wrong count, a run named twice, roles half given,
    another plan; a run no role names is left out."""
    from pydantic import ValidationError

    from apex.domain.surrogate import DesignSection

    def section(**given: object) -> DesignSection:
        return DesignSection.model_validate(
            {"plan": "store", "store_dir": str(tmp_path), "training": 2, "held_out": 1, **given}
        )

    train = ["a", "c"]
    for given, message in (
        ({"held_out_digests": ["a", "b"], "training_digests": train}, "twice"),
        ({"held_out_digests": ["b", "d"], "training_digests": train}, "held_out_digests name 2"),
        ({"held_out_digests": ["b"], "training_digests": ["a"]}, "training_digests name 1"),
        ({"held_out_digests": ["b"]}, "go together"),
        ({"training_digests": train}, "go together"),
        ({"calibration_digests": ["a"]}, "go together"),
        ({"plan": "prior", "store_dir": None, "held_out_digests": ["b"],
          "training_digests": train}, "for plan = 'store'"),
    ):  # fmt: skip
        with pytest.raises(ValidationError, match=message):
            section(**given)
    named = section(held_out_digests=["b"], training_digests=train, calibration_digests=["e"])
    digests = ["a", "b", "c", "new", "e"]
    assert surrogates._fixed_roles(named, digests, [3, 4, 2, 1, 0]) == [1, 2, 0, 4]
    with pytest.raises(ValueError, match="no usable run of 1 of the 4"):
        surrogates._fixed_roles(named, ["a", "x", "c", "new", "e"], [3, 4, 2, 1, 0])


def _first_version(tmp_path: Path, training: int = 30, held_out: int = 10) -> tuple[Path, Path]:
    """A store of 40 runs and a registry with one version built from it."""
    store, _ = plan._filled_store(tmp_path, 40)
    first = surrogates.build(plan._build(tmp_path, store, training=training, held_out=held_out))
    register(first.path, tmp_path / "registry", "lin")
    return store, tmp_path / "registry"


class _Kinds(plan.cases.Affine):  # type: ignore[misc,name-defined]
    """A plugin whose option ``kind`` has a default that changes, and hands it to the next."""

    default = 1
    version_options = ("kind",)

    def __init__(self, std: float = 0.0, kind: int = 0, level: float = 1.0) -> None:
        super().__init__(std)
        self.kind = kind or type(self).default
        self.level = level

    def refit_options(self) -> dict[str, object]:
        return {"kind": self.kind, "level": 5.0}

    def to_arrays(self) -> Any:  # noqa: ANN401
        own, arrays = super().to_arrays()
        return {**own, "kind": self.kind}, arrays

    @classmethod
    def from_arrays(cls, manifest: Any, arrays: Any) -> Any:  # noqa: ANN401
        model = super().from_arrays(manifest, arrays)
        model.kind = manifest["kind"]
        return model


@pytest.mark.parametrize("given", [False, True])
def test_the_next_version_keeps_an_option_whose_default_has_changed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, given: bool
) -> None:
    """Only ``version_options``, not all of ``refit_options`` (the level), nor over the
    configuration's own."""
    surrogate_models.register("test_store_kinds")(_Kinds)
    try:
        store, _ = plan._filled_store(tmp_path, 40)
        path = plan._build(tmp_path, store, training=30, held_out=10)
        options = "\noptions = { kind = 3 }" if given else ""
        path.write_text(path.read_text().replace(
            'model = "test_store_affine"', f'model = "test_store_kinds"{options}'))  # fmt: skip
        root = tmp_path / "registry"
        first = register(surrogates.build(path).path, root, "lin")
        if given:  # nothing to keep: a current model that no longer loads is still replaced
            first.model_file.write_text("{}")
        plan._filled_store_more(tmp_path, 24, seed=7)
        monkeypatch.setattr(_Kinds, "default", 2)
        assert update(root, "lin", store).promoted
        v2 = SurrogateRegistry(root, "lin").current()
        assert v2 is not None
        built = json.loads((v2.path / "config.json").read_text())["surrogate"]["options"]
        assert built == {"kind": 3 if given else 1}
        assert surrogates.load_surrogate(v2.model_file).model.kind == built["kind"]  # type: ignore[attr-defined]
    finally:
        surrogate_models.remove("test_store_kinds")


def test_a_model_of_chosen_stored_runs_is_updated(tmp_path: Path) -> None:
    """Plan ``snapshots``: its files are not plan ``store``'s, and were left in
    the next version's design, which was refused; its runs keep their roles."""
    store, _ = plan._filled_store(tmp_path, 40)
    config = plan._build(tmp_path, store, training=30, held_out=10)
    bank = surrogates.build(config).path
    held, training = _held(bank)
    ids = load_snapshots(bank / "snapshots.npz").run_ids
    config.with_name("runs.json").write_text(
        json.dumps({"held_out": list(ids[:10]), "training": list(ids[10:])})
    )
    text = config.read_text()
    chosen = config.with_name("chosen.toml")
    chosen.write_text(
        text.replace('plan = "store"', 'plan = "snapshots"\nruns_file = "runs.json"\n'
                     f'snapshots_file = "{bank / 'snapshots.npz'}"')
        .replace(f'store_dir = "{store}"', "")
        .replace('name = "from_store"', 'name = "chosen"')
    )  # fmt: skip
    built = surrogates.build(chosen)
    assert built.summary.passed
    root = tmp_path / "registry"
    register(built.path, root, "lin")
    plan._filled_store_more(tmp_path, 24, seed=7)

    assert update(root, "lin", store).promoted

    v2 = SurrogateRegistry(root, "lin").current()
    assert v2 is not None
    design = json.loads((v2.path / "config.json").read_text())["design"]
    assert design["plan"] == "store"
    assert "snapshots_file" not in design
    now = _held(v2.path)
    assert held <= now[0]
    assert training <= now[1]


def test_a_store_that_grows_during_an_update_does_not_disturb_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Runs arriving after the roles were set, and again as the design is drawn: the version is
    built of the runs known when the update began, each in its role; the others come next."""
    store, root = _first_version(tmp_path)
    plan._filled_store_more(tmp_path, 24, seed=7)
    read = surrogates._store_runs
    seeds = itertools.count(100)

    def growing(*args: object, **kwargs: object) -> object:
        result = read(*args, **kwargs)  # type: ignore[arg-type]
        plan._filled_store_more(tmp_path, 1, seed=next(seeds))
        return result

    monkeypatch.setattr(surrogates, "_store_runs", growing)
    assert update(root, "lin", store).promoted
    monkeypatch.undo()
    arrived = next(seeds) - 100
    assert arrived >= 2  # the update did read the store again
    v1, v2 = (_held(v.path) for v in SurrogateRegistry(root, "lin").versions())
    assert [len(v2[0]), len(v2[1])] == [16, 48]
    assert v1[0] <= v2[0]
    assert v1[1] <= v2[1]
    assert update(root, "lin", store, min_new_runs=1000).new_runs == arrived


def test_the_share_held_out_is_the_first_versions(tmp_path: Path) -> None:
    """Held-out runs gone from the store lower one version's share, not the later ones'."""
    import shutil

    from apex.storage.run_store import RunStore

    store, root = _first_version(tmp_path)
    held, _ = _held(SurrogateRegistry(root, "lin").versions()[0].path)
    gone = set(sorted(held)[:8])
    for run in list(RunStore(store).iter(plan._stack_of(tmp_path))):
        if run.meta.input_digest in gone:
            shutil.rmtree(run.path)
    assert update(root, "lin", store, force=True).promoted
    plan._filled_store_more(tmp_path, 24, seed=7)
    assert update(root, "lin", store).promoted
    sizes = [tuple(map(len, _held(v.path))) for v in SurrogateRegistry(root, "lin").versions()]
    assert sizes == [(10, 30), (2, 30), (14, 42)]  # 56 runs, a quarter held out


def test_runs_read_from_float32_are_known_again() -> None:
    """A version built from a run directory's float32 iterates, and the store's exact runs."""
    from apex.domain.run_store import input_digest
    from apex.services.surrogate_registry import _known_rounded

    x = np.random.default_rng(3).normal(size=(4, 3))
    exact = [input_digest({"x": x[:, j]}) for j in range(3)]
    rounded = [input_digest({"x": x[:, j].astype(np.float32)}) for j in range(3)]
    roles = {"held_out": [rounded[0]], "calibration": [], "training": [rounded[1], "other"]}
    known = _known_rounded(roles, exact, {"x": x})
    assert known["held_out"] == [rounded[0], exact[0]]
    assert known["training"] == [rounded[1], "other", exact[1]]
    assert exact[2] not in {d for role in known.values() for d in role}


def test_calibration_runs_beyond_the_builds_count_are_left_unused(tmp_path: Path) -> None:
    """Runs that came back to the store: three known calibration runs, two asked for."""
    from apex.domain.surrogate import SurrogateConfig
    from apex.services.surrogate_registry import _next_config

    config = SurrogateConfig.model_validate({
        "surrogate": {"name": "s", "model": "m", "seed": 1}, "case": {"config_file": "c.toml"},
        "design": {"training": 3, "held_out": 1},
    })  # fmt: skip
    roles = {"held_out": ["a"], "calibration": ["b", "c", "d"], "training": ["e", "f", "g"]}
    following, divided = _next_config(config, tmp_path, list("abcdefg"), tmp_path / "o", roles, 2)
    assert following.design.calibration_digests == ("b", "c")
    assert following.design.training_digests == ("e", "f", "g")  # "d" trains nothing
    assert divided == roles


@pytest.fixture
def _calibrated() -> Iterator[None]:
    """The affine surrogate, asking for calibration runs."""
    factory = type("Calibrated", (plan.cases.Affine,), {"uses_calibration_runs": True})
    surrogate_models.register("test_store_calibrated")(factory)
    try:
        yield
    finally:
        surrogate_models.remove("test_store_calibrated")


@pytest.mark.usefixtures("_calibrated")
def test_calibration_runs_keep_their_role(tmp_path: Path) -> None:
    """Five calibration runs of the first version are the second's, and train nothing."""
    from apex.services.surrogate_registry import _roles

    store, _ = plan._filled_store(tmp_path, 45)
    config = plan._build(tmp_path, store)
    text = config.read_text().replace("test_store_affine", "test_store_calibrated")
    config.write_text(text + "calibration = 5\n")
    root = tmp_path / "registry"
    register(surrogates.build(config).path, root, "lin")
    plan._filled_store_more(tmp_path, 24, seed=7)
    assert update(root, "lin", store).promoted
    v1, v2 = (_roles(v.path) for v in SurrogateRegistry(root, "lin").versions())
    assert [len(v1[r]) for r in ("held_out", "training", "calibration")] == [10, 30, 5]
    assert [len(v2[r]) for r in ("held_out", "training", "calibration")] == [16, 48, 5]
    assert set(v2["calibration"]) == set(v1["calibration"])
    assert set(v1["held_out"]) <= set(v2["held_out"])
    assert set(v1["training"]) <= set(v2["training"])


def test_a_version_built_from_a_run_directory_knows_its_runs_in_the_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run directory keeps its intermediate iterates in float32, the store exactly: the
    update takes none of them for new, and holds out none the first version trained on."""
    from apex.domain.run_store import input_digest
    from apex.services import composition

    case = tmp_path / "case"
    store = tmp_path / "store"
    hm = plan.cases.write_case(case, simulator="test_file_linear", members=20, name="hm",
                               method=plan.cases.ESMDA,
                               extra=f'[collect]\nstore = "{store}"\n')  # fmt: skip
    monkeypatch.chdir(case)
    composition.start(hm)
    run_dir = case / "runs" / "hm"
    build = plan._build(tmp_path, store)
    text = build.read_text().replace('plan = "store"', 'plan = "run"')
    build.write_text(text.replace(f'store_dir = "{store}"', f'run_dir = "{run_dir}"'))
    root = tmp_path / "registry"
    v1 = register(surrogates.build(build).path, root, "lin")
    update(root, "lin", store, force=True)

    _, v2 = SurrogateRegistry(root, "lin").versions()
    lineage = json.loads((v2.path / "lineage.json").read_text())
    first = json.loads((v1.path / "lineage.json").read_text())["roles"]
    exact = {d for d in lineage["roles"]["training"] if d not in set(first["training"])}
    assert exact  # some were known by their rounded inputs only
    design = json.loads((v2.path / "config.json").read_text())["design"]
    snapshots = load_snapshots(v2.path / "snapshots.npz")
    trained = set(first["training"])
    for j in range(snapshots.n_runs):
        column = {k: v[:, j] for k, v in snapshots.inputs.items()}
        rounded = input_digest({k: v.astype(np.float32) for k, v in column.items()})
        if input_digest(column) in trained or rounded in trained:
            assert input_digest(column) in design["training_digests"]


def test_a_build_with_other_roles_than_its_designs_is_refused(tmp_path: Path) -> None:
    """The registry takes a version only after its own files show the roles it was given."""
    from apex.domain.surrogate import SurrogateConfig
    from apex.services.surrogate_registry import _check_roles

    store, root = _first_version(tmp_path)
    plan._filled_store_more(tmp_path, 24, seed=7)
    assert update(root, "lin", store).promoted
    v2 = SurrogateRegistry(root, "lin").versions()[1]
    design = SurrogateConfig.model_validate_json((v2.path / "config.json").read_text()).design
    _check_roles(v2.path, design)
    assert design.held_out_digests is not None
    assert design.training_digests is not None
    swapped = design.model_copy(update={
        "held_out_digests": (design.training_digests[0], *design.held_out_digests[1:]),
        "training_digests": (design.held_out_digests[0], *design.training_digests[1:]),
    })  # fmt: skip
    with pytest.raises(ConfigError, match="held_out runs are not those"):
        _check_roles(v2.path, swapped)


def test_a_version_that_failed_its_gate_passes_no_role_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The next update divides from the current version's roles, as if the failed one were not
    there: the same division as a first update of the same store would make."""
    store, root = _first_version(tmp_path)
    plan._filled_store_more(tmp_path, 24, seed=7)
    fit = plan.cases.Affine.predict
    monkeypatch.setattr(
        plan.cases.Affine, "predict", lambda self, inputs, keys: fit(self, inputs, keys) + 1e3
    )
    failed = update(root, "lin", store)
    assert failed.version is not None
    assert not failed.promoted
    monkeypatch.undo()
    again = update(root, "lin", store)
    assert again.new_runs == failed.new_runs == 24  # none has a role from the failed one
    assert again.promoted
    v1, v2, v3 = (_held(v.path) for v in SurrogateRegistry(root, "lin").versions())
    assert v2 == v3
    assert (len(v3[0]), len(v3[1])) == (16, 48)
    assert v1[0] <= v3[0]
    assert v1[1] <= v3[1]


def test_a_model_validated_by_folds_is_updated_with_named_roles(tmp_path: Path) -> None:
    """Folds hold nothing out: every run trains, named by its digest, in every version."""
    from apex.services.surrogate_registry import _roles

    store, _ = plan._filled_store(tmp_path, 40)
    config = plan._build(tmp_path, store, training=40, held_out=0)
    config.write_text(config.read_text() + 'validation = "folds"\nfolds = 4\n')
    root = tmp_path / "registry"
    register(surrogates.build(config).path, root, "lin")
    plan._filled_store_more(tmp_path, 24, seed=7)
    assert update(root, "lin", store).promoted
    v1, v2 = (_roles(v.path) for v in SurrogateRegistry(root, "lin").versions())
    assert [len(v1[r]) for r in ("held_out", "training", "calibration")] == [0, 40, 0]
    assert [len(v2[r]) for r in ("held_out", "training", "calibration")] == [0, 64, 0]
    assert set(v1["training"]) <= set(v2["training"])


def test_an_update_refuses_a_case_with_parameterizations(tmp_path: Path) -> None:
    """Its inputs are not the state the store's digests are of: refused before any run is
    matched by its rounded inputs (``_known_rounded`` relies on it)."""
    importlib.import_module("tests.workflows.toy_parameterization")  # registers test_affine
    store, root = _first_version(tmp_path)
    case = tmp_path / "case" / "hm.toml"
    case.write_text(case.read_text() + '''
[[parameterizations]]
name = "test_affine"
options = { scale = 2.0, shift = 1.0 }
''')  # fmt: skip
    plan._filled_store_more(tmp_path, 24, seed=7)
    with pytest.raises(ConfigError, match="parameterizations"):
        update(root, "lin", store)
    assert len(SurrogateRegistry(root, "lin").versions()) == 1
