"""Mirroring two copies of a run store: each gets the other's runs, none lost."""

import shutil
from pathlib import Path

import numpy as np
import pytest

from apex.services.run_store import mirror
from apex.storage.run_store import RunStore, StoredRunMeta, input_digest

STACK = "b" * 64


def _put(store: RunStore, value: float, tmp: Path) -> str:
    inputs = {"x": np.full(3, value)}
    summary = tmp / f"MODEL_{value}" / "MODEL.SMSPEC"
    summary.parent.mkdir(parents=True, exist_ok=True)
    summary.write_bytes(str(value).encode())
    digest = input_digest(inputs)
    store.put(StoredRunMeta(stack_id=STACK, input_digest=digest, producer="t",
                            source="prior", case_name="MODEL", created="now"),
              inputs, [summary])  # fmt: skip
    return digest


@pytest.mark.skipif(shutil.which("rsync") is None, reason="rsync is not installed")
def test_two_copies_get_each_others_runs_and_lose_none(tmp_path: Path) -> None:
    a, b = RunStore(tmp_path / "a"), RunStore(tmp_path / "b")
    only_a = _put(a, 1.0, tmp_path)
    both = _put(a, 2.0, tmp_path)
    shutil.copytree(a.root / STACK / "runs" / both[:2], b.root / STACK / "runs" / both[:2])
    only_b = _put(b, 3.0, tmp_path)
    (a.root / STACK / "tmp" / "half").mkdir(parents=True)  # a put in progress
    (a.root / STACK / "tmp" / "half" / "inputs.npz").write_bytes(b"partial")
    # A run is never rewritten: a differing copy on one side is not replaced.
    kept = b.root / STACK / "runs" / both[:2] / both / "files" / "MODEL.SMSPEC"
    kept.write_bytes(b"b's bytes")

    result = mirror(str(a.root), str(b.root))

    assert result.to_target == 1
    assert result.to_source == 1
    for store in (a, b):
        assert sorted(r.meta.input_digest for r in store.iter(STACK)) == sorted(
            [only_a, both, only_b]
        )
    assert kept.read_bytes() == b"b's bytes"
    assert not (b.root / STACK / "tmp" / "half").exists()  # a put in progress stays
    assert (b.root / ".apex-runstore").is_file()
    again = mirror(str(a.root), str(b.root))
    assert (again.to_target, again.to_source) == (0, 0)


def test_a_put_onto_a_half_mirrored_run_says_so(tmp_path: Path) -> None:
    """An interrupted mirror leaves a run's files without its meta.json: a put there names
    the cause (run the mirror again) rather than a bare rename error."""
    store = RunStore(tmp_path / "store")
    inputs = {"x": np.full(3, 4.0)}
    digest = input_digest(inputs)
    half = store.root / STACK / "runs" / digest[:2] / digest / "files"
    half.mkdir(parents=True)
    (half / "MODEL.SMSPEC").write_bytes(b"part")
    summary = tmp_path / "MODEL.SMSPEC"
    summary.write_bytes(b"x")
    with pytest.raises(OSError, match="mirror into the store is incomplete"):
        store.put(StoredRunMeta(stack_id=STACK, input_digest=digest, producer="t",
                                source="prior", case_name="MODEL", created="now"),
                  inputs, [summary])  # fmt: skip
    assert not store.has(STACK, digest)


def test_two_remote_ends_are_refused() -> None:
    from apex.core.errors import ConfigError

    with pytest.raises(ConfigError, match="not two hosts"):
        mirror("hosta:/s", "hostb:/s")


@pytest.mark.skipif(shutil.which("rsync") is None, reason="rsync is not installed")
def test_a_run_finished_during_the_mirror_waits_for_the_next(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The review: a run renamed into the source between the passes must not arrive as a
    meta.json without its files; it is copied whole by the next mirror."""
    import apex.services.run_store as module

    a, b = RunStore(tmp_path / "a"), RunStore(tmp_path / "b")
    first = _put(a, 1.0, tmp_path)
    real = module._rsync
    calls: list[int] = []
    late: list[str] = []

    def rsync(*args: object, **kwargs: object) -> list[str]:
        out = real(*args, **kwargs)  # type: ignore[arg-type]
        calls.append(1)
        if len(calls) == 2 and not late:  # after the listing and the copy of the files
            late.append(_put(a, 5.0, tmp_path))
        return out

    monkeypatch.setattr(module, "_rsync", rsync)
    result = mirror(str(a.root), str(b.root))

    assert result.to_target == 1
    assert [r.meta.input_digest for r in b.iter(STACK)] == [first]
    assert not (b.root / STACK / "runs" / late[0][:2] / late[0]).exists()
    monkeypatch.setattr(module, "_rsync", real)
    assert mirror(str(a.root), str(b.root)).to_target == 1
    stored = b.get(STACK, late[0])
    assert stored is not None
    assert (stored.path / "files" / "MODEL.SMSPEC").is_file()
