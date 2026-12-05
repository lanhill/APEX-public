"""``adaptive_prior``'s ``tapered_rows``: the reference implementation's partial taper.

The method author's Brugge MEC runs built AdaLoc's taper of the network parameters over
their first ``nx*ny*nz`` = 60,048 of 352,920 rows only, the rest untapered
(``docs/migration/pet_parity.md``, "3-D variables are tapered only over one grid's worth
of rows"). The option reproduces that: a variable's first ``n`` rows are a block of their
own (their threshold is that of ``n`` rows) and its other rows are 1. Checked here against
the same state laid out as two variables, the second unlocalized: the same taper, bit for
bit, in every storage.
"""

import numpy as np
import pytest

from apex.algorithms.data_assimilation.localization import PriorAdaptiveLocalization

SIZES = [9, 14]  # a property, then a "network" of 14 rows
NAMES = ["perm", "nn_params"]


def _taper(storage: str, taper: str, **options: object) -> np.ndarray:
    rng = np.random.default_rng(11)
    a, b = rng.standard_normal((23, 40)), rng.standard_normal((17, 40))
    localization = PriorAdaptiveLocalization(
        options.pop("sizes", SIZES), taper=taper, taper_storage=storage, block_rows=5,  # type: ignore[arg-type]
        variable_names=options.pop("names", NAMES), **options,  # type: ignore[arg-type]
    )  # fmt: skip
    localization.prepare(a, b, [], np.random.default_rng(3))
    return localization.dense_taper()


@pytest.mark.parametrize("storage", ["dense", "packed", "recompute"])
@pytest.mark.parametrize("taper", ["hard", "soft"])
def test_the_first_rows_are_tapered_as_a_block_of_their_own_and_the_rest_are_one(
    storage: str, taper: str
) -> None:
    partial = _taper(storage, taper, tapered_rows={"nn_params": 6})
    split = _taper(
        storage, taper, sizes=[9, 6, 8], names=["perm", "head", "tail"], unlocalized=["tail"]
    )
    assert partial.tobytes() == split.tobytes()
    assert np.all(partial[15:] == 1.0)
    assert not np.all(partial[9:15] == 1.0)  # the head is tapered
    # The other variable's taper is unchanged by the option.
    assert partial[:9].tobytes() == _taper(storage, taper)[:9].tobytes()


def test_all_rows_tapered_is_the_plain_localization() -> None:
    plain = _taper("dense", "soft")
    assert _taper("dense", "soft", tapered_rows={"NN_PARAMS": 14}).tobytes() == plain.tobytes()


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"tapered_rows": {"theta": 3}}, "not state variables"),
        ({"tapered_rows": {"nn_params": 0}}, r"in 1\.\.14"),
        ({"tapered_rows": {"nn_params": 15}}, r"in 1\.\.14"),
        ({"tapered_rows": {"nn_params": 3}, "unlocalized": ["nn_params"]}, "both"),
    ],
)
def test_invalid_tapered_rows_are_refused(options: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        PriorAdaptiveLocalization(SIZES, variable_names=NAMES, **options)  # type: ignore[arg-type]


def test_tapered_rows_need_the_variables_names() -> None:
    with pytest.raises(ValueError, match="names"):
        PriorAdaptiveLocalization(SIZES, tapered_rows={"nn_params": 3})


def test_a_non_integer_count_is_refused() -> None:
    for bad in (True, 3.7, "3"):
        with pytest.raises(ValueError, match="whole number"):
            PriorAdaptiveLocalization(SIZES, variable_names=NAMES, tapered_rows={"nn_params": bad})  # type: ignore[dict-item]


def test_a_fixed_threshold_is_split_the_same_way() -> None:
    partial = _taper("dense", "hard", tapered_rows={"nn_params": 6}, threshold="fixed")
    split = _taper(
        "dense", "hard", sizes=[9, 6, 8], names=["perm", "head", "tail"], unlocalized=["tail"],
        threshold="fixed",
    )  # fmt: skip
    assert partial.tobytes() == split.tobytes()


@pytest.mark.parametrize("storage", ["packed", "recompute"])
def test_a_resumed_taper_with_tapered_rows_is_bit_for_bit(storage: str) -> None:
    rng = np.random.default_rng(11)
    a, b = rng.standard_normal((23, 40)), rng.standard_normal((17, 40))

    def make() -> PriorAdaptiveLocalization:
        return PriorAdaptiveLocalization(
            SIZES, taper="soft", taper_storage=storage, block_rows=5,  # type: ignore[arg-type]
            variable_names=NAMES, tapered_rows={"nn_params": 6},
        )  # fmt: skip

    original = make()
    original.prepare(a, b, [], np.random.default_rng(3))
    restored = make()
    restored.restore_state(original.export_state())
    assert restored.dense_taper().tobytes() == original.dense_taper().tobytes()


def test_a_restriction_across_the_head_and_the_tail_multiplies_both() -> None:
    """A parameter mask (``causal_mask``) uses the original rows: it applies to the
    tapered head and the untapered tail alike."""
    from apex.domain.observations import DataKey

    keys = [DataKey(f"t{i}", "y") for i in range(17)]
    rng = np.random.default_rng(11)
    a, b = rng.standard_normal((23, 40)), rng.standard_normal((17, 40))
    mask_values = rng.random((14, 17)) > 0.5
    plain = PriorAdaptiveLocalization(
        SIZES, taper="soft", variable_names=NAMES, tapered_rows={"nn_params": 6}
    )
    masked = PriorAdaptiveLocalization(
        SIZES, taper="soft", variable_names=NAMES, tapered_rows={"nn_params": 6}
    )
    masked.restrict(slice(9, 23), lambda _: mask_values)
    for loc in (plain, masked):
        loc.prepare(a, b, keys, np.random.default_rng(3))
    expected = plain.dense_taper().copy()
    expected[9:23] *= mask_values
    assert np.array_equal(masked.dense_taper(), expected)
