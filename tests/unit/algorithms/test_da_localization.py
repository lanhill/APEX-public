from pathlib import Path
from typing import Any

import numpy as np
import pytest

from apex.algorithms.data_assimilation import (
    AdaptiveLocalization,
    DataErrorCovariance,
    DistanceLocalization,
    PriorAdaptiveLocalization,
    RLMMACUpdate,
    localizations,
)
from apex.algorithms.data_assimilation.localization import (
    ProjectedAdaptiveLocalization,
    Taper,
    _fix_fixed_points,
    adaptive_taper,
    correlation,
    derangement,
    gaspari_cohn,
    pack_taper,
    unpack_taper,
    varying_rows,
)
from apex.domain import DataKey


@pytest.mark.parametrize(
    "permutation", [[0, 1, 2, 3], [2, 1, 0], [1, 0, 2], [3, 1, 2, 0], [1, 2, 0], [0]]
)
def test_fixed_points_are_removed_and_the_result_stays_a_permutation(
    permutation: list[int],
) -> None:
    result = _fix_fixed_points(np.array(permutation))

    assert sorted(result.tolist()) == list(range(len(permutation)))
    if len(permutation) > 1:
        assert not np.any(result == np.arange(len(permutation)))


def test_derangement_is_reproducible_from_the_generator() -> None:
    a = derangement(np.random.default_rng(1), 50)
    b = derangement(np.random.default_rng(1), 50)

    np.testing.assert_array_equal(a, b)
    assert not np.any(a == np.arange(50))


def test_correlation_matches_numpy_and_zeroes_rows_without_spread() -> None:
    rng = np.random.default_rng(2)
    a, b = rng.standard_normal((4, 30)), rng.standard_normal((3, 30))
    a[0] = 5.0

    corr = correlation(a, b)

    np.testing.assert_allclose(corr[1:], np.corrcoef(a[1:], b)[:3, 3:], atol=1e-12)
    np.testing.assert_array_equal(corr[0], 0.0)


def test_gaspari_cohn_is_one_at_zero_and_vanishes_beyond_two() -> None:
    np.testing.assert_allclose(gaspari_cohn(np.array([0.0, 2.0, 3.0])), [1.0, 0.0, 0.0], atol=1e-15)
    values = gaspari_cohn(np.linspace(0, 2, 50))
    assert np.all(np.diff(values) <= 1e-15)  # monotone decreasing


def test_hard_taper_keeps_correlations_above_the_universal_threshold() -> None:
    corr = np.array([[0.9], [0.01], [-0.8], [0.02]])
    shuffled = np.full((4, 1), 0.1)

    taper = adaptive_taper(corr, shuffled, [4], threshold_scale=1.0, taper="hard")

    # threshold = sqrt(2 ln 4) * 0.1 / 0.6745 = 0.247
    np.testing.assert_array_equal(taper[:, 0], [1.0, 0.0, 1.0, 0.0])


def test_blocks_are_thresholded_separately() -> None:
    corr = np.array([[0.3], [0.3], [0.3], [0.3]])
    shuffled = np.array([[0.01], [0.01], [0.5], [0.5]])

    taper = adaptive_taper(corr, shuffled, [2, 2], threshold_scale=1.0, taper="hard")

    np.testing.assert_array_equal(taper[:, 0], [1.0, 1.0, 0.0, 0.0])


def test_localized_rlmmac_without_effective_tapering_equals_the_unlocalized_step() -> None:
    # A taper of ones must reproduce the unlocalized update exactly (both code paths).
    rng = np.random.default_rng(3)
    state = rng.standard_normal((6, 20))
    predicted = rng.standard_normal((4, 20))
    perturbed = rng.standard_normal((4, 20))
    reference = predicted.mean(axis=-1) + 0.1
    error = DataErrorCovariance.diagonal(np.ones(4))
    # Radius 1e9 cells: the Gaspari-Cohn taper is 1 - O(1e-18), i.e. 1 in double precision.
    distance = DistanceLocalization([6, 1, 1], {"P": [[3, 1, 1]]}, 1e9, [6])
    keys = [DataKey(f"t{i}", "WOPR:P") for i in range(4)]
    distance.prepare(state, predicted, keys, rng)

    plain = RLMMACUpdate(energy=1.0).step(
        state, predicted, perturbed, error, damping=0.5, reference_prediction=reference
    )
    localized = RLMMACUpdate(energy=1.0, localization=distance).step(
        state, predicted, perturbed, error, damping=0.5, reference_prediction=reference
    )

    np.testing.assert_allclose(localized, plain, rtol=1e-12, atol=1e-14)


def test_distance_taper_follows_wells_layers_and_unknown_wells() -> None:
    local = DistanceLocalization(
        [5, 4, 2],
        {"P1": [[1, 1, 1], [1, 1, 2]], "P2": [[5, 4, 2]]},
        1.5,
        [40, 40],
        unlisted="zero",
    )
    keys = [DataKey("t", "WOPR:P1"), DataKey("t", "WWPR:P2"), DataKey("t", "FOPR")]

    local.prepare(np.zeros((80, 10)), np.zeros((3, 10)), keys, np.random.default_rng(0))

    taper = local.taper_matrix
    assert taper is not None
    assert taper.shape == (80, 3)
    p1 = taper[:40, 0].reshape(2, 4, 5)  # (k, j, i)
    assert p1[0, 0, 0] == 1.0
    assert p1[1, 0, 0] == 1.0
    assert p1[0, 3, 4] == 0.0
    p2 = taper[:40, 1].reshape(2, 4, 5)
    assert p2[1, 3, 4] == 1.0
    assert p2[0].max() == 0.0  # same layer only (APEX's 3-D extension; PET is 2-D)
    np.testing.assert_array_equal(taper[:, 2], 0.0)  # field data: no well, no update
    np.testing.assert_array_equal(taper[40:], taper[:40])  # every variable tapered alike


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"grid": [5, 4]}, "grid"),
        ({"block_sizes": [39]}, "nx\\*ny\\*nz"),
        ({"positions": {"P": [[6, 1, 1]]}}, "outside the grid"),
        ({"radius": 0.0}, "radius"),
        ({"taper": "box"}, "taper"),
    ],
)
def test_distance_localization_validates_its_options(
    kwargs: dict[str, object], message: str
) -> None:
    options: dict[str, object] = {
        "grid": [5, 4, 2],
        "positions": {"P": [[1, 1, 1]]},
        "radius": 2.0,
        "block_sizes": [40],
    }
    options.update(kwargs)

    with pytest.raises(ValueError, match=message):
        DistanceLocalization(**options)  # type: ignore[arg-type]


def test_gain_tapers_must_be_prepared_and_adaptive_needs_a_generator() -> None:
    zeros = np.zeros((3, 4))
    with pytest.raises(ValueError, match="prepare"):
        PriorAdaptiveLocalization([3]).localized_step(
            zeros, np.zeros((4, 2)), np.zeros((2, 4)), None
        )
    with pytest.raises(ValueError, match="random generator"):
        AdaptiveLocalization([3]).localized_step(zeros, np.zeros((4, 2)), np.zeros((2, 4)), None)


def test_prior_taper_round_trips_through_export_and_restore() -> None:
    rng = np.random.default_rng(4)
    original = PriorAdaptiveLocalization([5], taper="soft", taper_storage="dense")
    original.prepare(rng.standard_normal((5, 20)), rng.standard_normal((3, 20)), [], rng)

    restored = PriorAdaptiveLocalization([5], taper="soft", taper_storage="dense")
    restored.restore_state(original.export_state())

    assert restored.taper_matrix is not None
    assert original.taper_matrix is not None
    assert restored.taper_matrix.tobytes() == original.taper_matrix.tobytes()
    assert "taper_rows" in original.export_state()  # a soft taper is stored as doubles


def _same_bits(a: np.ndarray, b: np.ndarray) -> bool:
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def test_a_hard_taper_with_unlocalized_rows_is_stored_as_bits_and_restored_bit_for_bit() -> None:
    """Regression (Norne, 2026-11-26): the dense taper of 418,539 unknowns x 7,260 data was
    a 24 GB checkpoint. Unlocalized rows (all ones) are a bitmask; a hard taper's other rows
    packed bits; the restored taper has the same bits, so a resume stays exact."""
    rng = np.random.default_rng(5)
    original = PriorAdaptiveLocalization(
        [7, 6], taper="hard", unlocalized=["nn_params"], variable_names=["perm", "nn_params"]
    )
    original.prepare(rng.standard_normal((13, 30)), rng.standard_normal((11, 30)), [], rng)
    assert original.prepared
    state = original.export_state()
    assert "taper" not in state
    assert "taper_rows" not in state
    assert state["taper_bits"].dtype == np.uint8
    assert state["taper_bits"].shape == (7, 2)  # 7 localized rows, 11 data in 2 bytes each
    restored = PriorAdaptiveLocalization(
        [7, 6], taper="hard", unlocalized=["nn_params"], variable_names=["perm", "nn_params"]
    )
    restored.restore_state(state)
    assert restored.prepared
    assert _same_bits(restored.dense_taper(), original.dense_taper())
    assert np.all(restored.dense_taper()[7:] == 1.0)


@pytest.mark.parametrize(
    "taper",
    [
        np.zeros((0, 4)),
        np.ones((3, 5)),
        np.zeros((3, 5)),
        np.array([[0.0, 1.0, 1.0], [1.0, 1.0, 1.0], [0.0, 0.0, 1.0]]),
        np.array([[-0.0, 1.0], [0.0, 1.0]]),  # -0.0 is not binary: kept as doubles
        np.array([[0.25, 1.0], [1.0, 1.0]]),
    ],
)
def test_pack_and_unpack_taper_are_exact(taper: np.ndarray) -> None:
    packed = pack_taper(taper)
    assert _same_bits(unpack_taper(packed), np.ascontiguousarray(taper))  # type: ignore[arg-type]


def test_pack_and_unpack_taper_through_an_npz_file_are_exact(tmp_path: Path) -> None:
    """NaN (with a payload), infinities, a subnormal, 1 + eps, -0.0 and a Fortran-ordered,
    strided input survive the file round trip with their bits, C-contiguous."""
    special = np.array([np.nan, np.inf, -np.inf, 5e-324, 1.0000000000000002, -0.0, 0.0, 1.0])
    payload = np.array([0x7FF8000000000123], dtype=np.uint64).view(np.float64)
    taper = np.ones((6, 11))
    taper[0, :8] = special
    taper[1, 3] = payload[0]
    taper[3] = np.linspace(0, 1, 11)
    fortran = np.asfortranarray(taper)
    strided = np.ones((12, 11))
    strided[::2] = taper
    for given in (taper, fortran, strided[::2]):
        # Typed as Any: numpy's stubs confuse **arrays with the allow_pickle keyword.
        packed: dict[str, Any] = pack_taper(given)
        np.savez(tmp_path / "t.npz", **packed)
        with np.load(tmp_path / "t.npz") as stored:
            back = unpack_taper({k: stored[k] for k in stored.files})
        assert back is not None
        assert back.flags.c_contiguous
        assert _same_bits(back, np.ascontiguousarray(taper))


def test_unpack_taper_refuses_a_row_mask_of_another_size() -> None:
    packed = pack_taper(np.array([[0.0, 1.0]] * 9))
    packed["taper_ones"] = packed["taper_ones"][:1]
    with pytest.raises(ValueError, match="row mask"):
        unpack_taper(packed)


def test_pack_taper_chunks_rows_exactly(monkeypatch: pytest.MonkeyPatch) -> None:
    import apex.algorithms.data_assimilation.localization as module

    monkeypatch.setattr(module, "_TAPER_CHUNK", 3)  # several chunks, one partial
    taper = (np.random.default_rng(6).random((11, 13)) > 0.5).astype(np.float64)
    taper[[2, 7]] = 1.0
    packed = pack_taper(taper)
    assert packed["taper_bits"].shape == (9, 2)
    assert _same_bits(unpack_taper(packed), taper)  # type: ignore[arg-type]


def test_unpack_taper_reads_an_older_dense_taper_and_refuses_a_misfit() -> None:
    dense = np.array([[0.0, 0.5], [1.0, 1.0]])
    assert _same_bits(unpack_taper({"taper": dense}), dense)  # type: ignore[arg-type]
    assert unpack_taper({}) is None
    packed = pack_taper(np.array([[0.0, 1.0], [1.0, 0.0]]))
    packed["taper_shape"] = np.array([2, 20])
    with pytest.raises(ValueError, match="do not fit"):
        unpack_taper(packed)


def test_localizations_are_registered() -> None:
    assert {"adaptive", "adaptive_per_update", "adaptive_prior", "distance"} <= set(
        localizations.names()
    )
    # The default "adaptive" is prior-only; "adaptive_prior" is the same plugin.
    assert localizations.factory("adaptive") is localizations.factory("adaptive_prior")
    assert localizations.factory("adaptive_per_update") is AdaptiveLocalization


def test_distance_localization_refuses_data_without_well_positions() -> None:
    local = DistanceLocalization([5, 4, 1], {"PRO1": [[1, 1, 1]]}, 1.5, [20])
    keys = [DataKey("t", "WOPR:PRO1"), DataKey("t", "WOPR:PROD2")]

    with pytest.raises(ValueError, match="no positions for PROD2"):
        local.prepare(np.zeros((20, 5)), np.zeros((2, 5)), keys, np.random.default_rng(0))


def test_distance_taper_is_rebuilt_from_its_exported_state() -> None:
    keys = [DataKey("t", "WOPR:P1"), DataKey("t", "WOPR:P2")]
    positions = {"P1": [[1, 1, 1]], "P2": [[5, 4, 1]]}
    original = DistanceLocalization([5, 4, 1], positions, 2.0, [20], taper="furrer_bengtsson")
    original.prepare(np.zeros((20, 7)), np.zeros((2, 7)), keys, np.random.default_rng(0))

    restored = DistanceLocalization([5, 4, 1], positions, 2.0, [20], taper="furrer_bengtsson")
    restored.restore_state(original.export_state())

    assert "taper" not in original.export_state()  # geometry, not a dense matrix, is saved
    assert restored.taper_matrix is not None
    np.testing.assert_array_equal(restored.taper_matrix, original.taper_matrix)


def test_columns_whose_cutoff_reaches_one_get_no_update() -> None:
    # PET's soft taper would reverse here (more noise, less localization).
    corr = np.array([[0.0, 0.0], [0.3, 0.3], [0.6, 0.6], [0.95, 0.95]])
    shuffled = np.array([[0.01, 1.0], [0.01, 1.0], [0.01, 1.0], [0.01, 1.0]])

    tapers: tuple[Taper, ...] = ("hard", "soft", "sigmoid")
    for taper in tapers:
        result = adaptive_taper(corr, shuffled, [4], 1.0, taper)
        np.testing.assert_array_equal(result[:, 1], 0.0)
        assert result[:, 0].max() > 0


def test_distance_localization_refuses_field_data() -> None:
    """Field components (and their wavelet coefficients) have no well to measure from."""
    local = DistanceLocalization([5, 4, 1], {"PRO1": [[1, 1, 1]]}, 1.5, [20])
    keys = [DataKey("t", "WOPR:PRO1"), DataKey("t", "wavelet(avo)", 0)]

    with pytest.raises(ValueError, match=r"cannot localize field data: wavelet\(avo\)@t"):
        local.prepare(np.zeros((20, 5)), np.zeros((2, 5)), keys, np.random.default_rng(0))


def test_a_fixed_threshold_keeps_what_exceeds_it_whatever_the_noise() -> None:
    """``threshold = "fixed"`` (the user, 2026-10-20): ``|rho| > cutoff`` everywhere."""
    corr = np.array([[0.31, -0.29], [0.9, -0.5]])

    taper = adaptive_taper(corr, None, [2], 1.0, "hard", fixed=0.3)

    np.testing.assert_array_equal(taper, [[1.0, 0.0], [1.0, 1.0]])


def test_the_fixed_threshold_defaults_to_three_over_root_n() -> None:
    rng = np.random.default_rng(3)
    state, forecast = rng.standard_normal((40, 100)), rng.standard_normal((6, 100))
    forecast[0] = state[0] + 0.1 * rng.standard_normal(100)  # one strong correlation
    loc = PriorAdaptiveLocalization([40])

    loc.prepare(state, forecast, [], np.random.default_rng(0))

    from apex.algorithms.data_assimilation.localization import correlation

    assert loc._fixed_or_none(100) == pytest.approx(0.3)
    expected = (np.abs(correlation(state, forecast)) > 3 / np.sqrt(100)).astype(float)
    np.testing.assert_array_equal(loc.dense_taper(), expected)
    assert expected[0].any()


def test_the_per_update_plugin_takes_the_fixed_threshold_too() -> None:
    """``adaptive_per_update`` correlates ``dX`` with ``X r``: ``N`` columns, ``N`` members."""
    from apex.algorithms.data_assimilation.localization import AdaptiveLocalization, correlation

    rng = np.random.default_rng(4)
    a, b = rng.standard_normal((50, 30)), rng.standard_normal((30, 30))
    loc = AdaptiveLocalization([20, 30])

    taper = loc._taper(a, b, np.random.default_rng(0))

    np.testing.assert_array_equal(
        taper, (np.abs(correlation(a, b)) > 3 / np.sqrt(30)).astype(float)
    )


def test_the_universal_threshold_is_unchanged_and_the_sigmoid_centres_on_the_cutoff() -> None:
    corr = np.array([[0.3, 0.1], [0.5, 0.9]])
    shuffled = np.array([[0.05, -0.1], [0.08, 0.02]])
    universal = adaptive_taper(corr, shuffled, [2], 1.0, "hard")
    assert np.array_equal(universal, adaptive_taper(corr, shuffled, [2], 1.0, "hard", fixed=None))
    sigmoid = adaptive_taper(corr, None, [2], 1.0, "sigmoid", fixed=0.3)
    assert sigmoid[0, 0] == pytest.approx(0.5)


def test_the_fixed_threshold_draws_the_same_stream_as_the_universal_one() -> None:
    """Choosing the threshold leaves the run's localization stream where it was."""
    rng = np.random.default_rng(5)
    state, forecast = rng.standard_normal((10, 20)), rng.standard_normal((4, 20))
    a, b = np.random.default_rng(1), np.random.default_rng(1)
    PriorAdaptiveLocalization([10], threshold="universal").prepare(state, forecast, [], a)
    PriorAdaptiveLocalization([10], threshold="fixed").prepare(state, forecast, [], b)
    assert a.random() == b.random()


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"cutoff": 0.3, "threshold": "universal"}, "threshold = 'fixed'"),
        ({"cutoff": 0.3, "threshold_scale": 1.0}, "threshold = 'fixed'"),
        ({"threshold": "fixed", "threshold_scale": 0.5}, "give the threshold itself"),
        ({"threshold": "fixed", "cutoff": 1.2}, r"\(0, 1\)"),
        ({"threshold": "adaptive"}, "'universal' or 'fixed'"),
    ],
)
def test_inconsistent_threshold_options_are_refused(
    options: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        PriorAdaptiveLocalization([4], **options)  # type: ignore[arg-type]


@pytest.mark.parametrize("cls", [PriorAdaptiveLocalization, AdaptiveLocalization])
def test_options_that_ask_for_an_estimated_threshold_get_it(
    cls: type[PriorAdaptiveLocalization] | type[AdaptiveLocalization],
) -> None:
    """``3/sqrt(N)`` by default; a scale scales the universal one."""
    assert cls([4]).threshold == "fixed"
    assert cls([4], cutoff=0.4)._fixed_or_none(100) == 0.4
    for scale in (1.0, 0.5):
        scaled = cls([4], threshold_scale=scale)
        assert (scaled.threshold, scaled.threshold_scale) == ("universal", scale)
    assert cls([4], threshold="universal").threshold_scale == 1.0


def test_the_projected_localizations_default_is_the_fixed_threshold_too() -> None:
    """``3/sqrt(N)`` unless an estimated one is asked for; ``cutoff`` alone is PET's multiplier."""
    from apex.algorithms.data_assimilation.localization import ProjectedAdaptiveLocalization as P

    default = P([6])
    assert default.threshold == "fixed"
    kind, level = default._level(100)
    assert kind == "fixed"
    assert level == pytest.approx(0.3)
    assert default._level(9) == ("universal", 1.0)
    assert (P([6], cutoff=0.5).threshold, P([6], cutoff=0.5).cutoff) == ("adaptive", 0.5)
    assert P([6], threshold="adaptive").cutoff == 0.3
    with pytest.raises(ValueError, match="keeps nothing with 9 members"):
        default.check_members(9)
    P([6], threshold="adaptive").check_members(9)
    rng = np.random.default_rng(2)
    a, p, x = rng.normal(size=(6, 40)), rng.normal(size=(3, 40)), rng.normal(size=(3, 40))
    np.testing.assert_array_equal(
        default.projected_step(a, p, x, np.random.default_rng(0)),
        P([6], threshold="fixed", cutoff=3 / np.sqrt(40)).projected_step(
            a, p, x, np.random.default_rng(0)
        ),
    )


def test_constant_rows_do_not_change_the_default_threshold() -> None:
    """Inactive cells: the active rows' taper is the same with and without them. The universal
    threshold drops only when it counts them (``noise_rows = "all"``)."""
    rng = np.random.default_rng(8)
    active, forecast = rng.standard_normal((60, 100)), rng.standard_normal((5, 100))
    full = np.vstack([active, np.full((60, 100), 7.0)])

    def kept(state: np.ndarray, threshold: Any, rows: Any = "varying") -> np.ndarray:  # noqa: ANN401
        loc = PriorAdaptiveLocalization([len(state)], threshold=threshold, noise_rows=rows)
        loc.prepare(state, forecast, [], np.random.default_rng(0))
        taper = loc.dense_taper()
        assert taper is not None
        return taper[:60]

    np.testing.assert_array_equal(kept(full, "fixed"), kept(active, "fixed"))
    np.testing.assert_array_equal(kept(full, "universal"), kept(active, "universal"))
    assert kept(full, "universal", "all").sum() > kept(active, "universal").sum()


def test_a_small_ensemble_is_fine_with_nothing_localized() -> None:
    """Every variable unlocalized: no threshold is used, so none is refused, nor restored."""
    rng = np.random.default_rng(1)
    for storage in ("dense", "recompute"):
        loc = PriorAdaptiveLocalization(
            [4], unlocalized=["x"], variable_names=["x"], taper_storage=storage
        )
        loc.check_members(8)
        loc.prepare(rng.normal(size=(4, 8)), rng.normal(size=(3, 8)), [], rng)
        again = PriorAdaptiveLocalization([4], unlocalized=["x"], variable_names=["x"])
        again.restore_state(loc.export_state())
        for taper in (loc.dense_taper(), again.dense_taper()):
            assert taper is not None
            np.testing.assert_array_equal(taper, np.ones((4, 3)))


def test_three_over_root_n_needs_ten_members(caplog: pytest.LogCaptureFixture) -> None:
    """Refused for a run's start; a taper made with fewer estimates its threshold (failed
    members may leave fewer), with a warning. A cutoff of the user's is always used."""
    loc = PriorAdaptiveLocalization([4], threshold="fixed")
    with pytest.raises(ValueError, match="keeps nothing with 9 members"):
        loc.check_members(9)
    assert loc._fixed_or_none(9) is None
    for n in (20, 20, 9, 9):  # told again only when the members' number changes
        loc._announce(n)
    told = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert ["9 members are left" in m for m in told] == [False, True]
    assert "keeps only strong correlations" in told[0]
    assert loc._fixed_or_none(10) == pytest.approx(3 / np.sqrt(10))
    assert PriorAdaptiveLocalization([4], cutoff=0.4)._fixed_or_none(9) == 0.4


@pytest.mark.parametrize("taper", ["hard", "soft", "sigmoid"])
@pytest.mark.parametrize("storage", ["dense", "packed", "recompute"])
def test_below_ten_members_the_prior_taper_is_the_universal_one(
    taper: Any,  # noqa: ANN401 (parametrized literals)
    storage: Any,  # noqa: ANN401
) -> None:
    """Every storage, a variable of one row and one mostly constant, and a restored taper.

    A sigmoid becomes the soft taper (the user's decision, 2026-12-16)."""
    rng = np.random.default_rng(5)
    state, forecast = rng.standard_normal((31, 9)), rng.standard_normal((4, 9))
    state[11:25] = 1.0  # 14 of the third variable's 20 rows
    made = []
    for threshold in (None, "universal"):
        used: Any = "soft" if taper == "sigmoid" and threshold else taper
        loc = PriorAdaptiveLocalization(
            [10, 1, 20], taper=used, threshold=threshold, taper_storage=storage
        )
        loc.prepare(state, forecast, [], np.random.default_rng(0))
        again = PriorAdaptiveLocalization(
            [10, 1, 20], taper=used, threshold=threshold, taper_storage=storage
        )
        again.restore_state(loc.export_state())
        made += [loc.dense_taper(), again.dense_taper()]
    for other in made[1:]:
        np.testing.assert_array_equal(made[0], other)


@pytest.mark.parametrize("taper", ["hard", "soft"])
@pytest.mark.parametrize("storage", ["dense", "packed", "recompute"])
def test_constant_rows_do_not_count_in_the_universal_threshold(
    taper: Any,  # noqa: ANN401 (parametrized literals)
    storage: Any,  # noqa: ANN401
) -> None:
    """Inactive cells, as PET-fork's tapering gets active cells only: the varying rows'
    tapers are those of a state without the constant rows. ``noise_rows = "all"`` is the old
    estimate, written out. A variable of constant rows only has no correlations."""
    rng = np.random.default_rng(6)
    forecast = rng.standard_normal((5, 40))
    active, other = rng.standard_normal((12, 40)), rng.standard_normal((8, 40))
    cells = np.full((30, 40), 0.1)  # its mean rounds, so its anomalies are not exactly 0
    cells[::3][:10] = active[:10]
    cells[1:3] = active[10:]
    varies = np.ptp(cells, axis=1) > 0
    active = cells[varies]

    def prepared(blocks: list[int], state: Any, **options: Any) -> Any:  # noqa: ANN401
        loc = PriorAdaptiveLocalization(
            blocks, taper=taper, threshold="universal", taper_storage=storage, **options
        )
        loc.prepare(state, forecast, [], np.random.default_rng(0))
        return loc.dense_taper()

    found = prepared([30, 8, 4], np.vstack([cells, other, np.full((4, 40), 0.1)]))
    alone = prepared([12, 8], np.vstack([active, other]))
    np.testing.assert_allclose(found[:30][varies], alone[:12], atol=1e-12)
    np.testing.assert_allclose(found[30:38], alone[12:], atol=1e-12)
    if taper == "hard":
        assert not found[:30][~varies].any()
        assert not found[38:].any()

    before = prepared([30], cells, noise_rows="all")
    order = derangement(np.random.default_rng(0), 40)
    corr = np.abs(np.corrcoef(active, forecast)[:12, 12:])
    shuffled = np.zeros((30, 5))
    shuffled[varies] = np.corrcoef(active[:, order], forecast)[:12, 12:]
    level = np.sqrt(2 * np.log(30)) * np.median(np.abs(shuffled), axis=0) / 0.6745
    np.testing.assert_allclose(level, 0, atol=1e-12)  # 18 of 30 rows are constant
    expected = corr > level if taper == "hard" else gaspari_cohn((1 - corr) / (1 - level))
    np.testing.assert_allclose(before[varies], expected, atol=1e-7)


@pytest.mark.parametrize("value", [0.0, 0.1, 1e6 + 0.1, 1e20, 1e30])
@pytest.mark.parametrize("n", [12, 97, 100])
def test_a_constant_row_is_found_whatever_its_value(value: float, n: int) -> None:
    """The standard deviation of a constant 1e20 is 49152 at 100 members, since its mean
    rounds: such rows counted, and at 1e30 the varying ones did not (the review)."""
    rng = np.random.default_rng(2)
    state = np.vstack([rng.standard_normal((20, n)), np.full((30, n), value)])
    expected = np.arange(50) < 20
    np.testing.assert_array_equal(varying_rows(state, [50]), expected)
    anomalies = state - state.mean(axis=1, keepdims=True)
    np.testing.assert_array_equal(varying_rows(anomalies, [50]), expected)
    np.testing.assert_array_equal(varying_rows(1e-15 * state[:20], [20]), np.ones(20, bool))
    state[3, 1] = np.nan
    with pytest.raises(ValueError, match="1 state rows hold values that are not finite"):
        varying_rows(state, [50])


def test_all_rows_count_as_before_when_asked() -> None:
    """``noise_rows = "all"``, written out: the median and ``n`` over every row, a third of them
    constant."""
    rng = np.random.default_rng(12)
    state, forecast = rng.standard_normal((30, 40)), rng.standard_normal((6, 40))
    state[20:] = 0.1
    loc = PriorAdaptiveLocalization([30], taper="soft", threshold="universal", noise_rows="all")
    loc.prepare(state, forecast, [], np.random.default_rng(0))
    order = derangement(np.random.default_rng(0), 40)
    shuffled = np.zeros((30, 6))
    shuffled[:20] = np.corrcoef(state[:20][:, order], forecast)[:20, 20:]
    level = np.sqrt(2 * np.log(30)) * np.median(np.abs(shuffled), axis=0) / 0.6745
    assert np.all(level > 0.05)
    corr = np.abs(np.corrcoef(state[:20], forecast)[:20, 20:])
    expected = gaspari_cohn((1 - corr) / (1 - level))
    np.testing.assert_allclose(loc.dense_taper()[:20], expected, atol=1e-12)


@pytest.mark.parametrize("n", [9, 12])
def test_below_ten_members_the_other_two_replace_a_sigmoid(
    n: int, caplog: pytest.LogCaptureFixture
) -> None:
    """By the soft taper with the universal threshold, inactive cells left out; not from 10 on."""
    rng = np.random.default_rng(9)
    state, projected = rng.standard_normal((20, n)), rng.standard_normal((4, n))
    state[5:17] = 0.3
    gain = rng.standard_normal((n, 4))

    def steps(**options: Any) -> list[np.ndarray]:  # noqa: ANN401
        update = AdaptiveLocalization([20], **options)
        rank_r = ProjectedAdaptiveLocalization([20], **options)
        return [
            update.localized_step(state, gain, projected, np.random.default_rng(1)),
            rank_r.projected_step(state, projected, 2 * projected, np.random.default_rng(1)),
        ]

    default, soft = steps(taper="sigmoid"), steps(taper="soft", threshold="universal")
    for found, expected in zip(default, soft, strict=True):
        assert np.array_equal(found, expected) == (n == 9)
    assert caplog.text.count("replaces the sigmoid") == (2 if n == 9 else 0)


@pytest.mark.parametrize("threshold", ["universal", "adaptive"])
def test_constant_rows_do_not_count_in_the_other_two(threshold: Any) -> None:  # noqa: ANN401
    """The per-update and the projected localization: the varying rows' steps are those of a
    state without the constant rows."""
    rng = np.random.default_rng(7)
    active, projected = rng.standard_normal((12, 40)), rng.standard_normal((6, 40))
    active -= active.mean(axis=1, keepdims=True)
    state = np.zeros((40, 40))
    state[::4][:10], state[1:3] = active[:10], active[10:]
    varies = np.ptp(state, axis=1) > 0
    active = state[varies]

    def step(blocks: list[int], values: Any, **options: Any) -> Any:  # noqa: ANN401
        generator = np.random.default_rng(1)
        if threshold == "universal":
            per_update = AdaptiveLocalization(blocks, threshold="universal", **options)
            gain, innovations = rng_gain, projected
            return per_update.localized_step(values, gain, innovations, generator)
        loc = ProjectedAdaptiveLocalization(blocks, threshold="adaptive", cutoff=1.0, **options)
        return loc.projected_step(values, projected, 2 * projected, generator)

    rng_gain = rng.standard_normal((40, 6))
    alone = step([12], active)
    np.testing.assert_allclose(step([40], state)[varies], alone, atol=1e-12)
    assert np.abs(step([40], state, noise_rows="all")[varies] - alone).max() > 1e-3


@pytest.mark.parametrize("cls", [PriorAdaptiveLocalization, AdaptiveLocalization])
@pytest.mark.parametrize("threshold", ["universal", "fixed"])
def test_unlocalized_variables_get_rows_of_ones_and_the_rest_is_unchanged(
    cls: type[PriorAdaptiveLocalization] | type[AdaptiveLocalization], threshold: str
) -> None:
    """The 5Spots MEC run (2026-11-07): the taper kept 0.0025% of the network's weights.
    ``unlocalized`` leaves a named variable's rows at 1; the other rows, and the run's
    localization stream, are those of the plain localization."""
    rng = np.random.default_rng(6)
    a, b = rng.standard_normal((12, 30)), rng.standard_normal((5, 30))
    sizes, names = [4, 6, 2], ["poro", "nn_params", "permx"]
    plain = cls(sizes, threshold=threshold)  # type: ignore[arg-type]
    exempt = cls(sizes, threshold=threshold, unlocalized=["nn_params"],  # type: ignore[arg-type]
                 variable_names=names)  # fmt: skip
    first, second = np.random.default_rng(1), np.random.default_rng(1)

    reference = plain._taper(a, b, first)
    taper = exempt._taper(a, b, second)

    assert first.random() == second.random()
    np.testing.assert_array_equal(taper[4:10], 1.0)
    np.testing.assert_array_equal(np.delete(taper, slice(4, 10), axis=0),
                                  np.delete(reference, slice(4, 10), axis=0))  # fmt: skip
    assert not np.all(reference[4:10] == 1.0)  # the exemption changed something


def test_an_unlocalized_variable_takes_the_unlocalized_rlmmac_step() -> None:
    """With every variable unlocalized the prior-taper step is the plain RLM-MAC step."""
    rng = np.random.default_rng(3)
    state = rng.standard_normal((6, 20))
    predicted = rng.standard_normal((4, 20))
    perturbed = rng.standard_normal((4, 20))
    reference = predicted.mean(axis=-1) + 0.1
    error = DataErrorCovariance.diagonal(np.ones(4))
    localization = PriorAdaptiveLocalization([2, 4], unlocalized=["a", "b"],
                                             variable_names=["a", "b"])  # fmt: skip
    localization.prepare(state, predicted, [], rng)

    plain = RLMMACUpdate(energy=1.0).step(
        state, predicted, perturbed, error, damping=0.5, reference_prediction=reference
    )
    localized = RLMMACUpdate(energy=1.0, localization=localization).step(
        state, predicted, perturbed, error, damping=0.5, reference_prediction=reference
    )

    np.testing.assert_allclose(localized, plain, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"unlocalized": ["c"], "variable_names": ["a", "b"]}, r"\['c'\], which are not state"),
        ({"unlocalized": ["a"]}, "needs the variables' names"),
        ({"unlocalized": "a", "variable_names": ["a", "b"]}, "must be a list"),
    ],
)
def test_unlocalized_names_are_checked(options: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        PriorAdaptiveLocalization([2, 3], **options)  # type: ignore[arg-type]


def _steps(loc: PriorAdaptiveLocalization | AdaptiveLocalization, path: str) -> tuple:  # type: ignore[type-arg]
    """``(localized, unlocalized)`` steps of one entry point on a non-square case."""
    rng = np.random.default_rng(8)
    n_state, n, n_data = 13, 17, 7
    dx = rng.standard_normal((n_state, n))
    gain = rng.standard_normal((n, n_data))
    r = rng.standard_normal((n_data, n))
    gains = [rng.standard_normal((n, n_data)) for _ in range(n)]
    sources = [rng.standard_normal((n, n)) for _ in range(2)]
    if isinstance(loc, PriorAdaptiveLocalization):
        loc.prepare(dx, rng.standard_normal((n_data, n)), [], rng)
    stream = np.random.default_rng(0)
    if path == "step":
        return loc.localized_step(dx, gain, r, stream), dx @ gain @ r
    if path == "members":
        plain = np.stack([dx @ g @ r[:, j] for j, g in enumerate(gains)], axis=-1)
        return loc.localized_member_steps(dx, iter(gains), r, stream), plain
    assert isinstance(loc, AdaptiveLocalization)
    return loc.localized_source_steps(dx, sources, stream), sum(dx @ p for p in sources)


@pytest.mark.parametrize(
    ("cls", "path"),
    [(PriorAdaptiveLocalization, "step"), (PriorAdaptiveLocalization, "members"),
     (AdaptiveLocalization, "step"), (AdaptiveLocalization, "members"),
     (AdaptiveLocalization, "sources")],
)  # fmt: skip
def test_unlocalized_rows_take_the_unlocalized_step_in_every_entry_point(
    cls: type[PriorAdaptiveLocalization] | type[AdaptiveLocalization], path: str
) -> None:
    """The numerics review: a mixed case (the middle block exempt) through each entry point
    (the gain, GIES's per-member gains, C-GIES's sources); the other rows stay tapered."""
    loc = cls([4, 5, 4], unlocalized=["b"], variable_names=["a", "b", "c"])
    localized, plain = _steps(loc, path)
    np.testing.assert_allclose(localized[4:9], plain[4:9], rtol=1e-12, atol=1e-12)
    assert not np.allclose(np.delete(localized, slice(4, 9), axis=0),
                           np.delete(plain, slice(4, 9), axis=0))  # fmt: skip


def test_an_unlocalized_block_is_not_warned_about(caplog: pytest.LogCaptureFixture) -> None:
    """The numerics review: no "updates are zeroed" warning about a block left unlocalized."""
    corr = np.full((3, 2), 0.1)
    shuffled = np.full((3, 2), 0.9)  # cutoff >= 1 in every block
    taper = adaptive_taper(corr, shuffled, [2, 1], 1.0, "hard", exempt=(False, True))
    np.testing.assert_array_equal(taper, [[0, 0], [0, 0], [1, 1]])
    assert caplog.text.count("block of 2") == 1
    taper = adaptive_taper(corr, shuffled, [1, 2], 1.0, "hard", exempt=(False, True))
    np.testing.assert_array_equal(taper[1:], 1.0)
    assert caplog.text.count("block of 2") == 1  # not warned again: exempt


def test_every_variable_unlocalized_is_warned(caplog: pytest.LogCaptureFixture) -> None:
    PriorAdaptiveLocalization([2, 3], unlocalized=["a", "b"], variable_names=["a", "b"])
    assert "every state variable is unlocalized" in caplog.text


@pytest.mark.parametrize("threshold", ["universal", "fixed"])
def test_exempt_rows_are_not_correlated_and_the_rest_is_tapered_as_before(threshold: str) -> None:
    """The coder's review: the exempt rows' correlations are skipped (a network's would be two
    dense temporaries); the other rows' taper is the one over every row, and the stream is
    unchanged."""
    from apex.algorithms.data_assimilation.localization import correlation as corr

    rng = np.random.default_rng(9)
    a, b = rng.standard_normal((40, 25)), rng.standard_normal((6, 25))
    sizes, names = [10, 22, 8], ["poro", "nn_params", "permx"]
    loc = PriorAdaptiveLocalization(sizes, threshold=threshold,  # type: ignore[arg-type]
                                    unlocalized=["NN_PARAMS"], variable_names=names)  # fmt: skip
    first, second = np.random.default_rng(2), np.random.default_rng(2)
    taper = loc._taper(a, b, first)
    order = derangement(second, 25)
    fixed = 3 / np.sqrt(25) if threshold == "fixed" else None
    reference = adaptive_taper(
        corr(a, b), None if fixed else corr(a[:, order], b), sizes, 1.0, "hard",
        fixed=fixed, exempt=(False, True, False),
    )  # fmt: skip
    assert first.random() == second.random()
    np.testing.assert_array_equal(taper[10:32], 1.0)  # matched in any case
    np.testing.assert_allclose(taper, reference, rtol=0, atol=0)
