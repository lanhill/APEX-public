"""``adaptive_prior``'s ``frozen``: variables never updated (taper rows 0).

The MEC revision's identifiability control (comment C1): the network's parameters keep
their prior draw while the reservoir properties are updated, so ``r(m, theta_prior)`` stays
in every forecast. Checked in every storage: the frozen rows are exactly 0, the others'
taper is the plain localization's, and a resume keeps it.
"""

import numpy as np
import pytest

from apex.algorithms.data_assimilation.localization import PriorAdaptiveLocalization
from apex.domain.observations import DataKey

SIZES = [9, 14]
NAMES = ["perm", "nn_params"]
KEYS = [DataKey(f"t{i}", "y") for i in range(17)]


def _ensemble() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(11)
    return rng.standard_normal((23, 40)), rng.standard_normal((17, 40))


def _prepared(storage: str, **options: object) -> PriorAdaptiveLocalization:
    a, b = _ensemble()
    localization = PriorAdaptiveLocalization(
        SIZES, taper="soft", taper_storage=storage, block_rows=5,  # type: ignore[arg-type]
        variable_names=NAMES, **options,  # type: ignore[arg-type]
    )  # fmt: skip
    localization.prepare(a, b, KEYS, np.random.default_rng(3))
    return localization


@pytest.mark.parametrize("storage", ["dense", "packed", "recompute"])
def test_frozen_rows_are_zero_and_the_others_unchanged(storage: str) -> None:
    frozen = _prepared(storage, frozen=["nn_params"]).dense_taper()
    plain = _prepared(storage).dense_taper()
    assert np.all(frozen[9:] == 0.0)
    # The others' taper is the plain one's up to rounding: their correlations come from a
    # subset of the rows, which BLAS may round differently (about 1e-15 relative, as the
    # storages differ).
    np.testing.assert_allclose(frozen[:9], plain[:9], rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("storage", ["packed", "recompute"])
def test_a_resumed_frozen_taper_is_bit_for_bit(storage: str) -> None:
    original = _prepared(storage, frozen=["NN_PARAMS"])
    restored = PriorAdaptiveLocalization(
        SIZES, taper="soft", taper_storage=storage, block_rows=5,  # type: ignore[arg-type]
        variable_names=NAMES, frozen=["NN_PARAMS"],
    )  # fmt: skip
    restored.restore_state(original.export_state())
    assert restored.dense_taper().tobytes() == original.dense_taper().tobytes()


@pytest.mark.parametrize("storage", ["dense", "packed", "recompute"])
@pytest.mark.parametrize("block_rows", [0, 5])
@pytest.mark.parametrize(
    "extra",
    [
        {},
        {"tapered_rows": {"perm": 4}},  # another variable's parity option
        {"restricted": True},  # a model's own mask on the frozen rows too
    ],
)
def test_a_frozen_variable_takes_no_step_on_every_update_path(
    storage: str, block_rows: int, extra: dict[str, object]
) -> None:
    """localized_step and localized_member_steps leave the frozen rows exactly 0."""
    a, b = _ensemble()
    options = {k: v for k, v in extra.items() if k != "restricted"}
    localization = PriorAdaptiveLocalization(
        SIZES, taper="soft", taper_storage=storage, block_rows=block_rows,  # type: ignore[arg-type]
        variable_names=NAMES, frozen=["nn_params"], **options,  # type: ignore[arg-type]
    )  # fmt: skip
    if extra.get("restricted"):
        half = np.zeros((14, len(KEYS)), dtype=bool)
        half[:, ::2] = True
        localization.restrict(slice(9, 23), lambda _: half)
    localization.prepare(a, b, KEYS, np.random.default_rng(3))
    rng = np.random.default_rng(7)
    anomalies = rng.standard_normal((23, 40))
    gain = rng.standard_normal((40, 17))
    innovations = rng.standard_normal((17, 40))
    step = localization.localized_step(anomalies, gain, innovations, None)
    assert np.all(step[9:] == 0.0)
    assert np.any(step[:9] != 0.0)
    members = localization.localized_member_steps(
        anomalies, [rng.standard_normal((40, 17)) for _ in range(40)], innovations, None
    )
    assert np.all(members[9:] == 0.0)
    assert np.any(members[:9] != 0.0)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"frozen": ["theta"]}, "not state variables"),
        ({"frozen": "nn_params"}, "a list"),
        ({"frozen": ["nn_params"], "unlocalized": ["nn_params"]}, "unlocalized and frozen"),
        ({"frozen": ["nn_params"], "tapered_rows": {"nn_params": 3}}, "tapered_rows and frozen"),
        ({"frozen": ["nn_params", "NN_PARAMS"]}, "twice"),
        ({"frozen": ["perm", "nn_params"]}, "every state variable"),
    ],
)
def test_invalid_frozen_is_refused(options: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        PriorAdaptiveLocalization(SIZES, variable_names=NAMES, **options)  # type: ignore[arg-type]
