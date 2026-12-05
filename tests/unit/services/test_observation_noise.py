"""One seeded draw of a synthetic case's data errors (``services.synthetic``).

The Brugge MEC case's observations were its truth's simulated values exactly, while the
methods take each datum's variance as the error it carries (found 2026-12-01): its
normalized data mismatch at the truth was about 0, not about 1. These tests check the
draw: seeded, of the datum's own variance, zeros kept, and recorded.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from apex.core.errors import ConfigError
from apex.services.synthetic import add_observation_noise, noisy_values
from apex.storage.inputs import read_observations


def test_the_noise_has_each_datums_variance_and_is_seeded() -> None:
    values = np.full(20_000, 5.0)
    variances = np.full(20_000, 4.0)

    first = noisy_values(values, variances, seed=7)
    again = noisy_values(values, variances, seed=7)
    other = noisy_values(values, variances, seed=8)

    assert np.array_equal(first, again)
    assert not np.array_equal(first, other)
    # z = (d - v) / sigma is N(0, 1): mean within 4 standard errors, std within 2 %.
    z = (first - values) / 2.0
    assert abs(z.mean()) < 4 / np.sqrt(z.size)
    assert abs(z.std() - 1.0) < 0.02


def test_zeros_are_kept_and_do_not_shift_the_others_draws() -> None:
    values = np.array([0.0, 3.0, 0.0, 4.0])
    variances = np.ones(4)

    kept = noisy_values(values, variances, seed=1)
    every = noisy_values(values, variances, seed=1, keep_zero=False)

    assert kept[0] == 0.0
    assert kept[2] == 0.0
    # The non-zero data get the same noise whether zeros are kept or not.
    assert kept[1] == every[1]
    assert kept[3] == every[3]
    assert every[0] != 0.0


@pytest.mark.parametrize("variance", [-1.0, float("nan"), float("inf")])
def test_an_invalid_variance_is_refused(variance: float) -> None:
    with pytest.raises(ValueError, match="finite and non-negative"):
        noisy_values(np.zeros(2), np.array([1.0, variance]), seed=0)


def test_the_noisy_file_keeps_keys_and_variances_and_records_the_draw(tmp_path: Path) -> None:
    source = tmp_path / "observations.csv"
    source.write_text(
        "time,datatype,value,variance\n"
        "2020-01-01,WOPR:P1,100.0,100.0\n"
        "2020-01-01,WWCT:P1,0.0,1e-06\n"
        "2020-02-01,WBHP:P1,3000.0,1.0\n"
    )
    output = tmp_path / "noisy" / "observations.csv"

    record = add_observation_noise(source, output, seed=2061)

    before, after = read_observations(source), read_observations(output)
    assert after.keys == before.keys
    assert np.array_equal(after.variances, before.variances)
    assert after.values[1] == 0.0  # a zero water cut stays 0
    assert after.values[0] != before.values[0]
    assert after.values[2] != before.values[2]
    noted = json.loads(output.with_suffix(".noise.json").read_text())
    assert (noted["seed"], noted["rows"], noted["noisy"]) == (2061, 3, 2)
    assert record.noisy == 2
    assert noted["source"] == "observations.csv"
    # Written again from the same seed: the same file.
    again = tmp_path / "again.csv"
    add_observation_noise(source, again, seed=2061)
    assert again.read_text() == output.read_text()


def test_the_source_is_never_overwritten(tmp_path: Path) -> None:
    source = tmp_path / "observations.csv"
    source.write_text("time,datatype,value,variance\nt0,y,1.0,1.0\n")
    with pytest.raises(ConfigError, match="output is the source"):
        add_observation_noise(source, source, seed=0)
