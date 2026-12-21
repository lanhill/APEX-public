"""``[[field_responses]]`` from OPM Flow's own restarts (``-m integration``).

The small CO2STORE deck of ``test_geophysics_co2store.py`` (10 x 1 x 10 cells, 360 days, one
run), a saturation log along the injector's column and the CO₂'s thickness in every column.
The reference reads the same restart with resdata, not APEX's case-state reader.
"""

import shutil
from pathlib import Path

import numpy as np
import pytest

from apex.core.simulation import MemberInput
from apex.domain.observations import DataKey
from apex.services import composition

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(shutil.which("flow") is None, reason="OPM Flow is not installed"),
]
resfile = pytest.importorskip("resdata.resfile")

DECKS = Path(__file__).resolve().parent / "data" / "co2store"
DATE = "2020-12-26"  # 4 x 90 days after 2020-01-01
NX, NZ = 10, 10


def test_a_log_and_a_map_of_a_real_run(tmp_path: Path) -> None:
    cells = np.arange(NX * NZ)
    log = NX * np.arange(NZ)  # i = j = 0
    np.savez(tmp_path / "log.npz", cell=log, group=np.arange(NZ), weight=np.ones(NZ))
    np.savez(tmp_path / "map.npz", cell=cells, group=cells % NX, weight=np.full(cells.size, 5.0))
    np.save(tmp_path / "log.npy", np.zeros(NZ))
    np.save(tmp_path / "map.npy", np.zeros(NX))
    entries = "".join(
        f"""
[[observations.fields]]
time = "{DATE}"
datatype = "{name}"
file = "{name}.npy"
variance = 1e-2

[[field_responses]]
datatype = "{name}"
operator = "group_sum"
field = "SGAS"
options = {{ groups_file = "{name}.npz" }}
"""
        for name in ("log", "map")
    )
    (tmp_path / "config.toml").write_text(f"""
[run]
name = "co2"
seed = 1

[[state.variables]]
name = "unused"
size = 1

[prior]
ensemble_size = 2
generator = {{ name = "gaussian", options = {{ mean = 0.0, std = 1.0 }} }}

[case]
kind = "real"

[simulator]
name = "opm_flow"
options = {{ deck_template_file = "{DECKS / "gas_water.mako"}", case_dir = "{DECKS}" }}

[method]
name = "esmda"
options = {{ inflation = [1.0] }}
{entries}
""")
    config = composition.load_config(tmp_path / "config.toml")
    simulator = composition.forecast_stack(config).simulator
    keys = [DataKey(DATE, "log", k) for k in range(NZ)] + [
        DataKey(DATE, "map", i) for i in range(NX)
    ]
    member = tmp_path / "member"
    member.mkdir()
    got = simulator.run(MemberInput(0, {"unused": np.zeros(1)}, member), keys)

    (restart,) = member.rglob("*.UNRST")
    last = np.array(resfile.ResdataFile(str(restart))["SGAS"][-1].numpy_view(), dtype=np.float64)
    sgas = last.reshape(NZ, NX)  # every cell is active
    assert sgas.max() > 0.05  # the box is closed: little CO2 goes in, but some
    np.testing.assert_allclose(got[:NZ], sgas[:, 0], rtol=0, atol=1e-7)
    np.testing.assert_allclose(got[NZ:], 5.0 * sgas.sum(axis=0), rtol=0, atol=1e-5)
