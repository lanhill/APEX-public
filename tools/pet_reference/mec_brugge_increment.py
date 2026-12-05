"""Replay PET-fork's first GIES analysis of its Brugge MEC run, from its own seed.

The reference run (PET-fork's Brugge example, AutoAdaLoc, 20 iterations, no
pre-training: Eclipse 100, GIES RLM-MAC, AutoAdaLoc ``ini_only``, PG-LSTM MEC)
stored its prior ``init_ens.npz``, its prior forecast ``prior_forecast.npz``, its prior taper
``tapering_mtx.npz`` and its first accepted iterate ``debug_analysis_step_1.npz``, but not
the perturbed observations nor AdaLoc's shuffle. Both came from NumPy's global stream after
``np.random.seed(10)`` (``run_script_model_error.py``). This script repeats the run's own
steps in its order (seed, configuration, simulator object, model-error model, ``init_da``,
``Assimilate.run``), with ``Assimilate.calc_forecast`` patched to read the prior forecast
from its file (what the loop's own disabled ``debug_mode`` does) and to stop right after
the first analysis, so the stream, the perturbations
and the shuffle are the run's own. It checks the replay against the stored taper and the
stored first iterate, then writes APEX's parity inputs and PET's step.

Run in PET-fork's environment (``.venv-pet-fork``'s packages; never in APEX's), with
``pet-source`` (PET-fork @ 1348861) on the path and ``WORK`` holding the run's
configuration, CSVs, ``init_ens.npz``, ``obs_var.npz``, ``prior_forecast.npz``,
``tapering_mtx.npz``, ``debug_analysis_step_1.npz``, the example's ``ml_model_error.py`` (its
working copy, as the run's), ``model_error/`` and ``include/``::

    env -u PYTHONPATH python mec_brugge_increment.py PET_SOURCE WORK OUT.npz

About 30 GB of memory (the dense taper twice, the gain): run it on a compute host. The
output (about 2 GB) and the run's ``tapering_mtx.npz`` are the inputs of
``tests/parity/test_gies_mec_brugge_replay.py``; they stay outside the repository.
"""

import contextlib
import sys
import time
import types
from pathlib import Path

import numpy as np

PET_SOURCE, WORK, OUT = (Path(a).resolve() for a in sys.argv[1:4])
MAX_REJECTIONS = 6  # lambda x 2 per rejected trial (LAMBDA_FACTOR 2.0)


class StopReplay(Exception):
    """Raised by the patched forecast after the first analysis."""


def main() -> None:
    """Replay the reference's first analysis and write the parity inputs and its step."""
    import os

    os.chdir(WORK)
    sys.path[:0] = [str(PET_SOURCE), str(WORK)]
    # The example imports torchviz for a plot it never draws here.
    sys.modules["torchviz"] = types.SimpleNamespace(make_dot=None)  # type: ignore[assignment]
    # ResInsight's API: imported by the simulator module, used only for its viewer.
    sys.modules["rips"] = types.ModuleType("rips")

    # The run script's imports come before its seed.
    from input_output import read_config
    from ml_model_error import ModelErrorProd
    from pipt import pipt_init
    from pipt.loop.assimilation import Assimilate
    from pipt.misc_tools import analysis_tools as at
    from simulator.subsurf_flow import ecl_100

    permutations: list[np.ndarray] = []
    original_permutation = np.random.permutation

    def recorded_permutation(n):  # noqa: ANN001, ANN202
        p = original_permutation(n)
        permutations.append(np.array(p))
        return p

    np.random.permutation = recorded_permutation  # type: ignore[assignment]

    np.random.seed(10)  # noqa: NPY002 - the reference run's own global seed
    kd, kf = read_config.read_txt("brugge_model_error_config.pipt")
    sim = ecl_100(kf)
    prod_wells = ["BR-P-" + str(i) for i in range(1, 21)]
    inj_wells = ["BR-I-" + str(i) for i in range(1, 11)]
    me_model = ModelErrorProd(
        case_file="./model_error/BRUGGE_REF_FAULTS",
        schedule_file="./include/Hist",
        schedule_kws=["COMPDAT", "WCONHIST", "WCONINJH"],
        prod_wells=prod_wells,
        prod_data=["WOPR", "WBHP", "WWCT"],
        inj_wells=inj_wells,
        inj_data=["WBHP"],
        obs_data="./obs_var.npz",
        **{"hidden_size": 20},
    )
    kf["me_model"] = me_model
    analysis = pipt_init.init_da(kd, kf, sim)
    ens = analysis
    prior_state = at.aug_state(ens.current_state, ens.list_states)
    perturbed = np.array(ens.real_obs_data, dtype=np.float64)

    with np.load("prior_forecast.npz", allow_pickle=True) as f:
        prior_pred = f["pred_data"]
    captured: dict[str, object] = {}

    def forecast(self):  # noqa: ANN001, ANN202
        if self.ensemble.iteration == 0:
            self.ensemble.pred_data = prior_pred
            return
        captured["lam"] = float(self.ensemble.lam)
        captured["step"] = np.array(self.ensemble.step)
        captured["state"] = at.aug_state(self.ensemble.state, self.ensemble.list_states)
        raise StopReplay

    Assimilate.calc_forecast = forecast  # type: ignore[method-assign]
    assimilation = Assimilate(analysis)
    started = time.time()
    with contextlib.suppress(StopReplay):
        assimilation.run()
    print(f"first analysis replayed in {time.time() - started:.0f} s, lambda {captured['lam']}")

    with np.load("tapering_mtx.npz") as f:
        stored_taper = f["tapering_mtx"]
    taper_diff = float(np.max(np.abs(ens.tapering_mtx - stored_taper)))
    del stored_taper
    print("replayed taper vs stored: max |diff|", taper_diff)

    with np.load("debug_analysis_step_1.npz", allow_pickle=True) as f:
        stored_state = at.aug_state(f["state"].item(), ens.list_states)
    _, aug_pred = at.aug_obs_pred_data(
        ens.obs_data, prior_pred, ens.assim_index, ens.list_datatypes
    )

    # The stored iterate is the first *accepted* one: if the first trial was rejected, the
    # loop retried with lambda doubled. Find the trial that gives it.
    lam, step, state = captured["lam"], captured["step"], captured["state"]
    rejections = 0
    while (
        not np.allclose(state, stored_state, rtol=1e-8, atol=1e-10) and rejections < MAX_REJECTIONS
    ):
        rejections += 1
        ens.lam = lam * 2.0
        ens.calc_analysis()
        lam, step = float(ens.lam), np.array(ens.step)
        state = at.aug_state(ens.state, ens.list_states)
    diff = np.abs(state - stored_state)
    scale = np.maximum(np.abs(stored_state), 1e-300)
    print(
        f"replayed iterate vs stored (after {rejections} rejections, lambda {lam}): "
        f"max abs {diff.max():.3e}, max rel {(diff / scale).max():.3e}"
    )

    sizes = [int(np.asarray(ens.current_state[n]).shape[0]) for n in ens.list_states]
    np.savez(
        OUT,
        in_state=prior_state,
        in_predicted=np.asarray(aug_pred[:, : ens.ne], dtype=np.float64),
        in_reference_prediction=np.asarray(aug_pred[:, ens.ne], dtype=np.float64),
        in_cov_data=np.asarray(ens.cov_data, dtype=np.float64),
        in_scale_data=np.asarray(ens.scale_data, dtype=np.float64),
        in_damping=np.float64(lam),
        in_rejections=np.int64(rejections),
        in_permutation=permutations[0] if permutations else np.array([], dtype=np.int64),
        in_permutations_drawn=np.int64(len(permutations)),
        meta_pet_commit=np.array("1348861b08314b8b3f3e1ccf886c7c095273e202"),
        meta_numpy_version=np.array(np.__version__),
        meta_seed=np.int64(10),
        in_state_scaling=np.asarray(ens.state_scaling, dtype=np.float64),
        in_names=np.array(ens.list_states),
        in_sizes=np.array(sizes, dtype=np.int64),
        out_perturbed_observations=perturbed,
        out_step=step,
        out_state=state,
        out_stored_state=stored_state,
        out_taper_vs_stored_max_abs=np.float64(taper_diff),
        out_state_vs_stored_max_abs=np.float64(diff.max()),
        out_state_vs_stored_max_rel=np.float64((diff / scale).max()),
    )
    print("wrote", OUT)


if __name__ == "__main__":
    main()
