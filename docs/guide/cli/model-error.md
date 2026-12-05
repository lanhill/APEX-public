---
audience: public
items:
  - cli:apex model-error pretrain
---

# The apex model-error commands

## Goal

Fit a single parameter vector, theta, for the networks of `pg_lstm` so that they learn what the prior forecasts of a run miss. The command `apex model-error pretrain` does this and writes the fitted theta (theta*) to a file you choose.

After this lesson you can run `uv run apex model-error pretrain` on a finished run, choose its options, and find its two output files.

## Prerequisites

- APEX is installed as described in the README, and you type commands from the APEX folder as `uv run apex ...`.
- A finished run of the prior that used `pg_lstm`'s `save_inputs`. Without the saved inputs the command has nothing to fit.
- Three choices you make up front: the number of epochs, a seed, and an output path ending in `.npz`.

## Steps

1. Locate the run directory of the finished prior run. It is the one positional argument, `run_dir`.
2. Choose `--epochs`, the number of full-batch Adam steps. The option's help suggests values such as 75, 150 or 1000.
3. Choose `--seed`, the seed of the initialization.
4. Choose `--out`, the path of the theta* file, ending in `.npz`.
5. Run the command. Optionally add the settings below.

```bash
uv run apex model-error pretrain RUN_DIR --epochs 150 --seed 1 --out theta_star.npz
```

### Required

| Name | Type | Meaning |
|---|---|---|
| `run_dir` | argument | A finished run of the prior with `pg_lstm`'s `save_inputs`. |
| `--epochs` | option | Full-batch Adam steps (e.g. 75, 150, 1000). |
| `--seed` | option | The seed of the initialization. |
| `--out` | option | theta* as `.npz` (one array named after the state variable). The record is written beside it as `.json`. |

### Optional

| Name | Default | Meaning |
|---|---|---|
| `--iteration` | `0` | The run's iterate. `0` is the prior. |
| `--learning-rate` | `0.001` | Adam's step size. |
| `--initialization` | `torch` | `torch` uses torch's default initialization. `prior` draws from N(0, prior-std^2) using the seed. |
| `--prior-std` | `0.001` | The standard deviation of the `prior` initialization. |
| `--threads` | `1` | Torch's threads. `1` gives bit-identical results. |
| `--weighting` | `inverse_variance` | `inverse_variance` weighs each datum by 1/sigma^2, the run's C_d. `unit` is unweighted, as in the method author's code. |

## Worked example

Suppose the finished prior run is in `runs/prior_run` and you want 150 epochs with seed 1:

```bash
uv run apex model-error pretrain runs/prior_run --epochs 150 --seed 1 --out theta/theta_star.npz
```

This fits theta on the prior (`--iteration` defaults to `0`) with the default learning rate, torch's initialization and inverse-variance weighting. When it finishes you have two files side by side:

- `theta/theta_star.npz`, holding one array named after the state variable.
- `theta/theta_star.json`, the record of the fit.

To reproduce the same theta* later, run the same command again. The seed and the default `--threads 1` give a bit-identical result.

A variant that starts from small random values around zero and fits without weighting:

```bash
uv run apex model-error pretrain runs/prior_run --epochs 150 --seed 1 --out theta/theta_unit.npz --initialization prior --prior-std 0.001 --weighting unit
```

## Pitfalls

- **The run lacks saved inputs.** The run must be a finished prior run made with `pg_lstm`'s `save_inputs`. A run made without it cannot be used.
- **A missing required option.** `--epochs`, `--seed` and `--out` have no defaults, so the command needs all three.
- **`--prior-std` seems to do nothing.** It only applies with `--initialization prior`. With the default `torch` initialization it has no effect.
- **Results differ from another run.** Compare only runs with the same seed, epochs, learning rate, initialization, weighting and thread count. Raising `--threads` above `1` gives up bit-identical results.
- **Unexpected weighting.** The default `inverse_variance` weighs data by the run's C_d. Use `--weighting unit` only if you want the unweighted fit of the method author's code.
- **Wrong iterate.** `--iteration 0` is the prior. Pass another number only if you mean a later iterate of the run.
- **Lost record.** Keep the `.json` next to the `.npz`. It is written beside it and describes the fit.

## What to read next

Continue with the other pages of the command-line guide for the commands that use a fitted theta* and the runs it came from.
