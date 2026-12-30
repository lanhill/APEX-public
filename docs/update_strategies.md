---
audience: public
items:
  - plugin:update_strategies:adaptive_rows
  - plugin:update_strategies:approx
  - plugin:update_strategies:ert_adaptive
  - plugin:update_strategies:ert_esmda
  - plugin:update_strategies:ert_localized
  - plugin:update_strategies:full
  - plugin:update_strategies:gmac
  - plugin:update_strategies:hybrid
  - plugin:update_strategies:local_analysis
  - plugin:update_strategies:local_rlmmac
  - plugin:update_strategies:margis
  - plugin:update_strategies:rlmmac
  - plugin:update_strategies:subspace
  - plugin:update_strategies:subspace2
---

# Choosing an update strategy

This page teaches how to choose and configure an update strategy. [The update strategies' index](guide/plugins/update_strategies.md) lists the plugins one by one, and [the reference](reference/plugins/update_strategies.md) holds every option as the code defines it.

## Goal

You will choose and configure an update strategy, the `[method.strategy]` part of the `[method]` section of a run configuration. By the end you will be able to:

- list the available plugins with `apex plugins`,
- pick a strategy that your method accepts,
- write a valid TOML section for it, including a localization,
- check the configuration with `apex validate` before you start a run with `apex run`.

The strategies covered are `adaptive_rows`, `approx`, `ert_adaptive`, `ert_esmda`, `ert_localized`, `full`, `gmac`, `hybrid`, `local_analysis`, `local_rlmmac`, `margis`, `rlmmac`, `subspace` and `subspace2`. The `rlmmac` damping scheme is covered at the end, because it shares its name with a strategy.

## Prerequisites

- An APEX configuration file in TOML, with a `[method]` section.
- A rough idea of which method you use: `es`, `esmda`, `gies`, `lm_enrml`, `gn_enrml`, `multilevel_esmda` or `chop`.

## Terms used on this page

- **Update strategy**: the analysis that turns the forecast ensemble into an updated ensemble. You choose it in `[method.strategy]`.
- **Method**: the ensemble algorithm in `[method]`. Each method accepts only some strategies.
- **`gies`**: the iterative smoother whose loop runs the RLM-MAC update (regularised Levenberg-Marquardt for the minimum-average-cost problem) with damped strategy updates.
- **`chop`**: a method that wraps another method (its option `inner`, default `"gies"`) and estimates localization and gain hyper-parameters per member. It needs the `rlmmac` strategy.
- **ERT**: the tool whose analysis the `ert_*` strategies reproduce. **PET**: a reference tool; `margis` and `subspace2` follow its rules of the same names.
- **Singular-value energy**: many strategies truncate a singular value decomposition. They keep the leading directions that together hold a given fraction of the sum of the singular values (see `energy` below).
- **Block**: a state variable. The state is a vector made of several variables laid out one after the other, and `block_sizes` lists the length of each, in state order.
- **Fidelity level**: one of the groups of ensemble members, each run with its own simulator model (for example a coarser grid), used by `multilevel_esmda`.

## See what is installed

List every plugin with its options:

```bash
uv run apex plugins
```

For the full descriptions as JSON, add `--json`:

```bash
uv run apex plugins --json
```

## The strategies at a glance

| Plugin | What it is |
|---|---|
| `adaptive_rows` | Adaptive localization per state row, recomputed at every update. |
| `approx` | Approximate (TSVD) Levenberg-Marquardt update; the ES/ES-MDA analysis at `damping=0`. |
| `ert_adaptive` | ERT's adaptive localization (`AdaptiveESMDA`). Status: validated. |
| `ert_esmda` | ERT's ES-MDA analysis (`iterative_ensemble_smoother.ESMDA`). Status: validated. |
| `ert_localized` | ERT's localized ES-MDA (`LocalizedESMDA`): the Kalman gain times a given taper. Status: validated. |
| `full` | Full LM update with the prior-increment term; needs each member's prior state. |
| `gmac` | GMAC: the update of `gies` with per-member step metrics from composable terms. |
| `hybrid` | The multilevel hybrid update: one gain from every fidelity level's anomalies. |
| `local_analysis` | Local analysis: groups of state updated with their locally selected data. |
| `local_rlmmac` | Local analysis with the RLM-MAC update of `gies` in each group. |
| `margis` | Marginalised IES of Stordal et al. (2023), PET's `margis`. |
| `rlmmac` | Regularised Levenberg-Marquardt update for the minimum-average-cost problem (RLM-MAC). |
| `subspace` | Ensemble subspace update: an iterative update of each member's weights. |
| `subspace2` | Ensemble-transform IES of Raanes et al. (2019), PET's `subspace2`. |

## Which methods take which strategy

A method refuses a strategy it cannot run when the configuration is checked (`apex validate`, or the start of `apex run`), before anything is simulated, and the message says why. "yes" means the combination is accepted.

| Strategy | `es` | `esmda` | `gies` | `lm_enrml` | `gn_enrml` | `multilevel_esmda` | `chop` |
|---|---|---|---|---|---|---|---|
| `adaptive_rows` | yes | yes | no | yes | yes | no | no |
| `approx` | yes | yes | yes | yes | yes | no | no |
| `ert_adaptive` | yes | yes | no | no | yes | no | no |
| `ert_esmda` | yes | yes | no | no | yes | no | no |
| `ert_localized` | yes | yes | no | no | yes | no | no |
| `full` | no | no | yes | yes | yes | no | no |
| `gmac` | no | no | yes | yes | no | no | no |
| `hybrid` | no | no | no | no | no | yes | no |
| `local_analysis` | yes | yes | no | yes | yes | no | no |
| `local_rlmmac` | no | no | yes | yes | no | no | no |
| `margis` | no | no | yes | yes | yes | no | no |
| `rlmmac` | no | no | yes | yes | no | no | yes |
| `subspace` | no | no | yes | yes | yes | no | no |
| `subspace2` | no | no | yes | yes | yes | no | no |

The reasons for a "no":

- `full`, `subspace`, `subspace2` and `margis` include the prior-increment term of an iterative method (each member is pulled back towards its prior). ES-MDA's steps have no such term: each step updates the current ensemble. With `es` and `esmda`, use `approx`.
- `rlmmac`, `local_rlmmac` and `gmac` need the forecast at the mean state, which only the methods built on the loop of `gies` make (`gies` and `lm_enrml`). `es` and `esmda` do not make it, so they refuse these strategies. `gn_enrml` refuses them for a different reason: it runs at damping 0, and RLM-MAC needs a damping above 0 to regularise its step. With `gn_enrml`, use `approx`, `full`, `subspace`, `subspace2` or `margis`.
- **Localized updates with `gies`:** choose `local_rlmmac`. `gies` refuses `local_analysis` and `adaptive_rows` (`adaptive_rows` has no RLM-MAC variant; with `lm_enrml` it is accepted).
- The ERT strategies do not support damped updates, so `gies` and `lm_enrml` refuse them. Use them with `es`, `esmda` or `gn_enrml`.
- `chop` needs the `rlmmac` strategy, because it tapers that strategy's gain per member.
- `multilevel_esmda` runs only the `hybrid` update. Leave out `[method.strategy]`, or name `hybrid`. In turn, `hybrid` needs fidelity levels, which only `multilevel_esmda` defines (see the example below).

## Steps

1. Pick a strategy from the tables that your method accepts.
2. Add `[method.strategy]` with `name = "<plugin>"`, and put its options in `options = { ... }`.
3. Set only the options you want to change; the rest keep their defaults. Unknown options are rejected.
4. Run `apex plugins` to read the options in your installation.
5. Check the configuration. Nothing is simulated:

```bash
uv run apex validate config.toml
```

   Add `--json` to get the validation as JSON. `--root` sets the services root, the folder that holds your APEX service setup, including `service.toml` (its `[service]` section is separate from the run configuration). The default is `$APEX_HOME`, else `~/.apex/service`; you only need `--root` if your services live elsewhere:

```bash
uv run apex validate config.toml --root /path/to/services
```

6. Start the run:

```bash
uv run apex run config.toml
```

   `--max-steps N` stops after N analysis steps. Progress goes to standard error by default; `--no-progress` turns it off and `--progress` turns it on.
7. To stop a running run at its next checkpoint, and to continue it later:

```bash
uv run apex stop path/to/run_dir
uv run apex resume path/to/run_dir
```

   `apex resume` also takes `--max-steps` and `--progress`/`--no-progress`.

### The shared options `energy`, `truncation` and `max_batch_mb`

- `energy` (a number in `(0, 1]`) is the fraction of the singular-value sum that is kept. A lower value drops more of the weak directions, so the update is smoother and cheaper but uses less of the data. A value of `1` keeps everything. The defaults are `0.98` for `adaptive_rows`, `approx`, `full`, `hybrid`, `local_analysis` and `subspace`, and `0.95` for `gmac`, `local_rlmmac` and `rlmmac` (GIES's value). When you switch strategy, set `energy` explicitly if you want to keep a value.
- `truncation` (a number in `(0, 1]`, default `0.99`) is the same idea for the ERT strategies: the fraction of the singular values kept in the inversion.
- `max_batch_mb` (default `256.0`) is the memory budget of one batch of state rows, in the strategies that have it. Lower it if memory is short.

### Localization

`approx`, `gmac`, `local_analysis`, `local_rlmmac` and `rlmmac` take a localization. Do not put it in the strategy's `options`: choose it in its own section, `[method.localization]`, which has a `name` and optional `options`, and APEX passes it to the strategy. Localization plugins include `adaptive` (taper built once from the prior), `adaptive_per_update` (recomputed at every update) and `distance` (around well locations). Their `block_sizes` come from the state layout. With no `[method.localization]`, nothing is localized, except that `local_analysis`, `local_rlmmac` and `adaptive_rows` select data by prior correlation.

A localized `gies` run, with a soft taper and a fixed correlation cutoff of 0.3:

```toml
[method]
name = "gies"

[method.strategy]
name = "rlmmac"

[method.localization]
name = "adaptive"
options = { taper = "soft", threshold = "fixed", cutoff = 0.3 }
```

**Options of `adaptive`**

- `threshold`: `"fixed"` (default) or `"universal"`. The fixed threshold is `cutoff` for every datum and cell. The universal one is estimated per state variable and datum from correlations with a shuffled ensemble, and it grows with the variable's size: with many cells and few members it can keep almost nothing. (The universal threshold was the default until 2026-12-16; runs started before keep it when they resume.)
- `threshold_scale`: positive number, unset by default. A multiplier of the universal threshold; larger keeps fewer correlations. Giving it selects `threshold = "universal"`; with `"fixed"` every value but 1 is refused.
- `noise_rows`: `"varying"` (default) or `"all"`. Which cells the universal threshold counts. `"varying"` leaves out cells that are constant over the ensemble, such as inactive cells; `"all"` counts them too, which lowers the threshold and lets noise through. It was the rule until 2026-12-16, and runs started before keep it when they resume.
- `cutoff`: number in `(0, 1)`, unset by default, which means `3/sqrt(N)` for `N` members (0.3 at 100). A run needs at least 10 members to start with this default; if failed members later leave fewer, the universal threshold is used, with a warning. Below 36 members a warning says that the default keeps only strong correlations. The fixed threshold on the absolute correlation. Only with `threshold = "fixed"`.
- `taper`: `"hard"` (default), `"soft"` or `"sigmoid"`. `"hard"` keeps correlations above the threshold and drops the rest, `"soft"` scales them down smoothly (Gaspari-Cohn), and `"sigmoid"` uses a steep logistic step. With the default threshold, `"soft"` keeps part of every correlation from 37 members on: a correlation of zero has the weight 0.03 at 100 members and 0.14 at 1,000. Use `"hard"`, or a `cutoff` above 0.5, to remove it.
- `unlocalized`: list of strings, default empty. State variables updated without localization (their taper rows are 1). Use it for variables whose single entries correlate too weakly with the data for the threshold, for example a parameter vector named `nn_params`, which would otherwise be switched off almost entirely.
- `frozen`: list of strings, default empty. State variables never updated (their taper rows are 0): they keep their prior draw while the others are updated. Not together with `unlocalized` for the same variable, and not for every variable.
- `tapered_rows`: a parity option for replicating a published study; see [the reference](reference/plugins/localizations.md).
- `taper_storage`: `"auto"` (default), `"dense"`, `"packed"` or `"recompute"`. How the taper is kept between updates; memory and time differ, and the results agree up to rounding. `"dense"` keeps the whole `(n_state, n_data)` array. `"packed"` stores a hard taper at one bit per entry (no saving for `soft` and `sigmoid`). `"recompute"` rebuilds the taper's rows for each block at every update, which costs time but little memory, unless `keep_taper` keeps them. `"auto"` chooses `"packed"` for a `hard` taper and `"recompute"` otherwise.
- `keep_taper`: `true` or `false`, unset by default. Whether the rows that `"recompute"` builds at the first update stay in memory for the later ones (`n_state * n_data * 8` bytes: 2.7 GB for 240,192 unknowns against 1,400 data). `true` keeps them whatever their size, `false` computes them again at every update, and unset follows [the computer's own settings](service.md#defaults-of-one-machine-machine-optionstoml) or, without them, keeps them up to 8 GB (the log says so when a taper is larger); with `taper_storage = "recompute"` given by name, unset keeps nothing, and neither does it in ERT's `APEX_UPDATE`, which prepares each update anew. The memory is held during the forecasts too, for each run. Later updates with a `soft` or `sigmoid` taper are much faster with it. The results and the checkpoints are identical, so a run may be resumed on a computer with another default. The other storages do not use it.
- `block_rows`: integer, default `4096`. State rows per block when the taper is built and the gain is formed. `0` forms each whole. Any value works with any `taper_storage`.

For a large state with few members, a fixed threshold, a variable left unlocalized and a memory-friendly taper storage:

```toml
[method]
name = "gies"

[method.strategy]
name = "local_rlmmac"

[method.localization]
name = "adaptive"
options = { threshold = "fixed", cutoff = 0.3, unlocalized = ["nn_params"], taper_storage = "packed", block_rows = 2048 }
```

**Options of `adaptive_per_update`**

- `threshold`, `noise_rows`, `cutoff`, `taper` and `unlocalized` work as in `adaptive`. With `threshold = "fixed"` the option `threshold_scale` is not accepted. The `hard` taper keeps exactly the correlations with `|rho| > cutoff`; `soft` reaches 0 only at `|rho| = 2 cutoff - 1`, so below 0.5 it keeps a little of every correlation.
- `threshold_scale`: number, unset by default. A multiplier of the universal threshold, which it selects.

**Options of `distance`**

- `grid`: list of three integers `[nx, ny, nz]`. Each state variable is one grid property in Eclipse order, so every block size must equal `nx * ny * nz`. Required.
- `positions`: a table from well name to completion cells `[[i, j, k], ...]`, 1-based as in Eclipse decks. Required.
- `radius`: number, the localization length in cells. Required.
- `taper`: `"gaspari_cohn"` (default) or `"furrer_bengtsson"`.
- `anisotropy`: `[ratio, angle in degrees]`, default `[1.0, 0.0]` (isotropic).
- `unlisted`: `"error"` (default) refuses the run when data belong to a well missing from `positions`, so a misspelt well cannot silently drop its data; `"zero"` leaves the state untouched by them.

### Options

**`adaptive_rows`**

- `energy`: number, default `0.98`.
- `threshold`: correlation threshold in `[0, 1)`. Unset by default, which means `3 / sqrt(N)` for `N` members. That default needs at least 10 members to start; if failed members later leave fewer, the universal threshold is used, with a warning. Set `threshold` yourself to start with fewer. A higher threshold keeps fewer correlations.
- `max_batch_mb`: number, default `256.0`.

**`approx`**

- `energy`: number, default `0.98`.
- `empirical_data_error`: true or false, default `false`. If true, the inversion uses the perturbations' own covariance for the data error instead of the nominal one (PET's `emp_cov`).
- `sensitivities`: true or false, default `false`. If true, the data anomalies come from the simulator's member-mean sensitivity times the state anomalies. Not with a localization.

**`ert_adaptive`**

- `truncation`: number, default `0.99`.
- `threshold`: correlation threshold. Unset by default: ERT's `3 / sqrt(N)`, which needs at least 10 members to start; if failed members later leave fewer, the universal threshold is used, with a warning. Set `threshold` yourself to start with fewer.
- `n_jobs`: integer, default `1`. Worker processes for the per-row-pattern inversions; 1 keeps the analysis within the run's own core.
- `max_batch_mb`: number, default `256.0`.

**`ert_esmda`**

- `truncation`: number, default `0.99`.
- `max_batch_mb`: number, default `256.0`.

**`ert_localized`**

- `taper_file`: a path. **Required**, no default. A `.npy` file, or an `.npz` file holding an array named `taper`. The array has shape `(n_state, n_data)` with values in `[0, 1]`. Rows follow the state layout order and columns follow the order of the analysis data. APEX can only check the shape, so build the file for the configuration you use it with.
- `truncation`: number, default `0.99`.
- `max_batch_mb`: number, default `256.0`.

**`full`**

- `energy`: number, default `0.98`.
- `block_sizes`: list of integers, unset by default. APEX passes the sizes of the state variables, so you normally leave it out. Without it the whole state is one block for the default scaling.
- `state_scaling`: an explicit scaling per state row (or an `.npz` holding it as `scaling`), replacing the default prior-ensemble standard deviation per variable. Unset by default.
- `state_scaling_file`: a path to such a file. Unset by default.

`full` needs each member's prior state, the state before any update. The iterative methods (`gies`, `lm_enrml`, `gn_enrml`) provide it. `state_scaling` and `state_scaling_file` are two ways of giving the same scaling; set only one.

**`gmac`**

`gmac` replaces the single step metric of `rlmmac` by a sum of terms, each a transform of the state, a norm, and a weight. Use `terms` to write them out, or `code` as a shorthand.

- `terms`: list of tables, unset by default. Each table has:
  - `transform = {name, options}`: how the state is transformed before the norm is taken. `identity` is the ensemble-whitened state (the paper's I term).
  - `norm = {name, options}`: the norm of the transformed state. `l2sq` is the squared L2 norm; its metric is the same for every member.
  - `weight`: how strongly the term counts, either `{rule = "trace", alpha = ...}` or `{rule = "fixed", value = ...}`.
- `code`: string, unset by default. A shorthand used instead of `terms`. With neither `terms` nor `code`, the metric is one identity `l2sq` term, which is `code = "100"` and gives the same update as `rlmmac`. Other codes are best read from the paper that introduced GMAC; if you are unsure, write `terms` explicitly.
- `variables`: list of strings, unset by default (all variables). The variables that the total-variation and histogram terms of the code use.
- `energy`: number, default `0.95`.
- `form`: `"subspace"` (the paper's algorithm, default) or `"direct"` (`M_D + alpha M_j`, inverted whole).
- `metric_floor`: number, default `1e-10`. Eigenvalues of the step metric below this fraction of the largest are dropped (subspace form).
- `metric_energy`: number in `(0, 1)`, unset by default. Keeps only the eigenvalues up to the first whose cumulative share exceeds this fraction. When unset, it is 0.99 if no term is `identity`, and off otherwise.
- `constraints`: list of tables, unset by default. Soft constraints on the model itself (C-GIES): each pulls the update towards satisfying an inequality or equality. Each table has `function = {name, options}` (the constraint, from the `gmac_constraints` registry), `metric = {name, options}` (from `gmac_constraint_metrics`) and `weight` (`{rule = "trace", w = ...}` or `{rule = "fixed", value = ...}`). When you set `constraints`, the regularisation term defaults to the identity (`code = "100"`). `apex plugins` lists the registered function and metric names.
- `localize_constraints`: true or false, default `true`. With a localization, the constraint terms are tapered too, each with its own taper. Set it to false to taper only the data terms.

The constraint metrics are:

- `log_barrier`, the default for inequalities: the barrier `D(x) = -sum log(x + a)` with `x = -h >= 0`. Option `a`: number, default `0.1`, the offset.
- `log_channel`, the default for equalities: the channel `D(x) = sum log(|x| + b)`. Options: `b` (default `0.1`) and `epsilon` (default `0.001`), the offsets; and `curvature`, one of `"absolute_hessian"` (default), `"absolute_trace"` or `"paper"`. `absolute_hessian` uses the Hessian's absolute value with a positive weight; `absolute_trace` uses the negative Hessian with a positive weight (it may become indefinite); `paper` uses the negative Hessian with the paper's negative trace weight, and is the one that uses `epsilon`.

**`hybrid`**

- `energy`: number, default `0.98` (kept per level).

**`local_analysis`**

- `energy`: number, default `0.98`.
- `block_sizes`: list of integers, unset by default; APEX passes the state variable sizes for the default data selection.
- `weight`: true or false, default `false`. If true, each local increment is also multiplied by the taper; by default only its support is used.

**`local_rlmmac`**

- `energy`: number, default `0.95`.
- `block_sizes`: list of integers, unset by default; set from the state layout.
- `weight`: true or false, default `false`. By default the taper only decides which data each group uses.

**`margis`**

- `nu`: number, unset by default, which means `N - 1` (PET's). It is the degrees of freedom of the prior on each data type's error scale. Larger values trust the data error covariance more.
- `s`: number, default `1.0`. The prior scale of the whitened errors: 1 says the data error covariance is right on average.

**`rlmmac`**

- `energy`: number, default `0.95`.
- `scale_data_anomalies`: true or false, default `true`. If false, the data anomalies are left unscaled to reproduce PET-style runs; the update then does not follow the theory and a warning is logged.

**`subspace`**

- `energy`: number, default `0.98`.

**`subspace2`**

- No options.

### The method's own options and the damping scheme

- `gies` has `max_trials_per_iteration` (integer, unset by default): retry a rejected trial within the same iteration, with more damping, up to this many trials. Unset, every trial is one iteration.
- `lm_enrml` and `gn_enrml` have `max_inner_iterations` (integer, default `10`): the number of rejected trials in a row after which the run stops.
- `max_iterations` (default `10`, at least 1) in `[method]` applies to the iterative methods.

The name `rlmmac` also exists as a damping scheme, chosen in `[method.damping]` with `name = "rlmmac"`. It is the default of `gies`, and is separate from the `rlmmac` strategy. Its options:

- `initial`: number, default `1.0`. The damping of the first analysis; positive.
- `factor`: number, default `2.0`. The damping is multiplied by it after a rejected trial; greater than 1.
- `minimum`: number, unset by default (no floor). The damping is not reduced once it is at or below this.
- `data_mismatch_tolerance`: number, default `0.01`. The run has converged when an improving trial changes the mean data mismatch by a relative amount below this.
- `reduction`: number in `(0, 1]`, default `0.9`. The damping is multiplied by it after an accepted trial.
- `converge_on_rejection`: true or false, default `false`. If true, a worse trial within the tolerance also stops the run; otherwise it is rejected and the damping raised.
- `max_stalled_rejections`: integer, default `3`. Stop after this many consecutive rejected trials within the tolerance.
- `confirm_convergence`: true or false, default `false`. If true, a small improvement stops the run only when the damping is at its `minimum` or the previous accepted trial was small too. Set it to true when a run seems to stop too early.

## Worked example

`full` with a lower `energy`, for `lm_enrml`:

```toml
[method]
name = "lm_enrml"
max_iterations = 10

[method.strategy]
name = "full"
options = { energy = 0.95 }
```

Options you did not write keep their defaults. A lower `energy` than `0.98` keeps fewer singular directions.

`gies` with the `rlmmac` strategy, an unscaled variant of the data anomalies, and its damping scheme:

```toml
[method]
name = "gies"

[method.strategy]
name = "rlmmac"
options = { energy = 0.95, scale_data_anomalies = false }

[method.damping]
name = "rlmmac"
options = { initial = 1.0, factor = 2.0, max_stalled_rejections = 3 }
```

A strategy without options needs only its name:

```toml
[method]
name = "gies"

[method.strategy]
name = "subspace2"
```

`gmac` with one explicit term: the identity transform, the `l2sq` norm and a fixed weight of 1. This is the same metric as the default, written out so you can add further terms next to it:

```toml
[method]
name = "gies"

[method.strategy]
name = "gmac"
options = { energy = 0.95, form = "subspace", terms = [
  { transform = { name = "identity", options = {} }, norm = { name = "l2sq", options = {} }, weight = { rule = "fixed", value = 1.0 } },
] }
```

`ert_localized` with its required `taper_file` (the path is a placeholder for your own `.npy` or `.npz` file):

```toml
[method]
name = "es"

[method.strategy]
name = "ert_localized"
options = { taper_file = "path/to/taper.npy", truncation = 0.99 }
```

`multilevel_esmda` defines the fidelity levels that `hybrid` needs. Its options are:

- `inflation`: the ES-MDA inflation factors, one per assimilation step. The values of `1 / alpha_i` must sum to 1, so `[2.0, 2.0]` means two steps.
- `levels`: one table per level, coarsest first. `members` is the number of members of the level and `weight` its weight in the combined gain; the weights are normalised to sum 1. The `members` of all levels must add up to the ensemble size of your prior (here 100).

Leaving out `[method.strategy]` gives `hybrid` with its defaults; naming it, as here, lets you set its options:

```toml
[method]
name = "multilevel_esmda"

[method.options]
inflation = [2.0, 2.0]
levels = [
  { members = 80, weight = 0.7 },
  { members = 20, weight = 0.3 },
]

[method.strategy]
name = "hybrid"
options = { energy = 0.98 }
```

Finally, list the plugins and check a configuration without simulating anything:

```bash
uv run apex plugins
uv run apex validate config.toml
```

## Pitfalls

- **Unknown options are rejected.** `hybrid` and `subspace` accept only `energy`; `subspace2` accepts no options.
- **The ERT strategies need the `ert` extra.** Install it with `uv sync --locked --inexact --extra ert` (`--inexact` keeps the extras you already have); without it, `apex validate` refuses `ert_adaptive`, `ert_esmda` and `ert_localized` and says so.
- **`ert_localized` needs `taper_file`.** It has no default, so the section is invalid without it, and the file's shape must match your state and data.
- **Different defaults.** `energy` is `0.95` in `gmac`, `local_rlmmac` and `rlmmac`, and `0.98` elsewhere. The ERT strategies use `truncation` with `0.99`.
- **Small ensembles and `threshold`.** The default `3 / sqrt(N)` is refused below ten members for `adaptive_rows`, `ert_adaptive` and the adaptive localizations when a run starts: give a `cutoff`, or `threshold = "universal"`. If failed members leave fewer than ten later, they go on with the universal threshold and a warning. That threshold often keeps nothing of a large variable, and it is 0 for a variable with a single varying value: a `hard` taper then keeps every correlation of that variable, and a `soft` one still scales them. A `sigmoid` taper, which does not use that threshold, is replaced by the `soft` one for such updates.
- **Universal thresholds on large states.** With many cells and few members, the `adaptive` and `adaptive_per_update` localizations with `threshold = "universal"` can keep almost nothing. Leave `threshold` and `threshold_scale` out to get the default `3 / sqrt(N)`.
- **`es` and `esmda` refuse `full`.** Use `approx` with them.
- **`gn_enrml` refuses `rlmmac`, `local_rlmmac` and `gmac`.** It runs at damping 0; use `approx`, `full`, `subspace`, `subspace2` or `margis`.
- **Localization with `gies`.** Use `local_rlmmac`; `local_analysis` and `adaptive_rows` are refused.
- **Do not put `localization` among the strategy options.** Use `[method.localization]`.
- **Two things called `rlmmac`.** `[method.strategy]` and `[method.damping]` with `name = "rlmmac"` have different options.
- **Types matter.** `block_sizes` is a list of integers such as `[10, 10, 5]`; `weight`, `sensitivities` and `scale_data_anomalies` are TOML booleans; `form` must be exactly `"subspace"` or `"direct"`; `taper_storage` must be one of `"auto"`, `"dense"`, `"packed"` or `"recompute"`.
- **Set only one of `state_scaling` and `state_scaling_file`.**

## What to read next

- [The update strategies' index](guide/plugins/update_strategies.md), one section per plugin, and [the reference](reference/plugins/update_strategies.md), every option with its default.
- [Methods](guide/plugins/methods.md), [localizations](guide/plugins/localizations.md) and [damping schemes](guide/plugins/damping_schemes.md).
- [GMAC](gmac.md), for `gmac`'s terms and constraints, and [CHOP](chop.md), which wraps `gies` with the `rlmmac` strategy.
