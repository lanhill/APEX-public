---
audience: public
items:
  - cli:apex plugins
  - cli:apex predict
  - cli:apex report
  - cli:apex resume
  - cli:apex run
  - cli:apex schema
  - cli:apex stop
  - config:history_match:method
  - config:history_match:prior
  - plugin:damping_schemes:lm
  - plugin:damping_schemes:rlmmac
  - plugin:methods:chop
  - plugin:methods:es
  - plugin:methods:esmda
  - plugin:methods:gies
  - plugin:methods:gn_enrml
  - plugin:methods:lm_enrml
  - plugin:methods:multilevel_esmda
  - plugin:surrogate_designs:prior
  - plugin:surrogate_designs:run
  - plugin:update_strategies:adaptive_rows
  - plugin:update_strategies:hybrid
  - plugin:update_strategies:local_analysis
  - plugin:update_strategies:local_rlmmac
  - plugin:update_strategies:margis
  - plugin:update_strategies:rlmmac
  - plugin:update_strategies:subspace
  - plugin:update_strategies:subspace2
---

# Methods

This page covers the plugins in the `methods` registry: `chop`, `es`, `esmda`, `gies`, `gn_enrml`, `lm_enrml` and `multilevel_esmda`. Each one is a history-matching method: an algorithm that adjusts an ensemble of model parameters until the model output matches your observed data. You choose one in the `[method]` section (`history_match:method`) of your TOML run configuration.

## Goal

By the end of this lesson you will be able to:

- list the method plugins and their options with `apex plugins`,
- choose a method and know which options it accepts and where to set them,
- start, stop, resume and report on a run with `apex run`, `apex stop`, `apex resume` and `apex report`.

## Prerequisites

- A complete APEX run configuration file in TOML. The data, model and other sections are described on other pages. This page covers `[method]`.
- APEX installed as described in the README. Type every command from the APEX folder as `uv run apex ...`.

## Some words used on this page

- **Data mismatch**: how far the simulated data are from the observed data. The *mean data mismatch* is its average over the ensemble members. Lower is a better fit.
- **N**: the number of ensemble members.
- **Data anomalies**: each member's simulated data minus the ensemble mean. The update uses them to see how the data vary across the ensemble.
- **Analysis step**: one update of the ensemble. `es` makes one step. `esmda` makes one step per inflation factor. An iterative method (`gies`, `gn_enrml`, `lm_enrml`) makes up to `max_iterations` iterations.
- **Trial**: in an iterative method, a candidate update of the ensemble, which is judged by its data mismatch. An improving trial (the mean data mismatch falls) is *accepted* and becomes the new starting point. A worse trial is *rejected*: the method keeps the last accepted ensemble and tries again, more cautiously. In `gies`, every trial counts as an iteration unless you set `max_trials_per_iteration`.
- **Update strategy**: the formula that turns the data mismatch into an update of the ensemble. You set it in `[method.strategy]`, by name (`strategy = "rlmmac"`) or with options. It is optional. The strategies are plugins of the `update_strategies` registry. See [Update strategies](update_strategies.md).
- **Localization**: a way to limit each datum's influence to the parameters that are plausibly related to it. You set it in `[method.localization]`. If you leave it out, no localization is used, except by the local-analysis strategies (`local_analysis`, `local_rlmmac`, `adaptive_rows`), which select data by prior correlation.
- **Taper**: the weight, between 0 and 1, that a localization gives a datum for a parameter. It falls towards 0 as the two are judged less related.
- **Damping**: a number that limits the size of an iterative method's steps. A larger damping gives a smaller, more cautious step. It is raised after a rejected trial. You choose a damping scheme in `[method.damping]`: `rlmmac` (the default for `gies`) or `lm` (the default for `lm_enrml`). Damping schemes apply to `gies` and `lm_enrml`.
- **Energy**: an option of several strategies. It is the fraction, in `(0, 1]`, of the sum of the singular values that the update keeps. A higher `energy` keeps more directions of the data anomalies; a lower one discards the weakest.
- **Checkpoint**: the state a run saves as it goes. `apex resume` continues from the last one, and `apex stop` takes effect at the next one.

## Steps

1. Run `uv run apex plugins` to list every plugin with its options. Add `--json` for the full descriptions as JSON.
2. Pick a method with the guide below.
3. In the `[method]` section of your configuration, set `name` to the plugin you chose.
4. Put the plugin's own options in `[method.options]`, and only those. Unknown options are rejected.
5. Set the settings that belong to `[method]` itself directly under `[method]`: `strategy`, `localization`, `damping`, `schedule` and `max_iterations` (default 10, at least 1). See "Damping and schedule" below.
6. Start the run with `uv run apex run config.toml`. Add `--max-steps N` to stop after N analysis steps; you can continue later with `apex resume`.

To see everything a configuration file accepts, run `uv run apex schema`. The `apex schema` argument is one of `history_match` (the default), `prediction`, `study`, `optimization`, `optimization_study` or `service`.

### Which method to choose

- **One update with all the data**: `es`. The simplest and cheapest, with no options. A good first run to check that your configuration works.
- **A fixed number of updates**: `esmda`. You decide the steps by listing inflation factors in `inflation`. Each step is gentler than a single update with all the data.
- **Iterating until the mismatch stops improving**: `gies`, `lm_enrml` or `gn_enrml`. `gies` and `lm_enrml` use damping; `gn_enrml` scales its Gauss-Newton steps by a step length. These stop on convergence, on repeated rejections or at `max_iterations`.
- **Localization length scales estimated for you**: `chop`, which wraps `gies` by default.
- **An ensemble split over models of different accuracy and cost**: `multilevel_esmda`.

If you are unsure, start with `es` or `esmda` and move to an iterative method when you need one.

### The seven methods

| Plugin | What it does | Options |
|---|---|---|
| `chop` | CHOP (continuous hyper-parameter optimization): wraps `gies` (the default) or another inner method and estimates hyper-parameters of its update, such as localization length scales, per member during the history match (X. Luo, W. C. Cruz, X.-L. Zhang and H. Xiao (2023). Hyper-parameter optimization for improving the performance of localization in an iterative ensemble smoother. *Geoenergy Science and Engineering* 231, 212404. [doi:10.1016/j.geoen.2023.212404](https://doi.org/10.1016/j.geoen.2023.212404)). | `inner`, `components`, `hyper_localization`, `max_batch_mb` |
| `es` | Ensemble smoother: a single update using all the data at once (ES-MDA's single step at `alpha = 1`). | none |
| `esmda` | ES-MDA (ensemble smoother with multiple data assimilation): several updates with a fixed schedule of covariance inflation factors `alpha_i`. | `inflation` (required) |
| `gies` | GIES, an iterative smoother (X. Luo (2021). Novel iterative ensemble smoothers derived from a class of generalized cost functions. *Computational Geosciences* 25(3), 1159–1189. [doi:10.1007/s10596-021-10046-1](https://doi.org/10.1007/s10596-021-10046-1)). It keeps the same perturbed observations in every iteration and applies damped strategy updates. | `max_trials_per_iteration` |
| `gn_enrml` | GN-EnRML: an iterative smoother with Gauss-Newton steps scaled by a step length. | `max_inner_iterations` |
| `lm_enrml` | LM-EnRML: an iterative smoother with Levenberg-Marquardt damping of its steps. | `max_inner_iterations` |
| `multilevel_esmda` | ES-MDA's schedule on an ensemble split over several fidelity levels (versions of the model of differing accuracy and cost). | `inflation` (required), `levels` (required) |

### Options

| Plugin | Option | Type | Default | Required |
|---|---|---|---|---|
| `chop` | `inner` | string | `gies` | no |
| `chop` | `components` | array of objects | `[{ name = "length_scale", mode = "data" }]` | no |
| `chop` | `hyper_localization` | string or object | `same` | no |
| `chop` | `max_batch_mb` | number | 256.0 | no |
| `esmda` | `inflation` | array of numbers | none | yes |
| `gies` | `max_trials_per_iteration` | integer or null | null | no |
| `gn_enrml` | `max_inner_iterations` | integer | 10 | no |
| `lm_enrml` | `max_inner_iterations` | integer | 10 | no |
| `multilevel_esmda` | `inflation` | array of numbers | none | yes |
| `multilevel_esmda` | `levels` | array of objects | none | yes |

TOML has no null value. To get the default for `max_trials_per_iteration`, leave the key out.

`max_trials_per_iteration` lets `gies` retry a rejected trial within the same iteration, from the same accepted ensemble with increased damping, up to that many trials. An accepted trial ends the iteration.

#### The `inflation` list

`inflation` (for `esmda` and `multilevel_esmda`) holds the factors `alpha_i`, one per analysis step. The length of the list is the number of steps. Choose factors whose reciprocals 1/`alpha_i` sum to 1. `multilevel_esmda` requires this. Follow the same rule for `esmda`: it is the standard ES-MDA condition, under which the steps together count the data once. A simple way to satisfy it is to take n equal factors of value n:

- `[2.0, 2.0]`: 1/2 + 1/2 = 1, so two steps.
- `[4.0, 4.0, 4.0, 4.0]`: four times 1/4 = 1, so four steps.

#### The `chop` options

- `inner` is the name of the wrapped method (default `gies`).
- `components` lists what CHOP estimates, each entry a table with a `name` and a `mode`, from the `chop_components` registry. The default is the paper's: one length scale per datum. A length scale controls how quickly the taper falls off.
- `hyper_localization` says how the hyper-parameter update is localized: `"same"` (each component's own taper, the default), `"none"`, or the name of a registered localization (or `{ name = ..., options }`).
- `max_batch_mb` is the memory, in megabytes, for one block of the per-member tapers while the update is computed (default 256). Lower it if that computation needs more memory than you have.

#### Which strategy works with which method

- `rlmmac` works with `gies`, `lm_enrml` and `chop`. APEX rejects it for `es`, `esmda`, `gn_enrml` and `multilevel_esmda`.
- `chop` needs the `rlmmac` strategy.
- `local_rlmmac` works with `gies` and `lm_enrml`.
- `local_analysis` and `adaptive_rows` run with `es`, `esmda`, `lm_enrml` and `gn_enrml`. For local analysis with `gies`, use `local_rlmmac`.
- `subspace`, `subspace2` and `margis` run with `gies`, `lm_enrml` and `gn_enrml`, not with `es` or `esmda`.
- `hybrid` works with `multilevel_esmda` only, and it is that method's only strategy: leave out `[method.strategy]`, or name `hybrid`.

#### Some strategy options

The `rlmmac` strategy has two options:

- `energy` (default 0.95).
- `scale_data_anomalies` (default true). When true, the data anomalies are scaled by 1/sqrt(N - 1), in the same way as the parameter anomalies. Keep it true. Setting it to false leaves them unscaled, which is only useful for reproducing runs made by a code that omits this scaling. Each step is then 1/sqrt(N - 1) times the size of the default step at the same damping, APEX logs a warning, and the update does not follow the theory.

The `hybrid` strategy has one option, `energy` (default 0.98), applied per level.

The `adaptive_rows` strategy has these options:

- `energy` (0.98).
- `threshold`: the correlation threshold. If you leave it out, it is `3 / sqrt(N)`, which needs at least 10 members to start.
- `max_batch_mb` (256.0).

It also has `block_sizes`, the sizes of the state variables. APEX sets this from the state layout, so leave it out.

#### Damping and schedule

Both go directly under `[method]`, and both configure how an iterative method is damped:

- `damping` names a damping scheme (`rlmmac` or `lm`), with its options. It applies to `gies` and `lm_enrml`.
- `schedule` is a table of options for the method's default scheme. It is used when you give no `damping`: the `rlmmac` scheme for `gies`, the `lm` scheme for `lm_enrml`.

Use one or the other. If you name a scheme with `damping`, put its settings in `[method.damping.options]`. `gn_enrml` also accepts `schedule`, but the damping schemes below do not apply to it. The defaults are fine for a first run. Defaults are in parentheses below.

The `rlmmac` scheme:

- `initial` (1): the damping of the first analysis; positive.
- `factor` (2): multiply the damping by this after a rejected trial; greater than 1.
- `minimum` (unset, no floor): the damping is not reduced once it is at or below this.
- `reduction` (0.9): multiply the damping by this after an accepted trial, in `(0, 1]`; unset divides by `factor` instead.
- `data_mismatch_tolerance` (0.01): the run has converged when an improving trial changes the mean data mismatch by a relative amount below this.
- `converge_on_rejection` (false): also stop on a worse trial within the tolerance; otherwise it is rejected and the damping raised.
- `max_stalled_rejections` (3): stop after this many consecutive rejected trials within the tolerance.
- `confirm_convergence` (false): when false, the first small improvement stops the run. Set true for a run that seems to stop too early.

The `lm` scheme, whose damping is called `lambda`:

- `initial` (100, or `"auto"`): the `lambda` of the first analysis; `"auto"` means half the prior's mean data mismatch per datum.
- `factor` (5): divide `lambda` by this after an accepted trial whose data mismatch spread also fell, and multiply by it after a rejected one.
- `minimum` (0.01): `lambda` is not reduced once it is at or below this.
- `maximum` (1e10): stop once a trial's `lambda` reaches this.
- `data_mismatch_tolerance`, `converge_on_rejection` and `max_stalled_rejections`: as for `rlmmac` (0.01, false, 3).
- `confirm_convergence` (true): a small improvement stops the run only when `lambda` is at its `minimum` or the previous accepted trial was small too.

For example, `lm_enrml` with the `lm` scheme, starting at an automatic damping:

```toml
[method]
name = "lm_enrml"
max_iterations = 15

[method.damping]
name = "lm"

[method.damping.options]
initial = "auto"
factor = 5.0
```

And `gies` with options for its default scheme given through `schedule`:

```toml
[method]
name = "gies"

[method.schedule]
initial = 1.0
factor = 2.0
```

#### Two limits on rejected trials

The two settings count different things:

| Setting | Where it goes | Which rejections it counts |
|---|---|---|
| `max_inner_iterations` (10) | `[method.options]` of `gn_enrml` or `lm_enrml` | Rejected trials in a row, however much worse they are. |
| `max_stalled_rejections` (3) | the damping scheme's options | Consecutive rejected trials that are within `data_mismatch_tolerance`, that is, the mismatch barely changed. |

For example, take `lm_enrml` with its defaults:

- Three rejected trials in a row, each changing the mean data mismatch by less than 1%, stop the run through `max_stalled_rejections`.
- Ten rejected trials in a row that are clearly worse stop it through `max_inner_iterations`.

The `lm` scheme's `maximum` can also stop a run. From `initial = 100`, `lambda` reaches it only after 12 rejections in a row, so with the default `max_inner_iterations` of 10 that limit comes first.

#### The levels of `multilevel_esmda`

`levels` is a list of tables, one per fidelity level, **coarsest first**. Each level holds consecutive members of the ensemble:

| Key | Required | Meaning |
|---|---|---|
| `members` | yes | The level's number of members, at least 2. The levels' members must add up to `ensemble_size` in `[prior]` (`history_match:prior`). |
| `weight` | yes | The level's weight in the hybrid gain, non-negative. APEX normalises the weights to sum 1. |
| `upscale` | no | How the level's simulator makes its grid coarser (`method`, `dim`, `max_trunc`, and more). |
| `deck_template_file` | no | A deck template of the level's own (a coarse model). |
| `forward_file` | no | The linear simulator's G of the level, an `.npz` file. |
| `matrix` | no | The linear simulator's G, inline. |

A level with no simulator key runs the fine model. The *hybrid gain* is the single gain used to update the whole ensemble, built from the anomalies (deviations from the mean) of every level; the weights say how much each level counts.

```toml
[prior]
ensemble_size = 100

[method]
name = "multilevel_esmda"

[method.options]
inflation = [4.0, 4.0, 4.0, 4.0]
levels = [
  { members = 70, weight = 0.3, deck_template_file = "coarse.mako" },
  { members = 30, weight = 0.7 },
]
```

This fragment shows only the settings that concern the levels; your `[prior]` section also needs its generator. The members add up to 70 + 30 = 100. Members 0–69 run the coarse deck and members 70–99 the fine one.

### Items APEX supplies

APEX hands each method some items from the rest of your configuration. Never put them in `[method.options]`:

- `lower_bounds`, `strategy` and `upper_bounds`: supplied to `es`, `esmda`, `gies`, `gn_enrml`, `lm_enrml` and `multilevel_esmda`. You choose the strategy in `[method.strategy]`.
- `inner_method` and `block_sizes`: supplied to `chop`. You choose the inner method with the `inner` option.
- `max_iterations` and `schedule`: supplied to `gies`, `gn_enrml` and `lm_enrml`. You set them directly under `[method]`.

## Worked example

This example uses `esmda` with two steps. It is a fragment: your `config.toml` must also contain the other required sections (data, model and so on).

```toml
[method]
name = "esmda"

[method.options]
inflation = [2.0, 2.0]
```

A run lives in its own run directory, set by the `[run]` section of your configuration (its `name` or `output_dir`). The commands below use `runs/esmda_demo`. Set `output_dir` to that path, or replace it with your own run directory.

Start the run, stopping after one analysis step:

```bash
uv run apex run config.toml --max-steps 1
```

Progress goes to standard error: bars on a terminal, timestamped lines otherwise. Add `--no-progress` to hide it (`--progress` is the default).

The run has now stopped with one step left. Print what it has so far:

```bash
uv run apex report runs/esmda_demo
```

The command prints the data mismatch history and performance metrics. You have succeeded if the history includes the first analysis step and no second one. Then continue from the last checkpoint:

```bash
uv run apex resume runs/esmda_demo
```

`apex resume` accepts the same `--max-steps` and `--progress`/`--no-progress` flags. When it finishes, run `apex report` again: the history now includes the second step as well.

To stop a run that is still going, open a second terminal in the APEX folder and type:

```bash
uv run apex stop runs/esmda_demo
```

The run stops at its next checkpoint, and `apex resume` continues it later.

To write figures (PNG and PDF) along with the printed report, add `--plots` (the default is `--no-plots`):

```bash
uv run apex report runs/esmda_demo --plots
```

Figures go to `runs/esmda_demo/report` unless you pass `--output`. `--font-size` sets the font size in points (default 12). `apex report` also accepts the directory of a prediction or an optimization.

### Example: CHOP

GIES with its localization length scales estimated by CHOP, one per datum (`mode = "data"`). `max_iterations` and `strategy` sit directly under `[method]`; the rest are options of `chop`. Here the `rlmmac` strategy keeps `energy = 0.99` of the singular-value sum (default 0.95):

```toml
[method]
name = "chop"
max_iterations = 20
strategy = { name = "rlmmac", options = { energy = 0.99 } }

[method.options]
inner = "gies"
components = [{ name = "length_scale", mode = "data" }]
```

## Pitfalls

- Leaving out `inflation` (for `esmda` and `multilevel_esmda`) or `levels` (for `multilevel_esmda`). They are required.
- Giving `inflation` as a single number. It must be an array of numbers.
- Giving `levels` with members that do not add up to `ensemble_size` in `[prior]`.
- Setting `lower_bounds`, `strategy`, `upper_bounds`, `max_iterations` or `schedule` in `[method.options]`. Unknown options are rejected.
- Setting any option on `es`. It accepts none.
- Setting `max_inner_iterations` on a method other than `gn_enrml` and `lm_enrml`.
- Looking for a null in TOML. Omit the key instead.
- Choosing a strategy that the method rejects. Check "Which strategy works with which method".
- Picking a method name from another registry. `uv run apex plugins` also lists `prior` and `run` under `surrogate_designs`. They are not methods, and they are not the `[prior]` and `[run]` configuration sections. `prior` draws samples from the case's prior generators, so fields keep their geostatistics. `run` reuses the forecasts a history-matching run already holds, with no new simulator runs.

## What to read next

- [Update strategies](update_strategies.md), for every strategy and its options.
- `uv run apex plugins --json`, for the full description of each method, including the keys a `multilevel_esmda` level accepts.
- `uv run apex schema`, for what the `[method]` section accepts.
- `apex predict`, to forecast the ensembles of a history-matching run beyond history. It takes a prediction configuration (TOML): `uv run apex predict prediction.toml`.
