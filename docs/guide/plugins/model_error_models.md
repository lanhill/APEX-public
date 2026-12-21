---
audience: public
items:
  - cli:apex plugins
  - cli:apex report
  - cli:apex resume
  - cli:apex run
  - cli:apex stop
  - cli:apex summary
  - config:history_match:method
  - config:history_match:prior
  - config:history_match:validation
  - config:optimization_study:study
  - config:study:study
  - plugin:gmac_transforms:state
  - plugin:localizations:adaptive
  - plugin:localizations:adaptive_prior
  - plugin:methods:gies
  - plugin:model_error_models:kernel_rbf
  - plugin:model_error_models:pg_lstm
  - plugin:objectives:sch
  - plugin:priors:gaussian
  - plugin:simulators:eclipse
  - plugin:simulators:opm_flow
  - plugin:surrogate_designs:lhs
  - plugin:surrogate_designs:prior
  - plugin:surrogate_designs:run
---

# Model error models

## Goal

This page shows how to configure the two plugins of the `model_error_models` registry:

- `pg_lstm`: physics-guided LSTM well residual models, one per well.
- `kernel_rbf`: Gaussian-RBF kernel residual models, one per well or one per data type.

A residual is the correction that a model adds to the simulated data. By the end you will have a complete `[model_error]` section for either plugin, and you will know what each option controls. [MEC](../../mec.md) describes the method and the rest of the run configuration, including how to declare the state variable that holds the model parameters.

## Prerequisites

- A history schedule file for your model, which `schedule_file` points at. It holds one COMPDAT, WCONHIST and WCONINJH block per report step. A simulator whose wells come from its own input needs no schedule file; it needs `report_dates` instead.
- The report steps the well models act at, numbered from 1 in the order of the schedule's blocks. Each report step has a report time, which is also the time of an observation.
- The names of the producer and injector wells.
- The ISO date of each report step.
- A run configuration file (TOML) with the rest of the run setup described in [MEC](../../mec.md). This page covers the `[model_error]` section and the localization settings that go with it.

In this page, *the prior* means the initial ensemble that `[prior]` generates. The `gaussian` generator (a plugin of the `priors` registry) draws independent normals `N(mean, std^2)` for every entry, with the options `mean` (default `0.0`) and `std` (default `1.0`, positive).

To see every option of every plugin, run this from the APEX folder:

```bash
uv run apex plugins
```

Add `--json` for the full descriptions as JSON:

```bash
uv run apex plugins --json
```

## Steps for `pg_lstm`

1. **Add the section.** Create a `[model_error]` section with `name = "pg_lstm"`, and put its options in `[model_error.options]`.
2. **Set `report_steps`.** A list of integers: the 1-based report steps of the model's report times. Default `[]`, so list the steps you need.
3. **Point to the schedule.** `schedule_file` is the path to your history schedule. Default: unset. Leave it out only on a simulator whose wells come from its own input; then `report_dates` is required (step 11).
4. **List the wells.**
   - `producers`: producer well names. Default `[]`.
   - `injectors`: injector well names. Default `[]`.
5. **Choose the data types per well type (optional).**
   - `producer_data`: default `["WOPR", "WBHP", "WWCT"]`.
   - `injector_data`: default `["WBHP"]`.
6. **Tune the network and its state (optional).**
   - `hidden_size`: the LSTM hidden size, an integer. Default `20`, or `6` with `architecture = "shared"`.
   - `cell`: `"lstm"` (default, the PG-LSTM) or `"gru"`, a GRU of the same hidden size and the same output layers, meant as a baseline.
   - `state_variable`: the name of the state variable that holds the parameters of every well's network, producers first and then injectors, each in torch's layout. Default `"nn_params"`. The name must match the state variable declared in your run configuration, and its declared size must equal the total number of parameters of all the wells' networks. That number changes with `hidden_size`, `cell`, the data types of each well and the report steps, so when you change one of them, change the declared size too. [MEC](../../mec.md) shows how to declare the variable and its size.
7. **Decide how shut wells are treated (optional).** `shut_wells`, default `"zero"`:
   - `"zero"`: no residual while a well is shut. The exception is `WBHP`, which keeps its residual.
   - `"ignore"`: residuals at every report time, whether or not the well is shut.
8. **Set the phases (optional).** `phases` is a list of one or more of `oil`, `water` and `gas`. They set the dynamic features: each phase's density and saturation (without oil, its density and saturation are 0). Default `["oil", "water"]`.
9. **Give an initial schedule (optional).** A *deck* is the simulator's input case. `initial_schedule_file` is a path to schedule text read before `schedule_file`: the deck's own SCHEDULE keywords that come before the included history, for example a first COMPDAT. Keep the per-report-step blocks in `schedule_file`. Default: unset.
10. **Choose the inputs (optional).** By default the networks see the *physics inputs*: Peaceman well-index features at the blocks a well perforates. Each input feature occupies a *slot*. The static slots (block geometry and rock properties) have one value per well. The dynamic slots (such as each phase's density and saturation) have one value per report time. `inputs` accepts:
    - `"physics"` (default): the physics inputs, raw. This needs no statistics file.
    - `"standardized"`: the same features standardized per slot, `(x - mean) / std`, with the slot's mean and std from `inputs_statistics_file`. The value is 0 where the well's layout leaves a block unperforated (or it is inactive), and in a slot that is constant over the prior. The network then sees values of order 1 rather than raw units. Not with `gas` in `phases`.
    - `"noise"`: seeded Gaussian values of the physics inputs' size, identical for every member, so the residual depends on the parameters alone. A static slot gets one value per well and slot, a dynamic slot one per report time. Each slot's mean and std come from `inputs_statistics_file`.
    - `"shuffled"`: the physics inputs with the report times in a fixed seeded permutation per well.
    - `"time"`: a ramp in every slot, with that slot's physics mean and std over the report times.
    - `"own"`: the well's own simulated outputs (its `producer_data` or `injector_data` from the simulator's summary). It works only with a deck simulator such as `opm_flow` or `eclipse`. The outputs are standardized by the prior's statistics.

    `"noise"`, `"shuffled"`, `"time"` and `"own"` serve as controls for the method. `inputs_seed` (default `0`) is the seed of `"noise"` and `"shuffled"`.

    `"standardized"`, `"noise"`, `"time"` and `"own"` read `inputs_statistics_file`: an `.npz` with `<well>:mean` and `<well>:std` (each the physics inputs' size) and, for `"own"`, also `<well>:own_mean` and `<well>:own_std` (each the size of the well's outputs). The function `apex.services.model_error_inputs.write_input_statistics` writes this file format. Prepare it in this order:
    1. Run the prior once with the default `inputs = "physics"`, `save_inputs = true` and `report_dates` set (steps 11 and 13). This is an ordinary `apex run` of your configuration; `--max-steps` limits the number of analysis steps. The inputs are saved with the run's results, in the run directory.
    2. Write the statistics `.npz` from those saved inputs with `write_input_statistics`; [MEC](../../mec.md) describes this workflow.
    3. Set `inputs_statistics_file` to the `.npz` file, switch `inputs` to the value you want, and start that run.
11. **Give the report dates.** `report_dates` is a list of ISO date strings, one per report step, in order. Default `[]`. You must give it when you use `causal_mask` or `save_inputs`, or when you leave out `schedule_file`. Each run's own report dates are checked against it, so it must match them.
12. **Declare the causal structure (optional).** `causal_mask`, boolean, default `false`. Turn it on when the run uses the `adaptive_prior` localization and you want the localization to respect how the networks are built. It tells the localization that a well's LSTM acts on its own outputs at every report time, and that the output layer for report time `t` (each output's row and bias) acts on that output at `t` only. Parameters that cannot influence a datum then do not take part in its update. It needs `adaptive_prior`; listing `nn_params` in its `unlocalized` option gives the mask alone. See the example below.
13. **Save the inputs (optional).** `save_inputs`, boolean, default `false`. When `true`, the plugin also answers the inputs, named `MEC:X<j>:<well>` at each report date (`<j>` is the index of the feature among the well's inputs), and saves them with the residuals. This is how step 10's prior run produces what the statistics are computed from.
14. **Bound the corrections (optional).** `correction` has two values.
    - `"additive"` (default): the corrected value is `y = g + u (2 s - 1)`. Here `g` is the simulated value, `s` is the network's output, a number between 0 and 1, and `u` is the size of the bound. Since `2 s - 1` lies between -1 and 1, the correction can never move `y` further than `u` from `g`. As an illustration of the arithmetic only: with `g = 10`, `u = 2` and `s = 0.75`, `y = 10 + 2 (2 * 0.75 - 1) = 11`.
    - `"control_aware"`: the corrections are bounded by each producer's active control, read from the simulated BHP against its floor, and the stored residual is `y - g`. A history producer's liquid-rate target and BHP floor come from the schedule. It needs `schedule_file`, a deck simulator (`opm_flow` or `eclipse`) whose summary holds every producer's `WOPR`, `WWCT` and `WBHP`, producers' data among those, and injectors' data `WBHP` only. A member cannot switch control: where the simulated and true active controls differ, that model error is not corrected.

    You can leave all of these at their defaults for a first run.

No other options are accepted: unknown keys are rejected.

### Using `causal_mask` with `adaptive_prior`

`adaptive_prior` is a plugin of the `localizations` registry (an alias of `adaptive`): adaptive localization with the taper built once from the prior. It is set in `[method.localization]`. Listing the network-parameter variable in its `unlocalized` option updates that variable without localization, so only the mask applies. The sections that go together look like this (the rest of the run configuration, in [MEC](../../mec.md), is left out):

```toml
[method]
name = "gies"

[method.localization]
name = "adaptive_prior"

[method.localization.options]
unlocalized = ["nn_params"]

[model_error]
name = "pg_lstm"

[model_error.options]
schedule_file = "schedule.sch"
report_steps = [1, 2, 3]
report_dates = ["2020-01-01", "2020-02-01", "2020-03-01"]
producers = ["PROD1"]
causal_mask = true
```

The `unlocalized` entry matters because single weights correlate too weakly with the data for the threshold, which would otherwise switch almost all of them off.

The other `adaptive_prior` options that concern the network parameters:

- `frozen`: state variables that are never updated and keep their prior draw (their taper rows are 0), for example `nn_params`. The residual of the prior model then stays in every forecast, an identifiability control. A variable cannot be both `frozen` and `unlocalized`, and you cannot freeze every variable.
- `tapered_rows`: a parity option for replicating the Brugge runs of the method's reference implementation. Leave it unset otherwise.

The threshold options keep their defaults here. `threshold` is `"fixed"` by default (since 2026-12-16), which uses `cutoff` for every datum and cell; `cutoff` defaults to `3/sqrt(N)` for `N` members (0.3 at 100). Giving `threshold_scale` selects `threshold = "universal"` instead, whose threshold grows with a variable's size and can keep almost nothing with many cells and few members. The remaining options (`taper`, `taper_storage`, `block_rows`, `noise_rows`) only affect memory, time or the shape of the taper; leave them unset at first.

## Steps for `kernel_rbf`

`kernel_rbf` fits Gaussian-RBF kernel residual models: one per well, or one per data type. Select it with `name = "kernel_rbf"` in `[model_error]` and set its options in `[model_error.options]`.

The `inputs` option has three modes. The *well modes* are `inputs = "well_blocks"` (the default) and `inputs = "well_block_means"`; the other mode is `"state"`.

**Minimum for a first run in a well mode.** Set these five options and leave everything else at its default: `schedule_file`, `report_steps`, `report_dates`, `producers` and `injectors`. They work exactly as for `pg_lstm` (steps 2, 3, 4 and 11 above); `report_dates` is required in the well modes, because data are placed at their report time by these dates and each run's own dates are checked against them.

A few terms: a *centre* is a point in input space where a kernel bump sits (each model has `n_centres` of them); `c` is the vector of kernel coefficients, which the run estimates as part of the state; the *scales* are the widths of the bumps; an *anchor* is a starting estimate of `c` fitted from the data (step 6).

**Other options shared with `pg_lstm`.** These have the same meaning and defaults: `producer_data`, `injector_data`, `phases`, `initial_schedule_file` and `shut_wells` (`"zero"` or `"ignore"`). `state_variable` also exists, but names the state variable that holds the kernel parameters; its declared size must fit your models, as in step 6 above, and it changes with `n_centres`. The options specific to the LSTM, such as `hidden_size` and `cell`, are not part of `kernel_rbf`. `inputs` is a different option with its own values (step 1).

1. **Choose `inputs`.** Default `"well_blocks"`.
   - `"well_blocks"`: the feature vector of the well at the datum's report time, as `pg_lstm` builds it (the Peaceman well-index features of step 10 above). It covers every feature at every block the well perforates at any report time, with 0 where the block is not perforated then.
   - `"well_block_means"`: the same features averaged over the blocks open at that time, weighted by `block_weights`. It is also the locality fallback (step 7).
   - `"state"`: the simulator's per-datum input rows (analytic simulators), with one model per type in `datatypes`. Then also set `datatypes` (list of strings) and `input_size`, the width of the input rows (integer, default `0`).
2. **Describe the wells (well modes).** Set the five options named above, and `producer_data`, `injector_data` and `phases` if the defaults do not fit.
3. **Set the centres.** `n_centres` is the number of centres per model (default `200`). `centres` places them: `"lhs"` (default) or `"linspace"` (evenly spaced, one base input), over the pooled standardized range widened by 10 %. Or give `centres_file`, an `.npz` of each model's raw base coordinates, keyed by the well's name or the data type, instead of a placement.
4. **Choose extra inputs (optional).**
   - `time_input` (default `true`): in the well modes, append the normalized report index `(tau + 1) / n_steps`. Here `tau` is the 0-based index of the datum's report step and `n_steps` is the number of report steps, so the index runs up to 1 at the last step.
   - `lags` (integer, default `0`): append the features of that many previous report times (0 before the first).
   - `observed` and `simulated` (both default `false`): append the observed datum and the simulated value as inputs. For each output, the centre coordinates of these inputs are the average of that input over the `neighbours` ensemble-mean data points nearest to it. `observed` is refused when the run holds data out (`[validation]`), because the held-out data would be inputs of their own forecasts.
5. **Tune the kernel (optional).**
   - `neighbours`: `K` of the nearest-neighbour rule for the data coordinates. Default `10`.
   - `centre_rule`: `"knn"` (default) or `"above_and_smallest"` (one base input only: the `neighbours` nearest above and the `neighbours` smallest below).
   - `scales`: `"per_axis"` (default) or `"per_centre"` (one scale per centre).
   - `fix_beta` (default `false`): keep the scales at one shared draw, out of the state, so only `c` is estimated.
   - `standardize` (default `true`): standardize each input by the ensemble-mean inputs' mean and standard deviation.
   - `output_scale`: this sets `u`, the size of the correction. `"observed"` (default) takes `u = 0.9999` times the largest observed value, per well and type (or per type); `"none"` takes `u = 1`.
   - `correction`: `"additive"` (default, `r = u k`) or `"control_aware"`. `uv run apex plugins` lists its full description.
6. **Choose how the initial fit is made (optional).** The defaults are a sound starting point; change these only when you replicate a specific study.
   - `initial`: `"anchor"` (default) fits the initial `c` by the anchors; `"prior"` keeps the configured prior's draw of `c`.
   - `anchor`: where an anchor comes from. `"member"` (default) builds the anchor of ensemble member `j` from that member's own data, with regularization strength `anchor_b`. `"random"` builds it from the data of any member, with a randomly drawn regularization strength (at least `1e-3`).
   - `anchor_b`: a positive number, default `0.01`; the regularization strength of the `"member"` anchor.
   - `init_layout`: how the anchor's kernel pairs the scales with the centres. `"interleaved"` (default) pairs them in an interleaved order; `"consistent"` uses the same pairing as the forecast does.
7. **Set the locality fallback (optional).** Locality measures how strongly a well's kernel responds to one centre rather than to all of them: at the initialization, take the kernel values `K` of the well's model at its centres `i`, and compute the median of `max_i K / mean_i K`. If it is below `locality_threshold` (default `2.0`) and `fallback` is `true` (default), every well falls back to `"well_block_means"`. If you want to keep `"well_blocks"` regardless, set `fallback = false` or lower `locality_threshold`.
8. **Other options.** `block_weights` is `"kh"` (default, `sqrt(PERMX PERMY) DZ` per block) or `"equal"`. `mask` is a boolean, default `true`; leave it at the default.

`uv run apex plugins` lists the complete option set of `kernel_rbf`, including options not described here.

## Worked example

This configures `pg_lstm` for two producers and one injector, with the prior of the run. The size of `nn_params` is declared in the state section described in [MEC](../../mec.md); it must equal the total number of parameters of the three well networks, so recompute it whenever you change `hidden_size`, `cell`, the data types or the report steps.

```toml
[model_error]
name = "pg_lstm"

[model_error.options]
schedule_file = "schedule.sch"
report_steps = [1, 2, 3, 4, 5]
report_dates = ["2020-01-01", "2020-02-01", "2020-03-01", "2020-04-01", "2020-05-01"]
producers = ["PROD1", "PROD2"]
injectors = ["INJ1"]
producer_data = ["WOPR", "WBHP", "WWCT"]
injector_data = ["WBHP"]
hidden_size = 20
cell = "lstm"
inputs = "physics"
state_variable = "nn_params"
shut_wells = "zero"
phases = ["oil", "water"]
save_inputs = true

[prior]
ensemble_size = 100
generator = "gaussian"
```

Report step 1 is the first block of `schedule.sch` and falls on 2020-01-01, step 2 is the second block on 2020-02-01, and so on. The well names, dates, file name, ensemble size and report steps are placeholders; replace them with values from your own case.

The same wells with `kernel_rbf` and 100 centres per model (`state_variable` names the state variable that holds the kernel parameters, which you declare as described in [MEC](../../mec.md)):

```toml
[model_error]
name = "kernel_rbf"

[model_error.options]
schedule_file = "schedule.sch"
report_steps = [1, 2, 3, 4, 5]
report_dates = ["2020-01-01", "2020-02-01", "2020-03-01", "2020-04-01", "2020-05-01"]
producers = ["PROD1", "PROD2"]
injectors = ["INJ1"]
inputs = "well_blocks"
n_centres = 100
neighbours = 10
```

A shorter `pg_lstm` section that relies on the defaults:

```toml
[model_error]
name = "pg_lstm"

[model_error.options]
schedule_file = "schedule.sch"
report_steps = [1, 2, 3]
producers = ["PROD1"]
```

Put the section in your complete run configuration and start the run with `apex run`, giving the path of that file (below, `config.toml` stands for your own file; it is not one of the shipped examples). `--max-steps` stops after that many analysis steps, and `--no-progress` turns the progress display off. This stops after two analysis steps:

```bash
uv run apex run config.toml --max-steps 2
```

To check the run, print its data mismatch history and performance metrics with `apex report`, giving the directory of your run as `RUN_DIR`:

```bash
uv run apex report RUN_DIR
```

The other run commands also take the run directory:

- `apex stop` followed by the run directory asks a running run to stop at its next checkpoint.
- `apex resume` followed by the run directory continues a stopped or interrupted run from its last checkpoint. It also accepts `--max-steps` and `--no-progress`.
- `apex report` also takes `--plots`, which writes the figures (to `RUN_DIR/report` unless you give `--output`), `--no-plots` to turn them off, and `--font-size`, which sets their font size in points (default 12).
- `apex summary` followed by one or more run directories, or folders holding runs (it searches them), lists every metric at every step. `--output` writes the Markdown to a file (with the CSV next to it), and `--title` sets the report title.

## Pitfalls

- **Empty `report_steps`.** It defaults to an empty list, so list the report steps you want. `schedule_file` is needed too, unless your simulator takes its wells from its own input and you give `report_dates`.
- **Empty well lists.** `producers` and `injectors` both default to empty lists.
- **Wrong value for `shut_wells`, `cell`, `inputs`, `correction` or another choice option.** Only the values listed in the steps are valid.
- **Non-integer report steps.** `report_steps` takes 1-based integers, not dates or strings.
- **Missing or inconsistent `report_dates`.** `causal_mask` and `save_inputs` need it for `pg_lstm`, and `kernel_rbf` needs it in the well modes. Give one ISO date per report step, in order, matching each run's own dates.
- **`inputs` without statistics.** For `pg_lstm`, `"standardized"`, `"noise"`, `"time"` and `"own"` read `inputs_statistics_file`; produce it first, as in step 10. `"standardized"` also does not work with `gas` in `phases`.
- **`"own"` or `"control_aware"` without a deck simulator.** For `pg_lstm`, both need a deck simulator (`opm_flow` or `eclipse`) that reads the schedule.
- **`causal_mask` without `adaptive_prior`.** `causal_mask` needs that localization. If `nn_params` is not in its `unlocalized` list, the threshold may switch off nearly all network parameters.
- **Combining `frozen` with `unlocalized`.** The same variable cannot be in both lists, and you cannot freeze every variable.
- **`observed` with held-out data.** `kernel_rbf` refuses `observed = true` when the run holds data out with `[validation]`.
- **Phases that do not match your deck.** List the phases your deck really uses.
- **Typos in option names.** Unknown keys are rejected.
- **A `state_variable` or size that does not match.** The name must be the state variable your run configuration declares for the model parameters (`nn_params` for `pg_lstm`), with a size that fits your wells and the options that change the parameter count (`hidden_size` and `cell` for `pg_lstm`, `n_centres` for `kernel_rbf`).

## What to read next

- [MEC](../../mec.md), for the method and the rest of the configuration it needs, including the state variable and the per-step prior.
- The run configuration sections that interact with the settings here: `[method]` (`history_match:method`), `[prior]` (`history_match:prior`) and `[validation]` (`history_match:validation`). Studies that compare runs use `[study]` (`study:study`, and `optimization_study:study` for optimization).
- The other plugin pages in the guide's plugins section. Some plugins named around this page:
  - `gies` is a `methods` plugin (iterative smoother) used in the example above.
  - `state` is a `gmac_transforms` plugin with one option, `variables` (default: all state variables).
  - `adaptive` (and its alias `adaptive_prior`) is a `localizations` plugin.
  - `sch` is a test objective in the `objectives` registry: `f1 = x^2` and `f2 = (x - 2)^2` on `[-1000, 1000]`, with its front for `x` in [0, 2]. It takes no options.
  - `lhs`, `prior` and `run` are plugins of the `surrogate_designs` registry: `lhs` is a Latin hypercube, `prior` draws from the case's prior generators, `run` reuses the forecasts a history-matching run already holds. None of the three takes options.
  - `opm_flow` and `eclipse` are the `simulators` plugins that the deck-based options above refer to.
- `uv run apex plugins`, for the full list of options and defaults of every plugin.
