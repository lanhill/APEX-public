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
  - plugin:gmac_transforms:state
  - plugin:localizations:adaptive
  - plugin:localizations:adaptive_prior
  - plugin:model_error_models:kernel_rbf
  - plugin:model_error_models:pg_lstm
  - plugin:objectives:sch
  - plugin:surrogate_designs:lhs
  - plugin:surrogate_designs:prior
  - plugin:surrogate_designs:run
---

# Model error models

## Goal

This page shows how to configure the two plugins of the `model_error_models` registry that this guide covers:

- `pg_lstm`: physics-guided LSTM well residual models, one per well.
- `kernel_rbf`: Gaussian-RBF kernel residual models, one per well or one per data type.

A residual is the correction that a model adds to the simulated data. By the end you will have a complete `[model_error]` section for either plugin, and you will know what each option controls. [MEC](../../mec.md) describes the method and the rest of the run configuration, including the state variable that holds the network parameters.

`kernel_rbf` takes its well settings "as `pg_lstm`'s", so read the `pg_lstm` steps first.

## Prerequisites

- A history schedule file for your model, which `schedule_file` points at. It holds one COMPDAT, WCONHIST and WCONINJH block per report step. A simulator whose wells come from its own input needs no schedule file; it needs `report_dates` instead.
- The report steps the well models act at. They are numbered from 1, in the order of the schedule's blocks. Each report step has a report time, which is also the time of an observation.
- The names of the producer and injector wells.
- The ISO date of each report step.
- A run configuration file (TOML) with the rest of the run setup described in [MEC](../../mec.md). This page covers the `[model_error]` section and the localization settings that go with it.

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
2. **Set `report_steps`.** A list of integers: the 1-based report steps of the network's report times. Default `[]`, so list the steps you need.
3. **Point to the schedule.** `schedule_file` is the path to your history schedule. Default: unset. Leave it out only on a simulator whose wells come from its own input; then `report_dates` is required (step 11).
4. **List the wells.**
   - `producers`: producer well names. Default `[]`.
   - `injectors`: injector well names. Default `[]`.
5. **Choose the data types per well type (optional).**
   - `producer_data`: default `["WOPR", "WBHP", "WWCT"]`.
   - `injector_data`: default `["WBHP"]`.
6. **Tune the network and its state (optional).**
   - `hidden_size`: the LSTM hidden size, an integer. Default `20`.
   - `cell`: `"lstm"` (default, the PG-LSTM) or `"gru"`, a GRU of the same hidden size and the same output layers, meant as a baseline.
   - `state_variable`: the name of the state variable that holds the parameters of every well's network, producers first and then injectors, each in torch's layout. Default `"nn_params"`. The name must match the state variable declared in your run configuration, and the declared size is the sum, over all wells, of one network's parameter count. That count changes with `hidden_size`, `cell`, the data types of each well and the report steps, so when you change one of them, change the declared size too. [MEC](../../mec.md) shows how to declare the variable.
7. **Decide how shut wells are treated (optional).** `shut_wells`, default `"zero"`:
   - `"zero"`: no residual while a well is shut (`WBHP` excepted).
   - `"ignore"`: residuals at every report time.
8. **Set the phases (optional).** `phases` is a list of one or more of `oil`, `water` and `gas`. They set the dynamic features: each phase's density and saturation (without oil, its density and saturation are 0). Default `["oil", "water"]`.
9. **Give an initial schedule (optional).** A *deck* is the simulator's input case. `initial_schedule_file` is a path to schedule text read before `schedule_file`: the deck's own SCHEDULE keywords that come before the included history, for example a first COMPDAT. Keep the per-report-step blocks in `schedule_file`. Default: unset.
10. **Choose the networks' inputs (optional).** By default the networks see the *physics inputs*: the Peaceman features at the blocks a well perforates. Each input feature is a *slot*. Static slots (`DX` ... `PORO`) have one value per well; dynamic slots have one value per report time. `inputs` accepts:
    - `"physics"` (default): the physics inputs, raw. This needs no statistics file.
    - `"standardized"`: the same features standardized per slot, `(x - mean) / std`, with the slot's mean and std from `inputs_statistics_file`. The value is 0 where the well's layout leaves a block unperforated (or it is inactive) and in a slot that is constant over the prior. The network then sees values of order 1 rather than raw units. Not with `gas` in `phases`.
    - `"noise"`: seeded Gaussian values of the physics inputs' size, identical for every member, so the residual depends on the parameters alone. A static slot gets one value per well and slot, a dynamic slot one per report time. Each slot's mean and std come from `inputs_statistics_file`.
    - `"shuffled"`: the physics inputs with the report times in a fixed seeded permutation per well.
    - `"time"`: a ramp in every slot, with that slot's physics mean and std over the report times.
    - `"own"`: the well's own simulated outputs (its `producer_data` or `injector_data` from the simulator's summary output). It works only for a run on a deck. The outputs are standardized by the prior's statistics.

    `"noise"`, `"shuffled"`, `"time"` and `"own"` serve as controls for the method. `inputs_seed` (default `0`) is the seed of `"noise"` and `"shuffled"`.

    `"standardized"`, `"noise"`, `"time"` and `"own"` read `inputs_statistics_file`: an `.npz` with `<well>:mean` and `<well>:std` (each the physics inputs' size) and, for `"own"`, also `<well>:own_mean` and `<well>:own_std`. Prepare it in this order:
    1. Run the prior once with the default `inputs = "physics"`, `save_inputs = true` and `report_dates` set (steps 11 and 13), using `uv run apex run config.toml`. The inputs are saved with the run's results.
    2. Write the statistics from the saved inputs with `apex.services.model_error_inputs.write_input_statistics` (see [MEC](../../mec.md) for the workflow).
    3. Set `inputs_statistics_file` to the `.npz` file, switch `inputs` to the value you want, and start that run.
11. **Give the report dates.** `report_dates` is a list of ISO date strings, one per report step, in order. Default `[]`. You must give it when you use `causal_mask` or `save_inputs`, or when you leave out `schedule_file`. Each run's own report dates are checked against it, so it must match them.
12. **Declare the causal structure (optional).** `causal_mask`, boolean, default `false`. When `true`, it tells the run's localization how the networks are built: a well's LSTM acts on its own outputs at every report time, and the output layer for report time `t` (each output's row and bias) acts on that output at `t` only. It needs the `adaptive_prior` localization.
13. **Save the inputs (optional).** `save_inputs`, boolean, default `false`. When `true`, the plugin also answers the inputs, named `MEC:X<j>:<well>` at each report date (`<j>` is the feature index among the well's inputs), and saves them with the residuals. This is how step 10's prior run produces what the statistics are computed from.

No other options are accepted: unknown keys are rejected.

### Using `causal_mask` with `adaptive_prior`

`adaptive_prior` is a plugin of the `localizations` registry (an alias of `adaptive`): adaptive localization with the taper built once from the prior. It is set in `[method.localization]`. Listing the network-parameter variable in its `unlocalized` option updates that variable without localization, so only the mask applies:

```toml
[method.localization]
name = "adaptive_prior"

[method.localization.options]
unlocalized = ["nn_params"]
```

This matters because single network weights correlate too weakly with the data for the adaptive threshold, which would otherwise switch almost all of them off.

Two more `adaptive_prior` options concern the network parameters:

- `frozen`: state variables that are never updated and keep their prior draw (their taper rows are 0), for example `nn_params`. The residual of the prior network then stays in every forecast, an identifiability control. A variable cannot be both `frozen` and `unlocalized`, and you cannot freeze every variable.
- `tapered_rows`: a parity option for replicating the Brugge runs of the method's reference implementation. Leave it unset otherwise.

Leave the other options (`threshold_scale`, `taper`, `threshold`, `cutoff`, `taper_storage`, `block_rows`) unset; their defaults are what you want here.

## Steps for `kernel_rbf`

`kernel_rbf` fits Gaussian-RBF kernel residual models: one per well, or one per data type. Select it with `name = "kernel_rbf"` in `[model_error]` and set its options in `[model_error.options]`.

A few terms: a *centre* is a point in input space where a kernel bump sits (each model has `n_centres` of them); `c` is the vector of kernel coefficients, which the run estimates as part of the state; the *scales* are the widths of the bumps; an *anchor* is a data-based starting point for `c`. For a first run you only need the well options of step 2; leave everything else at its default.

1. **Choose `inputs`.** Default `"well_blocks"`.
   - `"well_blocks"`: `pg_lstm`'s feature vector of the well at the datum's report time. It covers every block the well perforates at any report time, with 0 where it is not perforated then.
   - `"well_block_means"`: the features averaged over the blocks open at that time, weighted by `block_weights`. It is also the locality fallback (step 7).
   - `"state"`: the simulator's per-datum input rows (analytic simulators), with one model per type in `datatypes`. Then also set `datatypes` (list of strings) and `input_size`, the width of the input rows (integer, default `0`).
2. **Describe the wells (well modes).** `schedule_file`, `report_steps`, `producers`, `injectors`, `producer_data`, `injector_data`, `phases` and `initial_schedule_file` work as for `pg_lstm`, with the same defaults. `report_dates` is required in the well modes: data are placed at their report time by these dates, and each run's own dates are checked against them.
3. **Set the centres.** `n_centres` is the number of centres per model (default `200`). `centres` places them: `"lhs"` (default) or `"linspace"` (evenly spaced, one base input), over the pooled standardized range widened by 10 %. Or give `centres_file`, an `.npz` of each model's raw base coordinates, keyed by the well's name or the data type, instead of a placement.
4. **Choose extra inputs (optional).**
   - `time_input` (default `true`): append the normalized report index `(tau + 1) / n_steps` (well modes).
   - `lags` (integer, default `0`): append the features of that many previous report times.
   - `observed` and `simulated` (both default `false`): append the observed datum and the simulated value as inputs. Their centre coordinates are the mean over the `neighbours` nearest ensemble-mean data. `observed` is refused when the run holds data out (`[validation]`), because the held-out data would be inputs of their own forecasts.
5. **Tune the kernel (optional).**
   - `neighbours`: `K` of the nearest-neighbour rule for the data coordinates. Default `10`.
   - `centre_rule`: `"knn"` (default) or `"above_and_smallest"` (one base input only).
   - `scales`: `"per_axis"` (default) or `"per_centre"`.
   - `fix_beta` (default `false`): keep the scales at one shared draw, out of the state, so only `c` is estimated.
   - `standardize` (default `true`): standardize each input by the ensemble-mean inputs' mean and standard deviation.
   - `output_scale`: `"observed"` (default) or `"none"` (`u = 1`).
6. **Choose how the initial fit is made (optional).**
   - `initial`: `"anchor"` (default) fits the initial `c` (`c0`) by the anchors; `"prior"` keeps the configured prior's draw of `c`.
   - `anchor`: `"member"` (default, an anchor from member `j`'s own data, with `alpha = anchor_b`) or `"random"` (an anchor from any member).
   - `anchor_b`: a positive number, default `0.01`.
   - `init_layout`: `"interleaved"` (default) or `"consistent"`.
7. **Set the locality fallback (optional).** Locality measures how strongly a well's kernel responds to one centre rather than all of them: the well's median `max_i K / mean_i K` at the initialization. If it is below `locality_threshold` (default `2.0`) and `fallback` is `true` (default), every well falls back to `"well_block_means"`.
8. **Other options.** `block_weights` is `"kh"` (default) or `"equal"`. `shut_wells` is `"zero"` (default) or `"ignore"`. `mask` defaults to `true`.

`uv run apex plugins` lists the complete option set of `kernel_rbf`, including options not described here.

## Worked example

This configures `pg_lstm` for two producers and one injector. It also shows the prior of the run, where the `nn_params` variable gets its generator. The size of `nn_params` is declared in the state section described in [MEC](../../mec.md); it must equal the total parameter count of the three well networks.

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

The same wells with `kernel_rbf` and 100 centres per model:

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

Put the section in your run configuration and start the run. `--max-steps` stops after that many analysis steps, and `--no-progress` turns the progress display off. This stops after two analysis steps:

```bash
uv run apex run config.toml --max-steps 2
```

The other run commands take the run directory, the directory holding the files of the run that `apex run` started:

- `apex stop` followed by the run directory asks a running run to stop at its next checkpoint.
- `apex resume` followed by the run directory continues a stopped or interrupted run from its last checkpoint. It also accepts `--max-steps` and `--no-progress`.
- `apex report` followed by the run directory prints the data mismatch history and the performance metrics. `--plots` also writes the figures (to `RUN_DIR/report` unless you give `--output`), and `--font-size` sets their font size in points (default 12).
- `apex summary` followed by one or more run directories, or folders holding runs (it searches them), lists every metric at every step. `--output` writes the Markdown to a file (with the CSV next to it), and `--title` sets the report title.

## Pitfalls

- **Empty `report_steps`.** It defaults to an empty list, so list the report steps you want. `schedule_file` is needed too, unless your simulator takes its wells from its own input and you give `report_dates`.
- **Empty well lists.** `producers` and `injectors` both default to empty lists.
- **Wrong value for `shut_wells`, `cell`, `inputs` or another choice option.** Only the values listed in the steps are valid.
- **Non-integer report steps.** `report_steps` takes 1-based integers, not dates or strings.
- **Missing or inconsistent `report_dates`.** `causal_mask` and `save_inputs` need it for `pg_lstm`, and `kernel_rbf` needs it in the well modes. Give one ISO date per report step, in order, matching each run's own dates.
- **`inputs` without statistics.** For `pg_lstm`, `"standardized"`, `"noise"`, `"time"` and `"own"` read `inputs_statistics_file`; produce it first, as in step 10. `"standardized"` also does not work with `gas` in `phases`.
- **`causal_mask` without `adaptive_prior`.** `causal_mask` needs that localization. If `nn_params` is not in its `unlocalized` list, the adaptive threshold may switch off nearly all network parameters.
- **Combining `frozen` with `unlocalized`.** The same variable cannot be in both lists, and you cannot freeze every variable.
- **`observed` with held-out data.** `kernel_rbf` refuses `observed = true` when the run holds data out with `[validation]`.
- **Phases that do not match your deck.** List the phases your deck really uses.
- **Typos in option names.** Unknown keys are rejected.
- **A `state_variable` or size that does not match.** The name must be the state variable your run configuration declares for the network parameters, with a size that fits your wells, `hidden_size` and `cell`.

## What to read next

- [MEC](../../mec.md), for the method and the rest of the configuration it needs, including the state variable and the per-step prior.
- The other plugin pages in the guide's plugins section. For example, `sch` is a small test objective in the `objectives` registry; `lhs`, `prior` and `run` are `surrogate_designs` plugins (`lhs` is a Latin hypercube, `prior` draws from the case's prior generators, `run` reuses the forecasts a history-matching run already holds); `state` is a `gmac_transforms` plugin with one option, `variables`. None of `sch`, `lhs`, `prior` and `run` takes options.
- The `[method]`, `[prior]` and `[validation]` sections of the run configuration, which interact with the settings here.
- `uv run apex plugins`, for the full list of options and defaults of every plugin.
