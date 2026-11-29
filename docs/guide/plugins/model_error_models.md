---
audience: public
items:
  - cli:apex plugins
  - cli:apex report
  - cli:apex resume
  - cli:apex run
  - cli:apex stop
  - cli:apex summary
  - config:history_match:prior
  - plugin:localizations:adaptive_prior
  - plugin:model_error_models:pg_lstm
  - plugin:objectives:sch
  - plugin:surrogate_designs:prior
  - plugin:surrogate_designs:run
---

# Model error models

## Goal

This page shows how to set up the `pg_lstm` plugin from the `model_error_models` registry. `pg_lstm` provides physics-guided LSTM well residual models, one per well. A residual is the correction a well's model adds to the simulated data of that well. By the end you will have a complete `[model_error]` section, and you will know what each setting controls. [MEC](../../mec.md) describes the method and the rest of the configuration a run needs. That includes declaring the state variable that holds the LSTM parameters, with its size and prior (the `[prior]` section, where `[prior.variables.<name>]` sets a generator for one variable).

## Prerequisites

- A history schedule file for your model, which you will point `schedule_file` at. It holds one COMPDAT, WCONHIST and WCONINJH block per report step.
- The report steps you want the well models to act at. They are numbered from 1 in the order of the schedule's blocks: step 1 is the first block, step 2 the second, and so on. Each step has a report time, which is also the time of an observation.
- The names of the producer and injector wells you want to cover.
- The ISO date of each report step, if you use `causal_mask` or `save_inputs`, or if your simulator takes its wells from its own input instead of a schedule file.
- A run configuration file (TOML) that holds the rest of the run setup described in [MEC](../../mec.md). This page covers only the `[model_error]` section of that file and the localization setting that goes with `causal_mask`.

To see every option of the plugin from the command line, run this from the APEX folder:

```bash
uv run apex plugins
```

Add `--json` to get the full descriptions as JSON:

```bash
uv run apex plugins --json
```

## Steps

1. **Add the section.** Create a `[model_error]` section with `name = "pg_lstm"`, and put its options in `[model_error.options]`.
2. **Set `report_steps`.** A list of integers: the 1-based report steps at which the well models act. Default: `[]`, which names no step, so list the steps you need.
3. **Point to the schedule.** `schedule_file` is the path to your history schedule. Default: unset. Leave it out only on a simulator whose wells come from its own input rather than from a schedule; then `report_dates` is required (step 10).
4. **List the wells.**
   - `producers`: a list of producer well names. Default: `[]`.
   - `injectors`: a list of injector well names. Default: `[]`.
5. **Choose the data types for each well type (optional).** Both are lists of strings.
   - `producer_data`: default `["WOPR", "WBHP", "WWCT"]`.
   - `injector_data`: default `["WBHP"]`.
6. **Tune the LSTM and its state (optional).**
   - `hidden_size`: the hidden size of each LSTM, an integer. Default: `20`.
   - `state_variable`: the name of the state variable that holds the parameters of every well's network, producers first and then injectors, each in torch's layout. Default: `"nn_params"`. Change it only if your configuration declares the parameters under another name. The name must match the state variable declared in your run configuration. The size of that variable follows from `hidden_size`, the wells and their inputs; [MEC](../../mec.md) covers declaring it.
7. **Decide how shut wells are treated (optional).** `shut_wells` accepts two values. Default: `"zero"`.
   - `"zero"`: no residual while a well is shut, with one exception: `WBHP` still gets a residual while the well is shut.
   - `"ignore"`: residuals at every report time, whether or not the well is shut.
8. **Set the phases (optional).** `phases` is a list naming the phases of the deck, one or more of `oil`, `water` and `gas`. They set the dynamic features: each phase's density and saturation. Without oil, its density and saturation are 0. Default: `["oil", "water"]`.
9. **Give an initial schedule (optional).** `initial_schedule_file` is schedule text read before `schedule_file`. Use it for the deck's own SCHEDULE keywords that come before its included history, for example a first COMPDAT. Default: unset.
10. **Give the report dates.** `report_dates` is a list of ISO date strings, one per report step, in order. Default: `[]`. You must give it when you use `causal_mask` or `save_inputs`, or when you leave out `schedule_file`, because the plugin has to place each datum at its report step before any run. The report dates of every case your run evaluates are checked against this list, so it must match the dates of your schedule and cases.
11. **Declare the causal structure (optional).** `causal_mask` is a boolean. Default: `false`. When `true`, it tells the run's localization how the networks are built: a well's LSTM acts on its own outputs at every report time, and the output layer for report time `t` (each output's row and bias) acts on that output at `t` only. It needs the `adaptive_prior` localization, described below.
12. **Save the inputs (optional).** `save_inputs` is a boolean. Default: `false`. When `true`, the plugin also answers the inputs of the well models and saves them with the residuals. The answers are named `MEC:X<j>:<well>`, one per report date, where `<j>` is the index of the feature among the well's inputs and `<well>` is the well name. This is meant for two stages:
    1. Run the prior with `save_inputs = true` (and `report_dates` set), so its results hold the inputs next to the residuals.
    2. Set up a per-step prior, which works through the report steps in sequence, so that its sequential pass takes those saved inputs. [MEC](../../mec.md) describes that setup.

No other options are accepted: unknown keys are rejected.

### Using `causal_mask` with `adaptive_prior`

`adaptive_prior` is a plugin of the `localizations` registry: adaptive localization whose taper is built once from the prior. You select it in the localization section of your run configuration. To use the mask on its own, list the state variable of the network parameters in its `unlocalized` option. Those variables are then updated without localization, so only the mask applies:

```toml
[localization]
name = "adaptive_prior"

[localization.options]
unlocalized = ["nn_params"]
```

This matters because single network weights correlate too weakly with the data for the adaptive threshold, which would otherwise switch almost all of them off. The other `adaptive_prior` options (`threshold_scale`, `taper`, `threshold`, `cutoff`, `taper_storage`, `block_rows`) keep their defaults here. See [MEC](../../mec.md) for how it fits into the full configuration.

## Worked example

This section configures `pg_lstm` for two producers and one injector. It keeps the default data lists and sets the LSTM size, the shut-well handling and the report dates explicitly.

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
state_variable = "nn_params"
shut_wells = "zero"
phases = ["oil", "water"]
save_inputs = true
```

Report step 1 is the first block of `schedule.sch` and falls on 2020-01-01, step 2 is the second block on 2020-02-01, and so on. The well names, dates, file name and report steps are placeholders; replace them with values from your own case. A shorter section that relies on the defaults:

```toml
[model_error]
name = "pg_lstm"
options = { schedule_file = "schedule.sch", report_steps = [1, 2, 3], producers = ["PROD1"] }
```

Put the section in your run configuration (the rest of that file, including the state variable and its prior, comes from [MEC](../../mec.md)) and start the run with `apex run`. Add `--max-steps` with a number to stop after that many analysis steps. An analysis step is one update of the ensemble; it is not the same thing as a report step. Add `--no-progress` to turn the progress display off. This command stops after two analysis steps:

```bash
uv run apex run config.toml --max-steps 2
```

To ask a running run to stop at its next checkpoint, give `apex stop` the run directory:

```bash
uv run apex stop path/to/run
```

`apex resume` continues a stopped or interrupted run from its last checkpoint. Give it the same run directory. It also accepts `--max-steps` and `--no-progress`:

```bash
uv run apex resume path/to/run
```

After a run, inspect its results with `apex report` and `apex summary`:

```bash
uv run apex report path/to/run --plots
uv run apex summary path/to/run
```

`apex report` prints the data mismatch history and the performance metrics of a run. `--plots` also writes the figures, to `RUN_DIR/report` unless you give `--output`. `apex summary` lists every metric at every step.

## Pitfalls

- **Empty `report_steps`.** It defaults to an empty list, so list the report steps you want the well models to act at. `schedule_file` is needed too, unless your simulator takes its wells from its own input and you give `report_dates`.
- **Empty well lists.** `producers` and `injectors` both default to empty lists, so list the wells you want modelled.
- **Wrong value for `shut_wells`.** Only `"zero"` and `"ignore"` are valid.
- **Non-integer report steps.** `report_steps` takes integers, not dates or strings. They are 1-based.
- **Missing or inconsistent `report_dates`.** `causal_mask` and `save_inputs` need `report_dates`, with one ISO date per report step in order. The dates of each case are checked against them, so keep the list identical to your cases' dates.
- **`causal_mask` without `adaptive_prior`.** `causal_mask` needs the `adaptive_prior` localization. If `nn_params` is not in its `unlocalized` list, the adaptive threshold may switch off nearly all network parameters.
- **Phases that do not match your deck.** The phases set the dynamic features, so list the phases your deck really uses.
- **Typos in option names.** Unknown keys are rejected.
- **A `state_variable` that does not match.** The default is `"nn_params"`. The name must be the state variable your run configuration declares for the network parameters.

## What to read next

- [MEC](../../mec.md), for the method and the rest of the configuration it needs, including the state variable and the per-step prior.
- The other plugin pages in the guide's plugins section. For example, `sch` is a small test objective in the `objectives` registry. `run` and `prior` are `surrogate_designs` plugins: `run` reuses the forecasts a history-matching run already holds, and `prior` draws from the case's prior generators. All three take no options.
- `uv run apex plugins`, for the full list of options and defaults of every plugin.
