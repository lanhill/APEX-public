---
audience: public
items:
  - cli:apex agent plot
  - cli:apex plugins
  - cli:apex predict
  - cli:apex report
  - cli:apex resume
  - cli:apex run
  - cli:apex stop
  - config:history_match:observations
  - config:history_match:output
  - config:optimization:optimization
  - plugin:figure_presets:brugge_classic
  - plugin:metrics:model_change
  - plugin:metrics:normalized_data_mismatch
  - plugin:surrogate_designs:run
---

# Figure presets

## Goal

By the end of this page you will be able to draw the classic set of result figures for a history-matching run with the `brugge_classic` preset, switch on its two extra figures, and check the output.

**History matching** adjusts a model's parameters so that the values it simulates agree better with observed data.

## Prerequisites

- APEX installed as the README describes. Type every command from the APEX folder, starting with `uv run apex`.
- A history-matching run that has finished or stopped. You start one with `apex run`, where `CONFIG.toml` is your run configuration:

```bash
uv run apex run CONFIG.toml
```

`apex run` shows its progress on standard error. To end a run early, use `apex stop` from another terminal. It asks the run to stop at its next checkpoint, so it may not stop at once:

```bash
uv run apex stop RUN_DIR
```

You can continue a stopped or interrupted run from its last checkpoint with `apex resume`:

```bash
uv run apex resume RUN_DIR
```

- The run directory of that run. `RUN_DIR` on this page stands for it. It is usually a folder `runs/<name>`, where `<name>` is the run's name in its configuration. It holds a `checkpoints/` folder.

## Words used on this page

- **Ensemble:** a set of versions of the model, each with its own parameter values, which history matching updates together.
- **Member:** one version in the ensemble.
- **Updated from:** an update takes one ensemble and produces a new one. The new ensemble was updated from the earlier one.
- **State variable:** a named quantity held for each member, such as `nn_params`.
- **Data mismatch:** a measure of how far simulated values are from the observed values. Lower means closer.

## What `brugge_classic` draws

A figure preset is a named, ready-made set of result figures. `brugge_classic` is the classic figure set of an ensemble history-matching study, arranged in folders. One of them, `nn_hist/`, holds histograms of a state variable. You ask for the preset with `apex agent plot` and its `--preset` option. With `--preset`, no language model (AI) is called.

## Options

The preset has these options:

| Option | Type | Default | What it does |
| --- | --- | --- | --- |
| `histogram_variable` | string | `nn_params` | The state variable shown in `nn_hist/`. |
| `normalized` | boolean | `false` | Also draws the normalized data mismatch (`normalized_data_mismatch`): for the objective, for each data type and for each well. The objective is the overall mismatch that history matching tries to lower. |
| `model_change` | boolean | `false` | Also draws `model_change`. |

Switch on `normalized` or `model_change` with `--with`.

These options of `apex agent plot` are useful with a preset:

| Command option | What it does |
| --- | --- |
| `--preset` | Names the preset to draw. |
| `--with` | Switches on one of the preset's options. Repeat it for each one. |
| `--output` | Sets the output folder. The default is `RUN_DIR/report/plots`. |

### Reading the extra figures

- **Normalized data mismatch** measures the distance between a member's simulated values and the observed values, relative to the uncertainty of the observations. The `normalized_data_mismatch` metric is `mean(((d_obs - y_j) / sigma)^2)`. Here `d_obs` is the observed data, `y_j` is what member `j` predicts, and `sigma` is the standard deviation of the observation error. `sigma` is the square root of the variance, so a variance of 4 means `sigma` is 2. The observed data and their variances are given through the `[observations]` section of the run configuration. Lower means closer to the observations. A value near 1 means the typical difference is about the size of `sigma`.
- **Model change** uses the `model_change` metric: how much each member's parameters changed since the ensemble it was updated from. A larger value means the update moved that member further.

## Steps

1. Draw the default set by naming the preset alone.
2. Draw the set again with `--with normalized` and `--with model_change`, into a different folder.
3. Open the default folder and check that it holds `nn_hist/`.
4. Compare the two folders. What appears only in the second one comes from the extras: look for the normalized data mismatch and model change figures.
5. Read the histograms of `nn_params`, which show how its values are spread across the ensemble:
    - A **wide** histogram means the values differ a lot, so the ensemble still leaves them uncertain.
    - A **narrow** histogram means the values are similar. This is not proof that they are right: check the data mismatch too. An ensemble that has become very narrow while the mismatch stays high has lost variety without fitting the data well.

## Worked example

The classic set with every default, written to `RUN_DIR/report/plots`:

```bash
uv run apex agent plot RUN_DIR --preset brugge_classic
```

The same set with both extra figures, written to a folder of your choice so you can compare the two:

```bash
uv run apex agent plot RUN_DIR --preset brugge_classic --with normalized --with model_change --output my_figures
```

Replace `RUN_DIR` with your run directory.

## Pitfalls

- **The extra figures are off by default.** Switch them on with `--with`.
- **Writing both sets to one folder makes them hard to compare.** Give the second one its own `--output` folder.
- **`--preset` and `--request` are different routes.** `--preset` draws a named set without a language model. `--request` describes in words what to draw, and may use a model unless you add `--no-llm` (rules only). A model receives facts from your runs, so before using one, read [what a provider receives and how to keep it local](../../agents.md#what-a-provider-receives-and-how-to-keep-it-local).

## What to read next

- [Figures](../../figures.md), for the plotter agent and the figure plugins.
- `apex report`, which prints the data mismatch history and performance metrics of a run. With `--plots` it also writes result figures (PNG and PDF) to `RUN_DIR/report`. Use `--output` for another folder and `--font-size` to change the font size from the default of 12 points:

```bash
uv run apex report RUN_DIR --plots --font-size 14
```

- `apex predict`, which forecasts the ensembles of a history-matching run beyond history. It takes a prediction configuration, here `PREDICTION.toml`:

```bash
uv run apex predict PREDICTION.toml
```

- The `[output]` section of a history-matching configuration, for extra results saved during a run, such as diagnostics.
- Optimization runs name their run directory with `output_dir` in the `[optimization]` section. The default is `runs/<name>` next to the configuration.
- `apex plugins`, which lists every plugin with its options. Add `--json` for the full descriptions:

```bash
uv run apex plugins --json
```

- In that list you will also find a plugin called `run`, in the `surrogate_designs` registry. It is not the `apex run` command and is not a figure preset: it uses the forecasts a history-matching run already holds, without running a simulator.
