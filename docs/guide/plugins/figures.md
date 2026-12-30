---
audience: public
items:
  - cli:apex plugins
  - cli:apex predict
  - cli:apex report
  - cli:apex resume
  - cli:apex run
  - cli:apex stop
  - cli:apex summary
  - config:history_match:observations
  - config:prediction:prediction
  - plugin:figures:data_bands
  - plugin:figures:field_layers
  - plugin:figures:field_maps
  - plugin:figures:metric_distribution
  - plugin:figures:objective_distribution
  - plugin:figures:paraview
  - plugin:figures:resinsight
  - plugin:figures:state_histogram
  - plugin:gmac_constraints:box
  - plugin:metrics:model_change
  - plugin:metrics:normalized_data_mismatch
  - plugin:metrics:rmse
  - plugin:metrics:ssim
  - plugin:priors:file
  - plugin:surrogate_designs:file
  - plugin:surrogate_designs:prior
  - plugin:surrogate_designs:run
---

# Figures

This page introduces the eight `figures` plugins: `data_bands`, `field_layers`, `field_maps`, `metric_distribution`, `objective_distribution`, `paraview`, `resinsight` and `state_histogram`. Each draws plots that help you judge the results of a history-matching run.

## Goal

By the end you will know what each figure plugin draws, which options it accepts (names, types and defaults), and how to write the result figures of a run to disk with `apex report`.

## Prerequisites

You need the directory of a run, a prediction or an optimization to give to `apex report`.

`apex run` starts a history-matching run from a run configuration:

```bash
uv run apex run config.toml
```

You can end it early with `--max-steps` or `apex stop`, and continue it later with `apex resume`.

Optionally, `apex predict` forecasts the ensembles of a history-matching run beyond history. It reads a prediction configuration with a `[prediction]` section (`prediction:prediction`), for example `prediction.toml`:

```toml
[prediction]
name = "forecast"
run_dir = "runs/case1"
ensembles = ["prior", "posterior"]

[prediction.outputs]
vectors = ["WOPR:*"]
```

```bash
uv run apex predict prediction.toml
```

To list every plugin with its options, use `apex plugins`. With `--json` you get the full descriptions as JSON, the form meant for clients:

```bash
uv run apex plugins
uv run apex plugins --json
```

## Words used on this page

- **Ensemble member:** one of the model realizations in the ensemble, with its own parameters and forecasts.
- **Iterate:** the ensemble at one stage of the history match. The initial iterate is the ensemble you start from, and each accepted iterate is an updated ensemble that the run kept. A plot over the accepted iterates therefore shows how the spread of values among the members changes as the run proceeds.
- **Metric:** a recorded number that measures a result, such as `rmse`.
- **Label:** the name of one series of values of a metric. `all` is the overall one. A label can also name a data type and well, written `TYPE:WELL`, such as `WOPR:BR-P-1`.

## The eight plugins

| Plugin | What it draws |
|---|---|
| `data_bands` | Per data type and well, the initial and final ensemble forecasts as percentile bands. |
| `field_layers` | Per gridded state variable and layer: the true, prior, posterior, change and std maps. |
| `field_maps` | Per geophysical field datum and vintage: observed, prior, posterior and mismatch maps. |
| `metric_distribution` | Box and violin plots of a per-member metric over the accepted iterates. |
| `objective_distribution` | The objective over all data, as box and violin plots. |
| `paraview` | The reservoir's cells in 3D, by layer and in sections, drawn by ParaView or PyVista. |
| `resinsight` | The reservoir's cells in 3D, by layer and in sections, drawn by ResInsight. |
| `state_histogram` | A state variable's values at the initial and the final iterate, one histogram per member. |

Each plugin accepts only its own options, and an unknown option is rejected.

## Steps

1. Run `apex report` on the directory. It prints the data mismatch history and performance metrics.
2. Add `--plots` to also write the result figures as PNG and PDF. Without it (or with `--no-plots`), no figures are written.
3. Use `--output` to choose the figure directory (default `RUN_DIR/report`, where `RUN_DIR` is the directory you gave) and `--font-size` to set the font size in points (default 12.0).
4. Open the figure directory to see what was written.
5. To draw a particular plugin with your own options, pick it from the table above and follow the [Figures](../../figures.md) page. `apex report` has no flag that selects a plugin or sets a plugin option.
6. To compare several runs, use `apex summary`, which lists every metric at every step. Its `--output` writes the Markdown to a file (with a CSV next to it) instead of printing it, and `--title` sets the report title.

## Options

### `data_bands`

- `source` (`predicted` or `auxiliary`, default `predicted`): `predicted` plots the forecasts of the observations. `auxiliary` plots the forecasts saved beside them but never assimilated, such as the residuals of a model-error correction.
- `observations` (boolean, optional): whether to draw the observations. If you leave it out, they are drawn for `predicted` only.
- `datatypes` (list of strings, default empty): only these data types, for example `["WOPR:BR-P-1"]`. Empty means all scalar ones.

### `field_layers`

- `variables` (list of strings, default empty): the variables to draw. Empty means every one with a grid.
- `layers` (list of integers, default empty): 1-based layers. Empty means all.
- `kinds` (list of strings, default all six in the table below): which maps to draw.
- `exponentiate` (list of strings, optional): variables shown as the exponential of their values, which suits ln-permeabilities. If you leave it out, variables whose name contains `perm` are exponentiated. The means are computed from the exponentiated members.

| `kinds` value | Map |
|---|---|
| `ref` | The true field (needs the true model) |
| `prior` | The prior |
| `post` | The posterior |
| `diff` | The change |
| `std_prior` | The std of the prior |
| `std_post` | The std of the posterior |

If you have no true model, set `kinds` to `["prior", "post", "diff", "std_prior", "std_post"]`.

### `field_maps`

- `datatypes` (list of strings, default empty): the field data to draw. Empty means every one with a map.
- `kinds` (list of strings, default all four): `obs` (observed), `prior`, `post` (posterior) and `mismatch`.

### `metric_distribution`

- `metric` (string, **required**): the recorded metric, such as one of those below.
- `labels` (list of strings, default empty): which labels of that metric to draw, for example `["all"]`. Empty means every one, with `all` last.
- `kinds` (list of strings, default `["violin", "box"]`): `violin` and/or `box`, in the order drawn.
- `prefix` (string, default empty, which means the metric name): the start of the file names and the word in the y-label.
- `font_size` (number, default 28.0): tick and axis label size.

The files are named `<prefix>_<label>_violinplot` and `<prefix>_<label>_boxplot`, and the y-label is `<prefix> (<label>)`. A label of the form `TYPE:WELL` is written `TYPE WELL`.

| Metric | What it measures |
|---|---|
| `rmse` | RMSE of each member's parameters against the true model |
| `ssim` | Structural similarity of each member's fields to the true model's |
| `model_change` | Change of each member's parameters since the ensemble it was updated from |
| `normalized_data_mismatch` | `mean(((d_obs - y_j) / sigma)^2)` against the observed values |

### `objective_distribution`

- `metric` (`data_mismatch` or `normalized_data_mismatch`, default `data_mismatch`): the objective's metric.
- `font_size` (number, default 30.0): tick and axis label size.

### `paraview` and `resinsight`

These two plugins accept the same options.

- `variables` (list of strings, default empty): the variables to draw. Empty means every one with a grid.
- `views` (list of strings, default `["3d", "sections"]`): `3d`, `layers` (from above) and `sections` (from the side).
- `kinds` (list of strings, default `["ref", "prior", "post", "std_post"]`): `ref` (the true model), `prior` and `post` (the means), `diff`, `std_prior` and `std_post`. `ref`, `prior` and `post` share one colour scale.
- `layers` (list of integers, default empty): 1-based layers for the `layers` view. Empty means all.
- `sections` (list of strings, default empty): `i=N` or `j=N`, 1-based, for the `sections` view. Empty means the middle of each.
- `exponentiate` (list of strings, optional): variables shown as the exponential of their values. By default, those whose name contains `perm`. The means are computed from the exponentiated members.
- `log` (list of strings, optional): variables on a logarithmic colour scale. By default, the exponentiated ones. `diff` and the spreads are always linear.
- `z_scale` (number, optional): vertical exaggeration. By default it is chosen from the grid's shape, from 1 to 50.
- `azimuth` (number, default -30.0): the direction the `3d` view looks from, in degrees. 0 is from the south and positive values are from the east.
- `elevation` (number, default 35.0): the height of the `3d` viewpoint above the horizon, in degrees.
- `edges` (boolean, default `false`): draw the cells' edges.
- `font_size` (number, default 12.0): size of the title and colour bar text.
- `prefix` (string, default empty): the file prefix.

### `state_histogram`

- `variable` (string, **required**): the state variable, for example `nn_params`, the parameters of a model-error network.
- `bins` (integer, default 50): the number of shared bins.
- `font_size` (number, default 16.0): title, axis label and tick size.
- `prefix` (string, default `hist`): the file prefix.

## Where the observations come from

The observed data are set in the `[observations]` section of a history-matching configuration (`history_match:observations`). Scalar data come from a long-format CSV with the columns `time,datatype,value,variance`:

```toml
[observations]
file = "observations.csv"
```

Field data, such as a seismic vintage, are added with `[[observations.fields]]` entries. Each needs `time`, `datatype`, `file` (`.npz` or `.npy`) and a positive `variance`.

## Worked example

Suppose a run in `runs/case1` has finished. Write its figures to `runs/case1/figs` with a font size of 14 points:

```bash
uv run apex report runs/case1 --plots --output runs/case1/figs --font-size 14
```

The command prints the data mismatch history and performance metrics, and writes the figures to `runs/case1/figs`.

Now suppose you want one particular plot: how the parameter error against the true model develops over the iterates, as violins only. Use `metric_distribution` with these options:

| Option | Value | Effect |
|---|---|---|
| `metric` | `"rmse"` | Required. Plots the RMSE of each member (needs a true model). |
| `labels` | `["all"]` | Draws only the overall label. |
| `kinds` | `["violin"]` | Draws violin plots and no box plots. |

With no `prefix`, the figure is named `rmse_all_violinplot` and its y-label is `rmse (all)`. The [Figures](../../figures.md) page shows how to set these options and draw the plugin.

To compare this run with others in one Markdown table:

```bash
uv run apex summary runs --output runs-summary.md --title "Case 1 runs"
```

Here `runs` is a folder holding runs, which `apex summary` searches.

## Pitfalls

- **Missing required option.** `metric_distribution` needs `metric`, and `state_histogram` needs `variable`.
- **No true model.** `rmse`, `ssim` and the `ref` maps compare with or show the true model. The default `kinds` of `field_layers`, `paraview` and `resinsight` include `ref`.
- **Names the run does not have.** Use metric, variable and data type names that exist in your own setup.
- **Similar `kinds` options.** In `field_layers`, `field_maps`, `paraview` and `resinsight` they are map kinds. In `metric_distribution` they are the plot styles `violin` and `box`.
- **Similar plugin names.** In the `apex plugins` list, `box` is also the name of a constraint plugin (`gmac_constraints`, bounds `lower <= x <= upper`). `file` is a prior and also a surrogate design, and `prior` and `run` are surrogate designs (`surrogate_designs`). None of these draws figures.
- **Forgetting `--plots`.** `apex report` only prints the numbers unless you pass it.

## What to read next

- [Figures](../../figures.md), for the presets, how to set plugin options and how to add a figure plugin.
- `apex plugins --json`, for the full description of every option.
