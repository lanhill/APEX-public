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
  - cli:apex summary
  - config:history_match:method
  - config:history_match:observations
  - config:history_match:output
  - config:prediction:prediction
  - plugin:damping_schemes:rlmmac
  - plugin:gmac_transforms:state
  - plugin:localizations:adaptive
  - plugin:localizations:adaptive_per_update
  - plugin:localizations:adaptive_prior
  - plugin:localizations:adaptive_projected
  - plugin:localizations:distance
  - plugin:localizations:distance_entries
  - plugin:methods:es
  - plugin:methods:esmda
  - plugin:methods:gies
  - plugin:methods:gn_enrml
  - plugin:methods:lm_enrml
  - plugin:methods:multilevel_esmda
  - plugin:surrogate_designs:prior
  - plugin:surrogate_designs:run
  - plugin:update_strategies:adaptive_rows
  - plugin:update_strategies:approx
  - plugin:update_strategies:local_analysis
  - plugin:update_strategies:local_rlmmac
  - plugin:update_strategies:rlmmac
---

# Localizations

Localization limits how far an observation may influence a parameter during an update. Localization plugins live in the `localizations` registry. This page covers all six: `adaptive`, `adaptive_per_update`, `adaptive_prior`, `adaptive_projected`, `distance` and `distance_entries`.

To list every plugin with its options, run:

```bash
uv run apex plugins
uv run apex plugins --json
```

`--json` gives the full descriptions as JSON.

## Goal

By the end of this page you will be able to:

- choose a localization plugin;
- select it in `[method.localization]` and set its options;
- avoid the common mistakes in the `distance` and `distance_entries` options.

## Prerequisites

- An APEX run configuration file in TOML (the file you pass to `apex run`). Localization goes in its `[method]` section. The snippets on this page show only the `[method]` part, so none of them runs on its own: merge them into your complete configuration, keeping its other sections.
- For `distance` and `distance_entries`, your grid dimensions `nx`, `ny` and `nz`. Cell positions are 1-based, as in Eclipse decks.

APEX supplies `block_sizes` to all six plugins. It also supplies `variable_names` to `adaptive`, `adaptive_prior`, `adaptive_per_update` and `distance_entries` (not to `adaptive_projected` or `distance`). Do not set these in your configuration. All six plugins reject options they do not know, so a misspelled option name is an error and is not silently ignored.

### What a block is

A *block* is one state variable: the values of one parameter over the grid. `block_sizes` is the list of the sizes of your state variables, which APEX takes from the state layout of your configuration. For `distance`, each state variable is one grid property, so each block must have `nx * ny * nz` values. If your state variables are not full grid properties, `distance` is not the right plugin for them.

### Where state variable names come from

Options such as `unlocalized` and `frozen` (adaptive plugins) and `parameter` (`distance_entries` entries) take state variable names. These are the variables declared in the `[state]` section of your own run configuration, that is, the parameters your history match updates. Spell them exactly as that section does; a name that matches nothing localizes nothing.

### What PET is

PET is the upstream history-matching tool whose settings several APEX plugins follow. Where this page gives a PET name (for example `autoadaloc`), it is only so you can match an APEX option to a PET setting. You do not need PET to use APEX.

## Choosing a plugin

The four adaptive plugins have no positions to set: you choose a taper and a threshold. The two distance plugins use kernels around cells that you place and size yourself.

**Where to start:** use `adaptive`. It builds the taper once from the prior, which is the cheapest choice. Switch to `adaptive_per_update` when you want the taper recomputed at every update. Choose `adaptive_projected` only to reproduce PET's own `autoadaloc` settings. Choose a distance plugin when you know where the wells are and want to set the reach yourself.

| Plugin | What it is (PET name) | Use it when |
|---|---|---|
| `adaptive` | adaptive localization with the taper built once from the prior (`ini_only`) | the default starting point |
| `adaptive_prior` | an alias of `adaptive`: identical behaviour and options | you meet this name in older material; otherwise write `adaptive` |
| `adaptive_per_update` | automatic and adaptive localization, recomputed at every update (`autoadaloc`) | you want the taper recomputed at every update |
| `adaptive_projected` | upstream PET's adaptive localization (`autoadaloc`) in the projected-data space | you need to reproduce PET's own `autoadaloc` settings; otherwise you can ignore it |
| `distance` | distance-based localization around well locations (`dist_loc`) | one radius and taper for a set of named wells |
| `distance_entries` | upstream PET's distance localization (`distance_loc`), one entry per data and variable | you want per-entry control of centre, reach, shape and target |

Between the two `autoadaloc` plugins: `adaptive_per_update` has a `threshold_scale`; `adaptive_projected` has none.

A run has one localization, chosen in `[method.localization]`: `name` is the plugin, and its options go in `[method.localization.options]`. It is passed to the update strategy, so `[method.strategy]` must name a strategy that receives a localization: `approx`, `rlmmac`, `local_analysis` and `local_rlmmac` do. `adaptive_rows` is not passed one, so do not combine it with `[method.localization]`.

Which strategy goes with which method (the full list is on the [update strategies page](update_strategies.md)):

- `approx` works with `es`, `esmda`, `lm_enrml`, `gn_enrml` and `gies`. It does not work with `multilevel_esmda`. The snippets below use `approx` with `lm_enrml`. Do not set its `sensitivities` option together with a localization.
- `gies` runs local analysis with `local_rlmmac`.
- `rlmmac` and `local_rlmmac` need the forecast at the mean state, so use them with `gies` or `lm_enrml`, not with `es`, `esmda` or `gn_enrml`.
- `multilevel_esmda` runs only its hybrid update: leave out `[method.strategy]` there.

Without `[method.localization]` the update is not localized, except by the local-analysis strategies (`local_analysis`, `local_rlmmac`, `adaptive_rows`), which select data by prior correlation. These strategies belong to the `update_strategies` registry.

Note that `rlmmac` is also the name of a damping scheme (`damping_schemes`), a different plugin from the `rlmmac` update strategy. A localization is passed to the strategy, not to the damping scheme. Likewise `state` (registry `gmac_transforms`) and `prior` and `run` (registry `surrogate_designs`) are not localizations.

## Steps for the adaptive plugins

The adaptive plugins are correlation-based localization, from:

- X. Luo, T. Bhakta and G. Nævdal (2018). Correlation-based adaptive localization with applications to ensemble-based 4D-seismic history matching. *SPE Journal* 23(2), 396–427. [doi:10.2118/185936-PA](https://doi.org/10.2118/185936-PA)
- X. Luo and T. Bhakta (2020). Automatic and adaptive localization for ensemble-based history matching. *Journal of Petroleum Science and Engineering* 184, 106559. [doi:10.1016/j.petrol.2019.106559](https://doi.org/10.1016/j.petrol.2019.106559)

### How the threshold works

The update computes the correlation between each state value and each datum. A correlation is kept only if it is above a *threshold*; the *taper* decides how the kept correlations are weighted.

Two symbols appear in the threshold formulas on this page, including those of `adaptive_projected`:

- `sigma`: the noise level of the correlations, that is, how large they are by chance. It is estimated from correlations with a shuffled ensemble. In `adaptive_projected` it plays the same role, for that plugin's projected data.
- `n_block`: the number of rows (cells) of one state variable that an estimated threshold counts (see `noise_rows` below).

`threshold` chooses how the threshold is found. For `adaptive`, `adaptive_prior` and `adaptive_per_update`:

- `"fixed"` (the default since 2026-12-16, unless `threshold_scale` is given): the threshold is `cutoff` everywhere, whatever the size of the variable. If `cutoff` is unset, it is `3/sqrt(N)` for `N` members (0.3 at 100), three standard deviations of a sample correlation where there is none. That needs at least 10 members to start. If failed members later leave fewer, the universal threshold is used. A fixed threshold takes no `threshold_scale`.
- `"universal"`: a threshold per state variable and datum, estimated from `sigma`. It grows with the size of the variable. Giving `threshold_scale` selects it.

For `adaptive_per_update` the universal threshold is `threshold_scale * sqrt(2 ln n_block) * sigma`. It grows with the block, so with many cells and few members it can keep almost nothing: with 18,000 cells and 100 members it is 0.45, and only correlations above that survive. A fixed threshold does not have this problem.

`noise_rows` says which cells an estimated threshold counts: `"varying"` (default) leaves out cells that are constant over the ensemble, such as inactive cells; `"all"` counts them too, which lowers the threshold and lets noise through. A fixed threshold ignores `noise_rows`.

`"all"` was the rule until 2026-12-16. A run started before that date keeps the old rule automatically when you resume it, so you do not need to set `noise_rows` for it. A run's start date therefore tells you which default it began with.

Keep the default fixed threshold unless you want the threshold to follow the size of each variable.

### Options of `adaptive` and `adaptive_prior`

These two share eleven optional options:

| Option | Type | Default | Allowed values |
|---|---|---|---|
| `threshold_scale` | number or unset | unset | positive; multiplies the universal threshold and selects it; larger keeps fewer correlations; not with `threshold = "fixed"` |
| `taper` | string | `"hard"` | `"hard"`, `"soft"`, `"sigmoid"` |
| `threshold` | string or unset | `"fixed"`; `"universal"` if `threshold_scale` is given | `"fixed"`, `"universal"` |
| `cutoff` | number or unset | unset (then `3/sqrt(N)`) | in `(0, 1)`; only with `threshold = "fixed"` |
| `unlocalized` | list of strings | empty | names of state variables updated without localization |
| `taper_storage` | string | `"auto"` | `"auto"`, `"dense"`, `"packed"`, `"recompute"` |
| `block_rows` | integer | `4096` | state rows per block; `0` uses no blocks (see below) |
| `keep_taper` | boolean or unset | unset | `true`, `false`; whether a recomputed taper stays in memory (see below) |
| `tapered_rows` | table of integers or unset | unset | for reproducing a reference run only; skip it otherwise (see below) |
| `frozen` | list of strings | empty | names of state variables that are never updated |
| `noise_rows` | string | `"varying"` | `"varying"` or `"all"` |

`adaptive_per_update` has exactly six options: `threshold_scale`, `taper`, `threshold`, `cutoff`, `unlocalized` and `noise_rows`. They mean the same as in the table above. It has no `taper_storage`, `block_rows`, `keep_taper`, `tapered_rows` or `frozen`.

### `unlocalized` and `frozen`

Use `unlocalized` for state variables whose individual values correlate too weakly with the data for any threshold. A typical case is the parameters of a model-error neural network, here called `nn_params`: each weight alone correlates weakly with the data, so a threshold can switch them all off (in one case only 0.0025 % of such correlations were kept). Their taper rows are then 1, which means they are updated without localization.

```toml
[method]
name = "lm_enrml"

[method.strategy]
name = "approx"

[method.localization]
name = "adaptive"

[method.localization.options]
unlocalized = ["nn_params"]
```

Replace `nn_params` with a variable name from your own `[state]` section. To see how much a taper keeps, save it as a diagnostic (see the worked example below): the saved file is `checkpoints/diagnostics_<k>.npz` in the run directory.

`frozen` is the opposite: the listed variables keep their prior draw while the others are updated (their taper rows are 0). It cannot be combined with `unlocalized` or `tapered_rows` for the same variable, nor be set for every variable.

### `tapered_rows` (you can skip this)

If you are new to APEX, leave `tapered_rows` unset: every row of a variable is then treated alike. It exists only to reproduce a reference run that localized just part of a variable. For each variable you name, you give a number `n`:

- the first `n` rows of that variable, in the order they are stored in the state, are localized by the taper;
- all its remaining rows are not localized (their taper rows are 1), so they are updated with every correlation at full weight.

For example, `tapered_rows = { nn_params = 60048 }` localizes the first 60,048 rows of `nn_params` and none of the rest. It cannot be used for a variable listed in `unlocalized`.

### Choosing the taper

With the default `"hard"` taper, exactly the correlations above the threshold are kept (`|rho| > cutoff`). `"soft"` scales them down smoothly with Gaspari-Cohn, and `"sigmoid"` uses a steep logistic step.

With a fixed threshold, the `soft` taper reaches 0 only at `|rho| = 2 cutoff - 1`. With `cutoff = 0.4` that is `|rho| = -0.2`, which no correlation can reach, so every correlation keeps some weight. With `cutoff = 0.6` it is `|rho| = 0.2`, so correlations at or below 0.2 get weight 0. Hence below a cutoff of 0.5 the soft taper keeps some of every correlation.

Start with `"hard"`, then change one option at a time and compare the results.

### Taper storage (`adaptive` and `adaptive_prior`)

The *gain* is the matrix that turns the data mismatch into a change of the state; it has one row per state row and one column per datum. `n_state` is the number of state rows (all cells of all state variables) and `n_data` the number of data.

`taper_storage` and `block_rows` change memory and time, not the result: results agree with `"dense"` up to rounding (about 1e-15 relative).

- `"dense"`: the whole `(n_state, n_data)` taper, built at once (the original; the build needs about three such arrays);
- `"packed"`: built a block of rows at a time, one bit per entry for a `hard` taper (no saving for `soft` and `sigmoid`);
- `"recompute"`: keeps only the prior's normalised state and data and each variable's threshold, and rebuilds the rows of each block at every update (one more product of the size of the gain per update), unless `keep_taper` keeps them;
- `"auto"` (default): `"packed"` for a `hard` taper, `"recompute"` otherwise.

`block_rows` is the number of state rows per block when the taper is built and the gain is formed and tapered. One temporary array of a block holds `block_rows * n_data` doubles, so it takes about `block_rows * n_data * 8` bytes: with the default 4096 rows and 8,736 data that is about 0.3 GB. With `block_rows = 0` there are no blocks: each array is formed whole, as in the original computation, which needs the most memory. Any value works with any storage. The original computation is `taper_storage = "dense"` with `block_rows = 0`; runs started before these options existed resume with it.

`keep_taper` matters only where rows are rebuilt, so by default for the `soft` and `sigmoid` tapers. The rows built at the first update can stay in memory, which makes the later updates much faster; they need `n_state * n_data * 8` bytes. `true` keeps them whatever their size, `false` never does. Unset, they are kept up to 8 GB, unless [the computer's own settings](../../service.md#defaults-of-one-machine-machine-optionstoml) say otherwise; with `taper_storage = "recompute"` given by name nothing is kept. The results are identical.

Rule: leave all three at their defaults. If a run runs out of memory, try `taper_storage = "recompute"` (least memory, more time), or a smaller `block_rows`. When you resume a run, keep `taper_storage` and `block_rows` as they were in the configuration it started with; resuming in the same mode is exact.

### Steps

1. Add `[method.localization]` with the plugin's name, for example `name = "adaptive"`.
2. Add `[method.localization.options]` and set only the options where you want to depart from the defaults.

```toml
[method]
name = "lm_enrml"

[method.strategy]
name = "approx"

[method.localization]
name = "adaptive_per_update"

[method.localization.options]
taper = "soft"
```

Here only `taper` changes, from `"hard"` to `"soft"`. This shows how to write an option; it is not a recommendation.

A fixed threshold with a cutoff of your own:

```toml
[method]
name = "lm_enrml"

[method.strategy]
name = "approx"

[method.localization]
name = "adaptive"

[method.localization.options]
threshold = "fixed"
cutoff = 0.25
```

Leave `cutoff` out to get `3/sqrt(N)`.

### `adaptive_projected`

`adaptive_projected` has four optional options (it has no `threshold_scale` and no `unlocalized`): `threshold`, `cutoff`, `taper` and `noise_rows`.

**Always write `threshold` explicitly**, because it decides what `cutoff` means:

| `threshold` | Threshold used | Meaning of `cutoff` | `cutoff` if left out |
|---|---|---|---|
| `"fixed"` | `cutoff` | the threshold itself, in `(0, 1)` | `3/sqrt(N)` for `N` members |
| `"adaptive"` (PET's own choice) | `cutoff * sigma` | a multiplier of `sigma` | 0.3 |
| `"universal"` | `sqrt(2 ln n_block) * sigma` | not used | not used |

If you leave `threshold` out:

- and give no `cutoff`, the threshold is `"fixed"` (since 2026-12-16);
- and give a `cutoff`, the threshold is `"adaptive"`, so `cutoff` multiplies `sigma`. For instance, `cutoff = 0.3` alone means `0.3 * sigma`, not a threshold of 0.3.

The default `3/sqrt(N)` of a fixed threshold needs at least 10 members to start; if failed members leave fewer, the universal threshold is used.

`taper` is `"hard"` (default), `"soft"` or `"sigmoid"`, and `noise_rows` is `"varying"` (default) or `"all"`, as above.

```toml
[method]
name = "lm_enrml"

[method.strategy]
name = "approx"

[method.localization]
name = "adaptive_projected"

[method.localization.options]
threshold = "adaptive"
cutoff = 0.3
taper = "sigmoid"
```

Here `threshold = "adaptive"` and `cutoff = 0.3` reproduce PET's settings; `taper` is the option that changes from its default.

## Steps for `distance`

Each state variable is one grid property in Eclipse order (`i` fastest), so every block (see above) must have `nx * ny * nz` values.

| Option | Type | Default | Notes |
|---|---|---|---|
| `grid` | list of integers | required | the grid size, `[nx, ny, nz]` |
| `positions` | table of lists of positions | required | each key is a well name; its value is the list of its completion cells, each `[i, j, k]` |
| `radius` | number | required | localization length `c` in cells; the taper vanishes beyond `2c` for Gaspari-Cohn, beyond `c` for Furrer-Bengtsson |
| `taper` | string | `"gaspari_cohn"` | `"gaspari_cohn"` or `"furrer_bengtsson"` |
| `anisotropy` | pair of numbers | `[1.0, 0.0]` | `[ratio, angle in degrees]`; `[1, 0]` is isotropic. Leave it at the default at first; the [Anisotropy](#anisotropy) subsection below explains the same pair |
| `unlisted` | string | `"error"` | `"error"` or `"zero"` |

`distance` has no `z_range`; for control of the layers a kernel covers, use `distance_entries`.

Each position is three integers `[i, j, k]`, 1-based as in Eclipse decks, so the first cell is `[1, 1, 1]`. The keys of `positions` are well names, spelled exactly as the wells appear in your data.

`unlisted` says what happens to the data of a well that is missing from `positions`:

- `"error"` (default) refuses the run, so a misspelt well cannot silently drop its data;
- `"zero"` leaves the state untouched by that well's data. It is useful when you deliberately want some wells not to update the state through this localization.

Keep the default until you have such a reason.

```toml
[method]
name = "lm_enrml"

[method.strategy]
name = "approx"

[method.localization]
name = "distance"

[method.localization.options]
grid = [40, 40, 10]
radius = 8
taper = "gaspari_cohn"

[method.localization.options.positions]
WELL1 = [[20, 20, 5]]
```

Replace `WELL1` with a well name from your own data.

## Steps for `distance_entries`

### What a kernel is

A kernel is a weighting around a centre cell. Each entry in `entries` defines one kernel, and its `taper` option chooses it. This page covers three:

- `gaspari_cohn` and `furrer_bengtsson` are defined by a centre `position` and a `radius`.
- `import` takes the weights from a file of your own (`taper_file`), one value per grid cell, instead of from a centre and radius.

The `radius` is the kernel's length in cells, not in metres. Treat the radii in the examples as illustrations and try values of your own.

### Plugin options

| Option | Type | Default | Notes |
|---|---|---|---|
| `grid` | list of integers | required | the grid size, `[nx, ny, nz]` |
| `entries` | list of entries | required | in order: a later entry replaces an earlier one for the (data, time, variable) it names, as in PET |
| `actnum_file` | path | none | optional `.npy` or `.npz` file of active cells: one boolean per grid cell, in Eclipse order. When given, the tapers are taken over the active cells only (PET `actnum`) |

### Entry options

Always set `taper` in every entry, because it has no default. Then set:

- for `gaspari_cohn` and `furrer_bengtsson`: `position` and `radius`;
- for `import`: `taper_file`.

| Option | Type | Default | Meaning |
|---|---|---|---|
| `data` | string | `"*"` | the data type it localizes; `"*"` means all |
| `time` | string | `"*"` | the data time it localizes; `"*"` means all |
| `parameter` | string | `"*"` | the state variable it localizes; `"*"` means all |
| `taper` | string | none | `gaspari_cohn`, `furrer_bengtsson` or `import` |
| `position` | list of integers | none | the centre cell `[i, j, k]`, 1-based, as in Eclipse decks |
| `radius` | number | none | the kernel's length, in cells |
| `z_range` | string or integer | `"all"` | `"all"` puts the kernel in every layer; an integer `r` puts it in layers `k - r` to `k + r`, where `k` is the third number of `position` |
| `anisotropy` | list of numbers | none | `[ratio, angle in degrees]` |
| `taper_file` | string | none | the `import` kernel's taper (`.npy` or `.npz`), relative to the configuration's folder |

Choose `r` so that layers `k - r` and `k + r` lie inside the grid (layers 1 to `nz`).

`data` and `parameter` must match the data types and state variable names of your own setup, spelled exactly (see the note on state variable names above). For example, `parameter = "pressure"` applies an entry only to a state variable called `pressure`, if your setup has one. Leave `time` at `"*"`.

### Anisotropy

The offset of a cell is its displacement from the centre cell `position`. With `anisotropy = [ratio, angle]`, the offset is first rotated by the angle (in degrees). Then its `j` component is divided by the ratio. Dividing makes distances along `j` count as smaller, so the kernel reaches further along `j`: a ratio of 2 doubles the reach along `j`. (PET's own docstring says the reach is halved; its code divides, as APEX does.)

Numeric check: with `angle = 0` there is no rotation. A cell 4 cells away along `j` with ratio 2 then has an effective distance of 2 cells.

Start with `angle = 0` to see the effect of the ratio alone, then add a rotation and compare the results.

### Steps

1. Add `[method.localization]` with `name = "distance_entries"`, and set `grid` in `[method.localization.options]`.
2. Add one `[[method.localization.options.entries]]` table for each rule.
3. In each entry, choose the `taper`, then give `position` and `radius`.
4. Narrow the entry with `data` and `parameter` if it should not apply to everything.
5. Optionally add `z_range` and `anisotropy`.

### The `import` kernel

With `taper = "import"`, the weights come from `taper_file`, so write only `taper` and `taper_file`, plus any of `data` and `parameter`. Leave `position` and `radius` out.

The file is `.npy` or `.npz` with one value per grid cell: either flat in Eclipse order or shaped `(nx, ny, nz)`. The shaped form is easier to get right. The path is relative to the folder containing the configuration file, not to the directory where you start `apex run`.

The all-ones file below only shows the file layout.

```python
import numpy as np

weights = np.ones((40, 40, 10))  # one value per cell, shape (nx, ny, nz)
np.save("taper.npy", weights)
```

```toml
[method]
name = "lm_enrml"

[method.strategy]
name = "approx"

[method.localization]
name = "distance_entries"

[method.localization.options]
grid = [40, 40, 10]

[[method.localization.options.entries]]
taper = "import"
taper_file = "taper.npy"
```

## Worked example

A 40 × 40 × 10 grid with one kernel centred in cell `[20, 20, 5]`. The kernel has a radius of 8 cells and extends two layers above and below layer 5 (layers 3 to 7). The `j` component of the offset is divided by 2, so the reach along `j` is doubled. `data` and `parameter` keep their default `"*"`, so the entry applies to everything.

```toml
[method]
name = "lm_enrml"

[method.strategy]
name = "approx"

[method.localization]
name = "distance_entries"

[method.localization.options]
grid = [40, 40, 10]

[[method.localization.options.entries]]
taper = "gaspari_cohn"
position = [20, 20, 5]
radius = 8
z_range = 2
anisotropy = [2, 0]
```

To cover all layers, write `z_range = "all"` or leave `z_range` out.

### Try it

Put these `[method]` sections into your complete run configuration (here called `config.toml`). An *analysis step* is one update of the ensemble with the observations. Run two of them first:

```bash
uv run apex run config.toml --max-steps 2
```

While it runs, progress is shown on standard error: bars on a terminal, timestamped lines otherwise. The run stops after two analysis steps (or earlier if it finishes first), and you get your prompt back.

The commands below need the run's directory, written here as `path/to/run_dir`. Your run configuration determines where it is; the [configuration reference](../../reference/configuration/history_match.md) describes the settings. Print the data mismatch history and performance metrics of the run:

```bash
uv run apex report path/to/run_dir
```

In the printed output, find the data mismatch history and compare each step's value with the one before it. The run is behaving if the data mismatch goes down. If it rises, check first that the names in `data`, `parameter` and `positions` match your setup, then that `radius` is not far too small for your grid, then try the `"hard"` taper.

When it goes down, continue the run:

```bash
uv run apex resume path/to/run_dir
```

`apex resume` also accepts `--max-steps`. To ask a running run to stop at its next checkpoint, use `apex stop` with the run directory; `apex resume` continues it later.

### Check that the localization took effect

Add a `diagnostics` switch to the localization section. It saves the taper even if `[output]` does not list it, and it overrides `[output]` diagnostics for this plugin:

```toml
[method]
name = "lm_enrml"

[method.strategy]
name = "approx"

[method.localization]
name = "adaptive"
diagnostics = { taper = true, max_mb = 100, every = 2 }
```

Here `max_mb` is the size limit per item and step in MB (larger items are skipped), and `every = 2` saves diagnostics at every second iteration. The taper is written to `checkpoints/diagnostics_<k>.npz` in the run directory, and the run logs the resulting diagnostics plan and warns if a plugin switch contradicts `[output]`. To see the effect on the fit, run `apex summary` on the localized run and on an unlocalized one, and compare the data mismatch at each step:

```bash
uv run apex summary path/to/localized_run path/to/unlocalized_run
```

### Two entries that do not overlap

Each entry below is narrowed to a different variable, so they never apply to the same target. Replace `"pressure"` and `"saturation"` with variable names from the `[state]` section of your own configuration.

```toml
[method]
name = "lm_enrml"

[method.strategy]
name = "approx"

[method.localization]
name = "distance_entries"

[method.localization.options]
grid = [40, 40, 10]

[[method.localization.options.entries]]
parameter = "pressure"
taper = "gaspari_cohn"
position = [20, 20, 5]
radius = 8
z_range = 2
anisotropy = [2, 0]

[[method.localization.options.entries]]
parameter = "saturation"
taper = "furrer_bengtsson"
position = [10, 30, 3]
radius = 5
```

### When entries overlap

A later entry replaces an earlier one for the (data, time, variable) it names. Because `"*"` matches everything, an entry that leaves `data`, `time` or `parameter` at the default names every data type, time or variable, and so can replace an earlier entry for them. To keep the outcome predictable, narrow each entry as in the example above, and when you do overlap on purpose, put the general entry first and the specific one after it.

## Pitfalls

- **Positions are 1-based.** The first cell is `[1, 1, 1]`, not `[0, 0, 0]`.
- **`adaptive` and `adaptive_prior` are the same plugin.** Do not expect them to differ.
- **A large variable can make the universal threshold strict.** If almost nothing is kept, use the default fixed threshold, lower `threshold_scale`, or list the affected variables in `unlocalized`.
- **A fixed threshold takes no `threshold_scale`.**
- **`cutoff` alone means something different in `adaptive_projected`.** There it multiplies `sigma`; write `threshold` explicitly.
- **`frozen` variables are not updated at all.** Do not also list them in `unlocalized`.
- **Anisotropy widens the reach along `j`.** A ratio of 2 doubles it.
- **`z_range` takes two kinds of value.** Use the string `"all"` or an integer. It exists only in `distance_entries` entries.
- **`import` needs a file.** Set `taper_file`, with the path relative to the folder of the configuration file.
- **Always set `taper` in an entry.** It has no default.
- **Required options.** `distance_entries` needs `grid` and `entries`; `distance` needs `grid`, `positions` and `radius`.
- **Unknown options are errors.** All six plugins reject options they do not know.
- **Do not set supplied values.** `block_sizes` and `variable_names` come from APEX.
- **Names must match.** Values for `data`, `parameter`, `unlocalized`, `frozen` and the keys of `positions` that match nothing in your setup will not localize what you intend. With `distance`, a missing well stops the run unless `unlisted = "zero"`.
- **Do not combine `adaptive_rows` with a localization.** It is not passed one.
- **Do not combine `approx` with `sensitivities` and a localization.**
- **`rlmmac` and `local_rlmmac` do not go with `es`, `esmda` or `gn_enrml`.** Use them with `gies` or `lm_enrml`, or use `approx`.
- **Do not confuse the plugin families.** `rlmmac` exists both as an update strategy and as a damping scheme; `state`, `prior` and `run` belong to other registries.
- **Resume with the same taper settings.** For `adaptive` and `adaptive_prior`, keep `taper_storage` and `block_rows` unchanged when you resume.

## What to read next

- The [update strategies page](update_strategies.md), for which strategy goes with which method.
- `apex plugins` lists every plugin with its options; add `--json` for full descriptions.
- `apex schema` prints the JSON Schema of a configuration kind. Its argument `kind` is one of `history_match` (the default), `prediction`, `study`, `optimization`, `optimization_study` or `service`.
- `apex summary` takes run directories, or folders holding runs, and reports every metric at every step. `--output` writes the Markdown (and a CSV next to it) to a file; `--title` sets the title.
- `apex report` prints the data mismatch history and performance metrics. It takes the directory of a run, a prediction or an optimization. `--plots` also writes the result figures (PNG and PDF); it is off by default, and `--no-plots` turns it off. `--output` sets the figures' directory (default `RUN_DIR/report`) and `--font-size` their font size in points (default 12).
- `apex predict` forecasts the ensembles of a history-matching run beyond history, from a prediction configuration (`prediction:prediction`, the `[prediction]` section). It takes the configuration file and, like `apex run`, a `--progress` or `--no-progress` switch.
- The configuration sections of a history-matching run that sit next to `[method]` (`history_match:method`): `[observations]` (`history_match:observations`) and `[output]` (`history_match:output`), which controls which results and diagnostics are saved.
- The [configuration reference](../../reference/configuration/history_match.md), for the rest of a run configuration.
