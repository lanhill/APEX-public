---
audience: public
items:
  - cli:apex plugins
  - cli:apex resume
  - cli:apex run
  - cli:apex stop
  - config:history_match:method
  - plugin:damping_schemes:rlmmac
  - plugin:gmac_constraint_metrics:l1sq
  - plugin:gmac_constraints:tv
  - plugin:gmac_norms:l1sq
  - plugin:gmac_norms:l2sq
  - plugin:gmac_transforms:histogram_entropy
  - plugin:gmac_transforms:identity
  - plugin:gmac_transforms:state
  - plugin:gmac_transforms:tv
  - plugin:methods:chop
  - plugin:methods:es
  - plugin:methods:esmda
  - plugin:methods:gies
  - plugin:methods:gn_enrml
  - plugin:methods:lm_enrml
  - plugin:methods:multilevel_esmda
  - plugin:surrogate_designs:run
  - plugin:update_strategies:gmac
---

# Gmac transforms

The `gmac` update strategy builds its step metric from terms. A step metric is a matrix that sets how strongly the analysis step is held back in each direction. Each term takes a quantity from the ensemble state (the **transform**), measures it (the **norm**) and gives it a **weight**. The `gmac_transforms` registry holds the four transforms: `state`, `identity`, `tv` and `histogram_entropy`.

## Goal

By the end of this page you will know what each transform computes, how to choose a norm and a weight for it, and how to run a configuration that uses them.

## Prerequisites

- A working APEX installation.
- A TOML run configuration that already runs. You will change only its method settings and keep every other section. In the file, look for the `[method]` header and the headers that start with `[method.`. The name `history_match:method` refers to this same part; you do not type it in the file.
- The `gies` or `lm_enrml` method. See [which methods work](#which-methods-work).
- The names of the state variables you want to transform. The example uses `PORO` and `PERMX`; replace them with your own.
- For `tv`: variables that live on a grid.

## The four transforms

| Plugin | What it produces | Options |
|---|---|---|
| `state` | The raw state, or some of its variables | `variables` |
| `identity` | The "I term": the ensemble-whitened state | none |
| `tv` | First differences along each grid axis, per variable, stacked | `variables`, `scale_per_variable` |
| `histogram_entropy` | A histogram's count-weighted entropy in each bin, per variable | `variables`, `bins`, `ranges` |

**`state`** only selects variables. The term's norm does the penalizing. With the `l1sq` norm it corresponds to the l₁² term on `m` in the MATLAB routine `RLM_MAC_L1`.

**`identity`** gives the whitened state, explained in the next section.

**`tv`** describes spatial change: how values differ along each grid axis. Its output holds the differences for all axes and variables in one stack, so it is not one value per cell.

**`histogram_entropy`** describes the distribution of values rather than their positions. It sorts each variable's values into `bins` intervals and gives one entropy number per interval, weighted by the count in it. The output therefore has `bins` numbers per variable: two variables with 50 bins give 100 numbers for each member. The bins are the same for every member and for the ensemble mean, so their differences compare like with like.

## What "whitened" and the I term mean

State variables can differ widely in size and spread, and they can vary together across the ensemble. **Whitening** expresses the members' deviations relative to the ensemble's own spread, so that the transformed directions are on an equal footing. In symbols, `S_Sᵀ S_S = I_N`, where `S_S` is the transformed ensemble matrix, `N` is the number of members and `I_N` is the `N` by `N` identity matrix.

The **I term** is the paper's name for the term built on this whitened state. In `gmac` it is the `identity` transform, which has no options.

You can describe the terms in two ways: with a list, `terms`, or with `code`, which is the paper's shorthand string (for example `"10100"`) used instead of `terms`. [GMAC and C-GIES](../../gmac.md) explains the shorthand. If you give neither, `gmac` uses one `identity` term with the `l2sq` norm, written `code = "100"`. This is the metric of the `rlmmac` update strategy.

## Transform option defaults

| Option | Transforms | Type | Default |
|---|---|---|---|
| `variables` | `state`, `histogram_entropy` | list of strings | all state variables |
| `variables` | `tv` | list of strings | every variable with a grid |
| `scale_per_variable` | `tv` | boolean | `false` |
| `bins` | `histogram_entropy` | integer | `100` |
| `ranges` | `histogram_entropy` | table of `[low, high]` per variable | range of the ensemble and its mean at each update |

With `scale_per_variable = true`, each variable's differences are divided by their ensemble RMS, so that no variable dominates because of its units. In `ranges`, the keys are variable names. With a fixed range, values outside it fall in the first or last bin.

## Choosing a norm

The norm turns a transform's output into a part of the metric. Its Hessian (the matrix of second derivatives) determines which directions that part holds back. Both norms come from the `gmac_norms` registry.

| Norm | What it measures | Effect on the metric | When to pick it |
|---|---|---|---|
| `l2sq` | Sum of squares, ‖x‖₂² | Hessian `2I`: every component counts alike, and the metric is the same for every member | Start here. It is what the default metric uses |
| `l1sq` | Square of the sum of absolute values, ‖x‖₁² | Built from the signs of each member's values, so it differs between members and has a single direction (rank one) per member | When you want the l₁² penalty, as in `RLM_MAC_L1` |

## Choosing a weight

The weight says how much a term counts compared with the data. You choose one of two rules:

- `{ rule = "fixed", value = ... }`: you give the weight as a number.
- `{ rule = "trace", alpha = ... }`: you give the coefficient `alpha` of the trace rule.

The numbers in the example below only show the syntax; they are not tuned recommendations. For the trace formula, and so for what a given `alpha` means, see [GMAC and C-GIES](../../gmac.md).

## Which methods work

Use `gmac` with `gies` or `lm_enrml`. It needs a forecast at the mean state, which these methods make.

These methods cannot use `gmac`:

- `es` and `esmda`, which do not make that forecast.
- `gn_enrml`, because it runs at zero damping, which would leave the step unregularised.
- `chop`, which needs the `rlmmac` update strategy.
- `multilevel_esmda`, which runs the hybrid strategy only.

`rlmmac` names two different plugins. The `rlmmac` **strategy** is set under `[method.strategy]`. The `rlmmac` **damping scheme** is set with `damping`. Setting `damping = "rlmmac"` does not give `chop` the strategy it needs.

## Steps

1. Pick the quantity: raw (`state`), whitened (`identity`), spatial differences (`tv`) or value distribution (`histogram_entropy`).
2. Add one `[[method.strategy.options.terms]]` table per term, with `transform`, `norm` and `weight`.
3. Set only the transform options you need.
4. Check the options your installation accepts with `apex plugins`:

```bash
uv run apex plugins
```

For the full descriptions as JSON:

```bash
uv run apex plugins --json
```

5. Replace the method settings of your configuration and do a one-step trial run (below).

## Worked example

These method settings use all four transforms. They run `gies` for up to 10 iterations with the `rlmmac` damping scheme, which is the GIES default.

```toml
[method]
name = "gies"
max_iterations = 10
damping = "rlmmac"

[method.strategy]
name = "gmac"

[[method.strategy.options.terms]]
transform = { name = "identity" }
norm = { name = "l2sq" }
weight = { rule = "trace", alpha = 1.0 }

[[method.strategy.options.terms]]
transform = { name = "state", options = { variables = ["PORO", "PERMX"] } }
norm = { name = "l1sq" }
weight = { rule = "fixed", value = 0.5 }

[[method.strategy.options.terms]]
transform = { name = "tv", options = { variables = ["PORO", "PERMX"], scale_per_variable = true } }
norm = { name = "l2sq" }
weight = { rule = "fixed", value = 0.5 }

[[method.strategy.options.terms]]
transform = { name = "histogram_entropy", options = { variables = ["PORO", "PERMX"], bins = 50, ranges = { PORO = [0.1, 0.4], PERMX = [6.0, 8.0] } } }
norm = { name = "l2sq" }
weight = { rule = "fixed", value = 0.5 }
```

In the commands below, replace `path/to/config.toml` with your own configuration file that holds these settings. First use `apex run` to stop after one analysis step:

```bash
uv run apex run path/to/config.toml --max-steps 1
```

Progress is shown on standard error by default: bars on a terminal, timestamped lines otherwise. Check that the run gets through the analysis step without a configuration or plugin error.

Continue that run with `apex resume`. It takes the directory of the run, not the configuration file, so replace `path/to/run_dir` with the directory of the run you just started:

```bash
uv run apex resume path/to/run_dir
```

To run without a step limit from the start:

```bash
uv run apex run path/to/config.toml
```

To ask a running run to stop at its next checkpoint, use `apex stop` from another terminal, with the same run directory. `apex resume` continues it later.

```bash
uv run apex stop path/to/run_dir
```

## If the run stops too early

These terms explain when a run stops:

- A **trial** is a proposed update of the ensemble.
- The **data mismatch** measures how far the simulated data are from the observed data.
- An **accepted trial** improves the mean data mismatch. A worse trial is rejected.
- The **damping** is a number that holds the step back: more damping gives a more cautious step. The `rlmmac` damping scheme raises it after a rejected trial and, by default, lowers it after an accepted one.

With the `rlmmac` damping scheme, the run counts as converged at the first improving trial that changes the mean data mismatch by a relative amount below `data_mismatch_tolerance` (default `0.01`, that is, 1 %). The run can then end well before `max_iterations`.

With `confirm_convergence = true`, such a small improvement stops the run only when the damping is at its `minimum` or the previous accepted trial was small too. To set it, replace the line `damping = "rlmmac"` with a `[method.damping]` table:

```toml
[method]
name = "gies"
max_iterations = 10

[method.damping]
name = "rlmmac"
options = { confirm_convergence = true }

[method.strategy]
name = "gmac"
```

This short example leaves out `terms`, so it uses the default metric. Keep your own `[[method.strategy.options.terms]]` tables when you make the change.

`lm_enrml` uses the `lm` damping scheme by default, not `rlmmac`. It also stops after `max_inner_iterations` rejected trials in a row (default `10`).

## Pitfalls

- **Passing options to `identity`.** It defines none, so any option is rejected.
- **Misspelled option names.** Unknown options are rejected, for example `bin` instead of `bins`.
- **Wrong types.** Write `bins = 50`, not `bins = "50"`, and give `variables` as a list.
- **Using `tv` on a variable without a grid.** It works on gridded variables only.
- **Setting `variables` in the wrong place.** With `terms`, set it in each transform's options. The strategy's own `variables` option is for the TV and histogram terms of the `code` shorthand.
- **Dropping the `identity` term.** The default of the strategy's `metric_energy` option then changes from off to 0.99, so that the smallest eigenvalues do not dominate the step.
- **Confusing similar names.** The `tv` constraint in `gmac_constraints` (total variation equal to zero) is not the `tv` transform. The `l1sq` metric in `gmac_constraint_metrics` is not the `l1sq` norm. The `run` plugin in `surrogate_designs` is unrelated to `apex run`.

## What to read next

- [GMAC and C-GIES](../../gmac.md), for the weights, the `code` shorthand and the constraints.
- [Update strategies](update_strategies.md), for the other `gmac` options: `energy`, `form`, `metric_floor`, `metric_energy`, `constraints` and `localize_constraints`.
