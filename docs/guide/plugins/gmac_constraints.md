---
audience: public
items:
  - cli:apex plugins
  - cli:apex report
  - cli:apex resume
  - cli:apex run
  - cli:apex stop
  - config:history_match:method
  - plugin:damping_schemes:lm
  - plugin:damping_schemes:rlmmac
  - plugin:gmac_constraint_metrics:log_barrier
  - plugin:gmac_constraint_metrics:log_channel
  - plugin:gmac_constraints:box
  - plugin:gmac_constraints:histogram
  - plugin:gmac_constraints:linear
  - plugin:gmac_constraints:tv
  - plugin:gmac_transforms:tv
  - plugin:methods:chop
  - plugin:methods:es
  - plugin:methods:esmda
  - plugin:methods:gies
  - plugin:methods:gn_enrml
  - plugin:methods:lm_enrml
  - plugin:methods:multilevel_esmda
  - plugin:simulators:linear
  - plugin:surrogate_designs:run
  - plugin:update_strategies:gmac
  - plugin:update_strategies:hybrid
  - plugin:update_strategies:rlmmac
---

# Gmac constraints

The `gmac_constraints` registry holds four constraint plugins: `box`, `histogram`, `linear` and `tv`. Each one states a condition that your variables should satisfy. The `gmac` update strategy takes them in its `constraints` option (C-GIES's soft constraints).

## Goal

A soft constraint is not a hard restriction. It enters the `gmac` update as an extra term that pulls the ensemble towards the condition, so members can still violate it. The constraint's `metric` shapes that pull and its `weight` scales it.

By the end of this lesson you will be able to:

- pick the constraint plugin for a condition you want to impose;
- write the options of `box`, `histogram`, `linear` and `tv` in TOML;
- combine constraints in one run;
- check how well the conditions are met;
- avoid the common mistakes.

## Prerequisites

- You have a run configuration in TOML, the file you pass to `apex run`.
- You know the names of the variables to constrain: state variables, or properties that have a parameterization.
- Its `[method]` section (`history_match:method`) uses the method `gies` or `lm_enrml`. A method is the ensemble algorithm that drives the run.
- Its update strategy, set in `[method.strategy]`, is `gmac`. A strategy is the way each update is computed.
- For `linear`, you need an `.npz` file holding the linear system. For `histogram`, you need a reference array (`.npy` or `.npz`) or a list of target counts.

## How an entry is written

Each entry of `constraints` has these parts:

- `function`: one of the four plugins, as `{ name, options }`;
- `metric` (optional): `{ name, options }` from the `gmac_constraint_metrics` registry;
- `weight`: how strongly the entry counts, written with one of two rules.

| Plugin | Condition | Kind |
| --- | --- | --- |
| `box` | `lower <= x <= upper` for each variable | inequality |
| `histogram` | the histogram of a variable equals a reference one | equality |
| `linear` | `A x - b` | equality or inequality, set by `kind` |
| `tv` | the total variation of gridded variables vanishes | equality |

### The weight

| Rule | Written as | What the number does |
| --- | --- | --- |
| `trace` | `{ rule = "trace", w = 0.5 }` | `w` is a relative factor: the weight is scaled using the trace (the sum of the diagonal) of the matrices in the update |
| `fixed` | `{ rule = "fixed", value = ... }` | `value` sets the weight directly |

With the default metrics, a larger number gives a stronger pull. A reasonable way to start is the `trace` rule with `w = 0.5`, as in the worked example. This is a starting point to tune, not a default. Check the result, then raise `w` if the violation is too large, or lower it if the fit to the data suffers. With `fixed`, a suitable `value` depends on the scale of your problem. [GMAC and C-GIES](../../gmac.md) explains the weight rules.

## The default metric

If you leave out a constraint's `metric`, the default depends on the kind of condition:

- **Inequalities** use `log_barrier`, the barrier `D(x) = -sum log(x + a)` with `x = -h >= 0`, where the condition is written `h <= 0`. Its option `a` defaults to `0.1`.
- **Equalities** use `log_channel`, `D(x) = sum log(|x| + b)`. Its options are `b` (default `0.1`), `epsilon` (default `0.001`; used by the `paper` curvature) and `curvature` (`absolute_hessian`, the default, `absolute_trace` or `paper`).

The `gmac` strategy also has a metric of its own, separate from the constraints. It is the regularisation: the part of the update that keeps each step from going too far. The options `terms` (a list of metric terms) and `code` (a shorthand for such a list) choose it. If you set neither, it is the identity, written `code = "100"`, which is the `rlmmac` update.

For constraints you do not need to set `metric`, `terms` or `code`. Keep the defaults for a first run.

## Steps

1. Choose the condition from the table above.
2. List the plugins with their options to check the exact names. Add `--json` for the full descriptions as JSON.

```bash
uv run apex plugins
uv run apex plugins --json
```

3. Write the plugin's options, using the tables below. The four plugins reject unknown options, so a misspelled option name is an error.
4. Add the entry, with its `weight`, to the `constraints` of the `gmac` strategy.
5. Start the run with `uv run apex run` followed by the path of your configuration file.
6. Check how well the final ensemble meets each condition, and adjust the weight if needed.

### `box`

| Option | Type | Default | Meaning |
| --- | --- | --- | --- |
| `bounds` | table of `variable = [lower, upper]` | required | bounds of each variable |

### `histogram`

| Option | Type | Default | Meaning |
| --- | --- | --- | --- |
| `variable` | string | required | the constrained variable |
| `range` | list of numbers | required | `[low, high]` of the bins |
| `bins` | integer | `50` | number of bins |
| `reference_file` | path or null | `null` | an `.npy`, or an `.npz` with the variable's array (e.g. the truth), whose histogram is the target |
| `counts` | list of numbers or null | `null` | or the target counts per bin |

Give the target as `reference_file` or as `counts`. With `counts`, give one number per bin, made with the same `bins` and `range`.

### `linear`

| Option | Type | Default | Meaning |
| --- | --- | --- | --- |
| `matrix_file` | path | required | an `.npz` file with the system |
| `kind` | `"equality"` or `"inequality"` | `"equality"` | `A x - b = 0` or `A x - b <= 0` |
| `variables` | list of strings or null | `null` | the variables `A` acts on, stacked in this order; default all |

The file holds `matrix` of shape `(n_c, n)` and, optionally, `rhs` of shape `(n_c,)`, which is `b` (zeros if absent). Here `n_c` is the number of constraints and `n` the total number of values in the stacked variables.

### `tv`

| Option | Type | Default | Meaning |
| --- | --- | --- | --- |
| `variables` | list of strings or null | `null` | the gridded variables; default every one with a grid |

## Worked example

This example uses all four plugins. The variable names, bounds, counts and weights are placeholders, so replace them with your own.

- `temperature` stays between 250 and 320 (`box`).
- The histogram of `porosity` matches target counts in 10 bins (`histogram`). The counts add up to 100, which suits a variable with 100 values inside `range`.
- A linear inequality limits `rate_a` (1 value) and `rate_b` (2 values) (`linear`).
- The total variation of the gridded variable `field` is pushed towards zero (`tv`).

For the linear part, the stacked vector is `x = [rate_a, rate_b[0], rate_b[1]]`, so `n = 3` and the matrix has three columns. The two rows below state `rate_a + rate_b[0] <= 10` and `rate_b[0] + rate_b[1] <= 12`. This Python code writes the file:

```python
import numpy as np

matrix = np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0]])  # shape (2, 3)
rhs = np.array([10.0, 12.0])  # shape (2,)
np.savez("system.npz", matrix=matrix, rhs=rhs)
```

The TOML below is the method part of a run configuration. Put it into your own file, which also holds the rest of your problem.

```toml
[method]
name = "gies"

[method.strategy]
name = "gmac"

[[method.strategy.options.constraints]]
function = { name = "box", options = { bounds = { temperature = [250.0, 320.0] } } }
weight = { rule = "trace", w = 0.5 }

[[method.strategy.options.constraints]]
function = { name = "histogram", options = { variable = "porosity", range = [0.0, 0.4], bins = 10, counts = [2, 5, 10, 18, 25, 18, 10, 6, 4, 2] } }
weight = { rule = "trace", w = 0.5 }

[[method.strategy.options.constraints]]
function = { name = "linear", options = { matrix_file = "system.npz", kind = "inequality", variables = ["rate_a", "rate_b"] } }
weight = { rule = "trace", w = 0.5 }

[[method.strategy.options.constraints]]
function = { name = "tv", options = { variables = ["field"] } }
weight = { rule = "trace", w = 0.5 }
```

Keep only the entries you need. If your run uses a localization, the constraint terms are tapered too; `localize_constraints = false` tapers only the data's terms.

### Run it and look at the results

Start the run with `uv run apex run <config.toml>`, where `<config.toml>` is your file. Progress is shown on standard error; `--no-progress` turns it off, and `--max-steps` stops after that many analysis steps.

The other run commands take `<run_dir>`, the directory of the run you started with `apex run`. Replace the placeholder with the path to that folder:

- `uv run apex stop <run_dir>` (`apex stop`) asks a running run to stop at its next checkpoint.
- `uv run apex resume <run_dir>` (`apex resume`) continues a stopped or interrupted run from its last checkpoint.
- `uv run apex report <run_dir>` (`apex report`) prints the data mismatch history and performance metrics. `--plots` also writes figures.

### Check the constraints

`apex report` shows how well the run fits the data. To see how well it meets your conditions, take the final ensemble of each constrained variable from the run's results and measure the violation yourself. In the functions below, each array has one column per member (shape `(values, members)`).

```python
import numpy as np


def box_violation(x, lower, upper):
    # fraction of each member's values outside the bounds
    return np.mean((x < lower) | (x > upper), axis=0)


def histogram_violation(x, counts, value_range):
    # total difference in counts per member; values outside the range are not counted
    return np.array(
        [
            np.abs(np.histogram(m, bins=len(counts), range=value_range)[0] - counts).sum()
            for m in x.T
        ]
    )


def linear_violation(x, matrix, rhs):
    # largest excess over A x <= b per member (0 means satisfied)
    return np.maximum(matrix @ x - rhs[:, None], 0.0).max(axis=0)
```

For an equality `linear` constraint, look at `np.abs(matrix @ x - rhs[:, None])` instead. For `tv`, a simple measure on your grid is the sum of the absolute differences between neighbouring cells of each member.

Compare these numbers with those of the prior ensemble, or of a run without the constraint. If a condition is still violated too much, raise that entry's `w` and run again. Then check in `apex report` that the data mismatch is still acceptable.

## Pitfalls

- **Missing required options.** `box` needs `bounds`, `histogram` needs `variable` and `range`, and `linear` needs `matrix_file`.
- **No histogram target.** `reference_file` and `counts` both default to `null`, so set one.
- **Wrong `kind`.** `linear` defaults to `"equality"`. Set `"inequality"` if you mean `A x - b <= 0`.
- **Wrong column order.** The columns of `matrix` follow the stacked `variables`, so list them explicitly.
- **Similar names.** The `linear` constraint is not the `linear` plugin of `simulators`. The `tv` constraint is not the `tv` plugin of `gmac_transforms`, which takes first differences along grid axes. The `run` plugin of `surrogate_designs` is not the command `apex run`.
- **Two meanings of `rlmmac`.** As an update strategy, `rlmmac` is the alternative to `gmac` and is set in `[method.strategy]`. As a damping scheme, `rlmmac` controls how the damping of the update steps changes and is set as `damping` in `[method]`. It is already the default for `gies`, and `lm_enrml` defaults to `lm`. You do not need to set either for constraints.
- **An unsupported method.** See the table below. To use constraints, set `[method] name` to `gies` or `lm_enrml`.

| Method | What it is | With `gmac` |
| --- | --- | --- |
| `gies` | iterative smoother with damped updates | supported |
| `lm_enrml` | iterative smoother with Levenberg-Marquardt damping | supported |
| `es` | one update with all the data | not supported |
| `esmda` | ES-MDA with a fixed inflation schedule | not supported |
| `gn_enrml` | iterative smoother with Gauss-Newton steps | not supported |
| `chop` | wraps a method and estimates localization and gain hyper-parameters | not supported: it needs the `rlmmac` strategy |
| `multilevel_esmda` | ES-MDA on an ensemble split over fidelity levels | not supported: it runs only the `hybrid` strategy |

## What to read next

- [GMAC and C-GIES](../../gmac.md), for metrics, weights and how constraints enter the update.
- [Update strategies](../../update_strategies.md), for `gmac`, `rlmmac` and `hybrid`.
