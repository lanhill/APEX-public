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
- run it, read the data mismatch and check the constraints;
- avoid the common mistakes.

## Prerequisites

- You have a run configuration in TOML, the file you pass to `apex run`.
- You know the names of the variables to constrain. These are state variables (the values the method updates) or, if your setup has a parameterization, the names of properties. A parameterization describes the model's properties through the state variables. Without one, use the state variables' names.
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
| `linear` | `A x - b = 0` or `A x - b <= 0` | equality or inequality, set by `kind` |
| `tv` | the total variation of gridded variables vanishes | equality |

### The weight

| Rule | Written as | What the number does |
| --- | --- | --- |
| `trace` | `{ rule = "trace", w = 0.5 }` | `w` scales a weight that is computed from the traces of the matrices (the sums of their diagonals) |
| `fixed` | `{ rule = "fixed", value = 1.0 }` | `value` is the weight you set directly |

With a positive number and the default metrics, a larger number is meant to pull harder towards the condition. Start with `trace`, as the examples here do. Then raise `w` if the condition is violated too much, or lower it if the data fit suffers. The numbers on this page are placeholders to tune, not defaults. [GMAC and C-GIES](../../gmac.md) explains the weight rules.

## The default metric

If you leave out a constraint's `metric`, the default depends on the kind of condition:

- **Inequalities** use `log_barrier`, the barrier `D(x) = -sum log(x + a)` with `x = -h >= 0`, where the condition is written `h <= 0`. Its option `a` defaults to `0.1`.
- **Equalities** use `log_channel`, `D(x) = sum log(|x| + b)`. Its options are `b` (default `0.1`), `epsilon` (default `0.001`; used by the `paper` curvature) and `curvature` (`absolute_hessian`, the default, `absolute_trace` or `paper`).

The `gmac` strategy also has a metric of its own, the regularisation, which is separate from the constraints. The options `terms` (a list of metric terms) and `code` (a shorthand for such a list) choose it. If you set neither, it is the identity, written `code = "100"`, which is the `rlmmac` update.

For a first run with constraints, leave `metric`, `terms` and `code` unset.

## Steps

1. Choose the condition from the table above.
2. List the plugins with their options to check the exact names (`apex plugins`). Add `--json` for the full descriptions as JSON.

```bash
uv run apex plugins
uv run apex plugins --json
```

3. Write the plugin's options, using the tables below. The four plugins reject unknown options, so a misspelled option name is an error.
4. Add the entry, with its `weight`, to the `constraints` of the `gmac` strategy.
5. Start the run.
6. Read the data mismatch with `apex report`.
7. Check the constraints on your results.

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

The condition is `counts(x) - counts_ref = 0`, so it compares numbers of values, not proportions. Make your `counts` add up to the number of values of the variable that you expect inside `range`. If you have proportions, multiply them by that number. For the same reason, use a reference array with as many values as the variable.

To use a reference file, save the array in the `.npz` under the variable's name. Here `truth` is your own array of reference values, filled with sample numbers:

```python
import numpy as np

truth = np.linspace(0.05, 0.35, 100)
np.savez("truth.npz", porosity=truth)
```

```toml
[method]
name = "gies"

[method.strategy]
name = "gmac"

[[method.strategy.options.constraints]]
function = { name = "histogram", options = { variable = "porosity", range = [0.0, 0.4], bins = 10, reference_file = "truth.npz" } }
weight = { rule = "trace", w = 0.5 }
```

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

Keep only the entries you need.

### With a localization

A localization limits which data act on which values in an update, by scaling down (tapering) their influence. You choose it with `localization` in `[method]`. The `gmac` strategy then tapers the constraint terms too, each with its own taper. To taper only the data's terms, set `localize_constraints = false` in `[method.strategy.options]`:

```toml
[method]
name = "gies"
localization = "adaptive"

[method.strategy]
name = "gmac"

[method.strategy.options]
localize_constraints = false

[[method.strategy.options.constraints]]
function = { name = "box", options = { bounds = { temperature = [250.0, 320.0] } } }
weight = { rule = "trace", w = 0.5 }
```

### Run it and look at the results

Start the run (`apex run`), replacing `<config.toml>` with the path of your configuration file:

```bash
uv run apex run <config.toml>
```

Progress is shown on standard error; `--no-progress` turns it off, and `--max-steps` stops after that many analysis steps.

In the commands below, replace `<run_dir>` with the directory of the run you started:

```bash
uv run apex stop <run_dir>
uv run apex resume <run_dir>
uv run apex report <run_dir>
uv run apex report <run_dir> --plots
```

- `apex stop` asks a running run to stop at its next checkpoint.
- `apex resume` continues a stopped or interrupted run from its last checkpoint.
- `apex report` prints the data mismatch history and performance metrics. `--plots` also writes figures (PNG and PDF) to `<run_dir>/report`. Use `--output` to choose another directory and `--font-size` to set the figures' font size (default 12 points).

The data mismatch measures how far the simulated data are from the observed data. A lower value means a closer fit. To see what the constraints cost in data fit, compare it with that of a run without them.

## Check the constraints

A good data mismatch does not show that the conditions hold, and soft constraints can be violated. Check them yourself on the values of your results. The script below uses the conditions of the worked example. Its sample arrays stand for one ensemble member, so replace them with your own values.

```python
import numpy as np

temperature = np.array([260.0, 300.0, 325.0])
porosity = np.linspace(0.05, 0.35, 100)
x = np.array([4.0, 5.0, 6.0])  # [rate_a, rate_b[0], rate_b[1]]
field = np.array([[1.0, 1.0], [1.0, 2.0]])

# box: a positive number is the largest violation of the bounds
print(np.maximum(250.0 - temperature, temperature - 320.0).max())

# histogram: differences from the target counts, zero when matched
target = np.array([2, 5, 10, 18, 25, 18, 10, 6, 4, 2])
counts, _ = np.histogram(porosity, bins=10, range=(0.0, 0.4))
print(counts - target)

# linear inequality: positive entries are violated rows
matrix = np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0]])
rhs = np.array([10.0, 12.0])
print(matrix @ x - rhs)

# variation: sum of absolute neighbour differences, smaller is smoother
print(sum(np.abs(np.diff(field, axis=a)).sum() for a in range(field.ndim)))
```

These are simple checks of your own, meant for comparing runs. Make them on the same members of a run with and without the constraints. If the violation has not fallen enough, raise that entry's weight and run again.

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
