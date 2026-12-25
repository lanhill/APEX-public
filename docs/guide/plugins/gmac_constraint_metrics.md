---
audience: public
items:
  - cli:apex plugins
  - cli:apex resume
  - cli:apex run
  - cli:apex schema
  - config:history_match:method
  - plugin:gmac_constraint_metrics:l1sq
  - plugin:gmac_constraint_metrics:log_barrier
  - plugin:gmac_constraint_metrics:log_channel
  - plugin:gmac_constraint_metrics:quadratic
  - plugin:gmac_constraints:box
  - plugin:gmac_constraints:histogram
  - plugin:gmac_norms:l1sq
  - plugin:methods:gies
  - plugin:objectives:quadratic
  - plugin:surrogate_designs:run
  - plugin:update_strategies:gmac
---

# Gmac constraint metrics

## Goal

The `gmac_constraint_metrics` registry holds four plugins: `quadratic`, `l1sq`, `log_barrier` and `log_channel`. Each defines a function `D(x)` of a constraint residual `x`, used by the `gmac` update strategy for its soft constraints. After this lesson you will know what each plugin computes, which options it takes, when to choose it, and how to put it in a configuration and run it.

The metrics are C-GIES's: X. Luo and W. C. Cruz (2022). Data assimilation with soft constraints (DASC) through a generalized iterative ensemble smoother. *Computational Geosciences* 26(3), 571–594. [doi:10.1007/s10596-022-10137-7](https://doi.org/10.1007/s10596-022-10137-7)

| Plugin | `D(x)` | Choose it for |
|---|---|---|
| `log_barrier` | `-sum log(x + a)` | inequalities (the default for them) |
| `log_channel` | `sum log(\|x\| + b)` | equalities (the default for them) |
| `quadratic` | `1/2 \|\|x\|\|^2` | a "perfect measurement": an equality scored by least squares, like data with an exact value |
| `l1sq` | `\|\|x\|\|_1^2` | an equality scored by the total absolute mismatch |

Two other registries reuse these names: `gmac_norms` has its own `l1sq`, and `objectives` has its own `quadratic`. This page covers only `gmac_constraint_metrics`.

## Prerequisites

- A constraint is written as a function `h` of the state. The residual `x` is the vector the metric scores:
  - **Equality** (`h = 0`): `x = h`. For the `histogram` constraint, `h` is `counts(x) - counts_ref`, the difference between your histogram and the reference one. `x = 0` means the constraint holds.
  - **Inequality** (`h <= 0`): `x = -h`, and `x >= 0` means the constraint holds. For the `box` constraint, `h = [lower - x; x - upper]`. With `lower = 100`, `upper = 15000` and a value of `500`, `h = (-400, -14500)` and the residual is `(400, 14500)`.
- A history-match case you can run. The snippets below contain only its `[method]` section.
- You run `apex` from the APEX folder with `uv run`. To list the plugins and their options:

```bash
uv run apex plugins
```

For full descriptions as JSON:

```bash
uv run apex plugins --json
```

## Steps

### 1. Pick the plugin

If you leave out `metric` on a constraint, an inequality gets `log_barrier` and an equality gets `log_channel`, with their default option values. Set `metric` only to choose another plugin or change an option.

`quadratic`, `l1sq` and `log_channel` are all aimed at equalities. They differ in how hard they pull on a residual entry, which is the size of the gradient:

- **`log_channel`, the ordinary choice** (for example, a histogram match). Its gradient is `sgn(x) / (|x| + b)`, so the pull is strongest on entries already near zero. With `b = 0.1`, an entry of `10` has a gradient of about `0.099`, and an entry of `0.1` has `5`.
- **`quadratic`, a perfect measurement.** Its gradient is `x`, so an entry of `10` is pulled 100 times harder than an entry of `0.1`. Use it when the target is an exact value and you want large misses corrected first, as in least-squares data fitting. For example, you have exact target counts per bin and a bin that is 10 cells off should weigh far more than one that is 1 cell off.
- **`l1sq`, total absolute mismatch.** Its gradient is `2 ||x||_1 sgn(x)`: every nonzero entry is pulled equally hard, whatever its size, and the pull grows with the total mismatch. For example, in a histogram match, use it when a bin off by 1 should be pushed as hard as a bin off by 20. Its Hessian `2 sgn(x) sgn(x)^T` has rank one, so it describes curvature along one direction only.

For inequalities use `log_barrier`. `quadratic` and `l1sq` are smallest at `x = 0`, so on an inequality they would also penalize values that satisfy it with room to spare.

### 2. Set the options

`quadratic` and `l1sq` have no options. The others have these:

| Plugin | Option | Type | Default | Values |
|---|---|---|---|---|
| `log_barrier` | `a` | number | `0.1` | keep it positive |
| `log_channel` | `b` | number | `0.1` | keep it positive |
| `log_channel` | `epsilon` | number | `0.001` | used by `curvature = "paper"` |
| `log_channel` | `curvature` | string | `absolute_hessian` | `absolute_hessian`, `absolute_trace`, `paper` |

**`a`** is the offset in `log_barrier` (the paper uses `0.1`). The logarithm is defined only for `x > -a`. An inequality violated by `a` or more falls outside that range, where `D(x)` has no value. Avoid this by starting from an ensemble that satisfies the constraint, or by choosing `a` larger than the largest violation you expect.

**`b` and `epsilon`** are the offsets of `log_channel` (the paper's scripts use `0.1` and `0.001`). A positive `b` keeps the logarithm's argument above zero at `x = 0`.

**`curvature`** selects how the Hessian (the matrix of second derivatives of `D`) becomes the metric, the matrix that shapes the step. The metric enters the update multiplied by a weight. The constraint's `weight` key (step 3) sets how strongly the constraint counts. `curvature` is a separate setting that decides which form of the Hessian is used and the sign of that multiplier:

- `absolute_hessian` (default): the Hessian's absolute value with a positive weight.
- `absolute_trace`: the negative Hessian with a positive weight. The result may become indefinite (not all curvature directions positive).
- `paper`: the negative Hessian with the paper's negative trace weight, that is, a weight from the trace rule taken with a minus sign.

Keep the default unless you are reproducing the paper or want one of the other behaviours.

### 3. Put the metric in the configuration

A metric is chosen per constraint, as the `metric` of an entry in the `gmac` strategy's `constraints`:

- `function` is the constraint itself, such as `histogram` or `box`.
- `weight` is either `{ rule = "trace", w = ... }` or `{ rule = "fixed", value = ... }`.
- The method, set in the `[method]` section (`history_match:method`), is `gies` here. The `gmac` strategy also works with `lm_enrml`.

You do not negate anything yourself: for an inequality, the metric receives `x = -h`.

An inequality with `log_barrier`:

```toml
[method]
name = "gies"

[method.strategy]
name = "gmac"

[[method.strategy.options.constraints]]
function = { name = "box", options = { bounds = { permx = [100.0, 15000.0] } } }
metric = { name = "log_barrier", options = { a = 0.1 } }
weight = { rule = "trace", w = 0.5 }
```

An equality with `log_channel`, its options written out at their defaults:

```toml
[method]
name = "gies"

[method.strategy]
name = "gmac"

[[method.strategy.options.constraints]]
function = { name = "histogram", options = { variable = "permx", range = [100.0, 15000.0], bins = 50, reference_file = "truth.npz" } }
metric = { name = "log_channel", options = { b = 0.1, epsilon = 0.001, curvature = "absolute_hessian" } }
weight = { rule = "trace", w = 0.5 }
```

`truth.npz` is a NumPy archive holding an array named after the variable, here `permx`. Its histogram is the target. You can write one with NumPy, for example `numpy.savez("truth.npz", permx=values)`, where `values` is your reference permeability array.

A perfect measurement with `quadratic`. This one gives the target `counts` directly, so it needs no file. Give one count per bin, and replace these numbers with counts that fit your grid:

```toml
[method]
name = "gies"

[method.strategy]
name = "gmac"

[[method.strategy.options.constraints]]
function = { name = "histogram", options = { variable = "permx", range = [100.0, 15000.0], bins = 5, counts = [10, 20, 40, 20, 10] } }
metric = { name = "quadratic" }
weight = { rule = "trace", w = 0.5 }
```

To score the same mismatch with `l1sq`:

```toml
[method]
name = "gies"

[method.strategy]
name = "gmac"

[[method.strategy.options.constraints]]
function = { name = "histogram", options = { variable = "permx", range = [100.0, 15000.0], bins = 5, counts = [10, 20, 40, 20, 10] } }
metric = { name = "l1sq" }
weight = { rule = "trace", w = 0.5 }
```

### 4. Run it

Copy one `[method]` block into your case's configuration file, in place of its `[method]` section. To see what a history-match file accepts, print its schema:

```bash
uv run apex schema history_match
```

Then run one analysis step:

```bash
uv run apex run my_config.toml --max-steps 1
```

Progress appears on standard error, as bars on a terminal and timestamped lines otherwise. Add `--no-progress` to turn it off. To continue the run, give `apex resume` the run's directory (replace `my_run_dir`):

```bash
uv run apex resume my_run_dir
```

The `apex run` command is unrelated to the plugin called `run` in the `surrogate_designs` registry.

## Worked example

**`quadratic` and `l1sq`.** Take `x = (1, -2, 0)`.

- `quadratic`: `D(x) = (1 + 4 + 0) / 2 = 2.5`, and the gradient is `(1, -2, 0)`.
- `l1sq`: `||x||_1 = 3`, so `D(x) = 9`. With `sgn(x) = (1, -1, 0)`, the gradient is `(6, -6, 0)` and the Hessian is:

```
[[ 2, -2, 0],
 [-2,  2, 0],
 [ 0,  0, 0]]
```

**`log_barrier`.** With `a = 0.1`, one entry contributes `-log(x + 0.1)`, with gradient `-1 / (x + 0.1)`:

| `x` | `a` | value | gradient |
|---|---|---|---|
| `0.9` | `0.1` | `0` | `-1` |
| `0` (the boundary) | `0.1` | about `2.303` | `-10` |
| `0` (the boundary) | `0.01` | about `4.605` | `-100` |

A smaller `a` makes the barrier higher and steeper at the boundary.

**`log_channel`.** With `b = 0.1` and `x = (0.9, -0.1, 0)`, the entries contribute `log(1.0) = 0`, `log(0.2) ≈ -1.609` and `log(0.1) ≈ -2.303`. The sum is `D(x) ≈ -3.912`. The score falls as entries approach `0`, where the equality holds.

## Pitfalls

- **Using `log_barrier` on an equality, or `log_channel` on an inequality.** `log_barrier` is for `x = -h >= 0`, and `log_channel` scores `|x|`. Leave `metric` out to get the right one.
- **Starting outside the barrier's range.** `log_barrier` has no value for `x <= -a`.
- **Setting options on `quadratic` or `l1sq`.** They have none.
- **Mixing up `a` and `b`.** `a` belongs to `log_barrier` and shifts `x`. `b` belongs to `log_channel` and shifts `|x|`.
- **Changing `epsilon` with another curvature.** It is for `curvature = "paper"`.
- **Expecting `l1sq` to be smooth at zero.** It uses `sgn(x)`, which is `0` where an entry is `0`.
- **A missing `reference_file`.** Point it to a file that exists, or give `counts`.

## What to read next

- [GMAC and C-GIES](../../gmac.md): how the `gmac` strategy uses `constraints`, `function` and `weight`.
- [Update strategies](../../update_strategies.md): the `gmac` strategy among the others.

To practise, run the `box` example with `a = 0.1`, then run it again with `a = 0.01`. In each run's results, count the `permx` values outside `[100, 15000]` after the step, and look at those close to the bounds. The smaller `a` gives a steeper barrier at the boundary. How far that moves your values also depends on the data and on `weight`.
