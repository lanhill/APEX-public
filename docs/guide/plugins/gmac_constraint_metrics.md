---
audience: public
items:
  - cli:apex plugins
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

The `gmac_constraint_metrics` registry holds four plugins: `quadratic`, `l1sq`, `log_barrier` and `log_channel`. Each defines a function `D(x)` that scores how far a constraint residual `x` is from being satisfied. After this lesson you will know what each plugin computes, which options it takes, which one fits which kind of constraint, and how to put one in a configuration and run it.

The metrics are C-GIES's: X. Luo and W. C. Cruz (2022). Data assimilation with soft constraints (DASC) through a generalized iterative ensemble smoother. *Computational Geosciences* 26(3), 571–594. [doi:10.1007/s10596-022-10137-7](https://doi.org/10.1007/s10596-022-10137-7)

| Plugin | `D(x)` | Meant for |
|---|---|---|
| `quadratic` | `1/2 ||x||^2` | a quantity treated as exactly known (a "perfect measurement": the residual should be zero, with nothing else to trade off) |
| `l1sq` | `||x||_1^2` | a squared L1 norm |
| `log_barrier` | `-sum log(x + a)` | inequalities, with `x = -h >= 0` |
| `log_channel` | `sum log(|x| + b)` | equalities |

A similarly named `l1sq` also exists in the `gmac_norms` registry, and `objectives` has its own `quadratic`. They are different plugins. This page covers only `gmac_constraint_metrics`.

## Prerequisites

- You know what a constraint residual is. A constraint is written as a function `h` of the state. The residual `x` is the vector the metric scores:
  - **Equality** (`h = 0`): `x = h`. For the `histogram` constraint, `h` is `counts(x) - counts_ref`, so `x` is the difference between your histogram and the reference one. `x = 0` means the constraint holds.
  - **Inequality** (`h <= 0`): `x = -h`, and `x >= 0` means the constraint holds. For the `box` constraint, `h = [lower - x; x - upper]`. With `lower = 100`, `upper = 15000` and a value of `500`, `h = (-400, -14500)` and the residual is `x = (400, 14500)`.
- You can run `apex` from the APEX folder with `uv run`. To list the plugins and their options:

```bash
uv run apex plugins
```

For full descriptions as JSON, add `--json`:

```bash
uv run apex plugins --json
```

## Steps

### 1. Pick the plugin for your constraint

- **Inequality constraints:** use `log_barrier`. It is defined on `x = -h >= 0`.
- **Equality constraints:** use `log_channel`.
- **A perfect measurement:** use `quadratic`. This means a quantity you treat as exactly known, so that the plain squared distance `1/2 ||x||^2` is the score. Its gradient is `x` and its Hessian is the identity. For an ordinary equality such as a histogram match, use `log_channel` instead.
- **Squared L1 norm:** use `l1sq`.

You can also skip this choice. Without a `metric` on a constraint, an inequality gets `log_barrier` and an equality gets `log_channel`, both with their default option values. Set `metric` only to pick a different plugin or to change an option.

### 2. Know what each plugin gives you

Below, every operation acts entry by entry on `x`. The gradient and the Hessian (the matrix of second derivatives) are what the update uses to shape its step.

- `quadratic`: gradient `x`, Hessian `I`. No options.
- `l1sq`: gradient `2 ||x||_1 sgn(x)`, Hessian `2 sgn(x) sgn(x)^T`. No options.
- `log_barrier`: `D(x) = -sum log(x + a)`, with gradient `-1 / (x + a)`. One option, `a`.
- `log_channel`: `D(x) = sum log(|x| + b)`, with gradient `sgn(x) / (|x| + b)` and, away from `x = 0`, a diagonal Hessian with entries `-1 / (|x| + b)^2`. These entries are negative, which is why the `curvature` option exists: it decides how that Hessian becomes the metric. Options `b`, `epsilon` and `curvature`.

### 3. Set the options (only where there are any)

| Plugin | Option | Type | Default | Allowed values |
|---|---|---|---|---|
| `log_barrier` | `a` | number | `0.1` | a positive number |
| `log_channel` | `b` | number | `0.1` | a positive number |
| `log_channel` | `epsilon` | number | `0.001` | a number; used only when `curvature = "paper"` |
| `log_channel` | `curvature` | string | `absolute_hessian` | `absolute_hessian`, `absolute_trace`, `paper` |

What they control:

- `a` is the offset in `log_barrier`. The paper uses `0.1`. The logarithm needs `x + a > 0`, so keep `a` positive; with the default, the term is `-log(0.1) ≈ 2.303` at the boundary `x = 0`, and a smaller `a` makes it larger. A residual `x <= -a` (an inequality violated by at least `a`) lies outside the logarithm's domain.
- `b` is the offset of `log_channel`. The paper's scripts use `0.1` and `0.001`. Because the term is `log(|x| + b)`, a positive `b` keeps the argument above zero, including at `x = 0`. A smaller `b` makes the score fall more steeply as entries approach `0`.
- `epsilon` is the second offset the paper's scripts use. It matters only with `curvature = "paper"`; with the other two values it has no effect.
- `curvature` selects the metric built from the Hessian. The metric is a matrix that scales the step, multiplied by a weight; the weight's sign matters, because a negative weight times a negative Hessian gives a positive matrix:
  - `absolute_hessian` (default): the Hessian's absolute value with a positive weight. The result is positive by construction, so this is the safe choice.
  - `absolute_trace`: the negative Hessian with a positive weight. The result may become indefinite (not all curvature directions positive).
  - `paper`: the negative Hessian with the paper's negative trace weight. Choose it to follow the paper; it is the only value that uses `epsilon`.

  Keep the default unless you are reproducing the paper or deliberately want the other behaviour.

No plugin accepts options other than those listed. `quadratic` and `l1sq` accept none.

### 4. Put the metric in the configuration

A metric is chosen per constraint, as the `metric` of an entry of the `gmac` strategy's `constraints`. The surrounding keys are not specific to the metric:

- `function` is the constraint itself (here `histogram` or `box`).
- `weight` is the weight of the constraint's term in the update. It is either `{ rule = "trace", w = ... }` or `{ rule = "fixed", value = ... }`. The examples use `{ rule = "trace", w = 0.5 }`.
- The strategy is `gmac`, run by the `gies` method.

See [GMAC and C-GIES](../../gmac.md) for them. You do not negate anything yourself: for an inequality, the metric is defined on `x = -h`, and the constraint supplies it.

An equality with `log_channel`, every option written out at its default. The `reference_file` must exist: `truth.npz` here is an `.npz` holding the `permx` array, whose histogram is the target.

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

These are the `[method]` part of a history-match configuration; put it in your own configuration file next to the other sections of your case (see [GMAC and C-GIES](../../gmac.md)). To see what the `[method]` section accepts, print its schema:

```bash
uv run apex schema history_match
```

To try the metric, run your configuration for one analysis step and look at the progress on standard error:

```bash
uv run apex run my_config.toml --max-steps 1
```

Continue later with `apex resume`, or rerun without `--max-steps`. Add `--no-progress` to turn the progress display off. A configuration with a misspelled option or plugin name is rejected before the run starts.

## Worked example

**`l1sq`.** Take `x = (1, -2, 0)`.

1. `||x||_1 = 1 + 2 + 0 = 3`, so `D(x) = 3^2 = 9`.
2. `sgn(x) = (1, -1, 0)`.
3. The gradient is `2 * 3 * sgn(x) = (6, -6, 0)`.
4. The Hessian is `2 sgn(x) sgn(x)^T`:

```
[[ 2, -2, 0],
 [-2,  2, 0],
 [ 0,  0, 0]]
```

**`log_barrier`.** With the default `a = 0.1`, one entry contributes `-log(x + 0.1)`:

- `x = 0.9`: `-log(1) = 0`.
- `x = 0` (the boundary): `-log(0.1) ≈ 2.303`.
- With `a = 0.01`, the same boundary gives `-log(0.01) ≈ 4.605`.

So the term grows as `x` approaches `0`, and a smaller `a` makes the wall at the boundary higher.

**`log_channel`.** With the defaults `b = 0.1` and `x = (0.9, -0.1, 0)`, the entries contribute `log(|x| + 0.1)`:

- `log(1.0) = 0`
- `log(0.2) ≈ -1.609`
- `log(0.1) ≈ -2.303`

The sum is `D(x) ≈ -3.912`. The score falls as entries approach `0`, which is where an equality is satisfied.

The Hessian entries `-1 / (|x| + 0.1)^2` for the first two entries are `-1` and `-25`. With `absolute_hessian` the metric uses their absolute values (`1` and `25`) with a positive weight, so the entry closer to satisfying the equality gets the larger curvature.

## Pitfalls

- **Using `log_barrier` on an equality, or `log_channel` on an inequality.** `log_barrier` is defined on `x = -h >= 0` and `log_channel` on `|x|`. Leave `metric` out to get the right default for each.
- **Setting options on `quadratic` or `l1sq`.** These plugins have no options, and unknown options are not accepted.
- **Mixing up `a` and `b`.** `a` belongs to `log_barrier`, which shifts `x`. `b` belongs to `log_channel`, which shifts `|x|`. Keep both positive.
- **Setting `epsilon` and expecting an effect.** It is used only with `curvature = "paper"`.
- **Misspelling `curvature`.** Only `absolute_hessian`, `absolute_trace` and `paper` are valid. Note that `absolute_trace` may become indefinite.
- **Expecting `l1sq` to be smooth at zero.** Its gradient and Hessian use `sgn(x)`, which is `0` where an entry is `0`, as in the worked example.
- **A missing `reference_file`.** The `histogram` example reads `truth.npz`; point it to a file that exists.
- **Writing `metric` when you do not need to.** The defaults already give `log_barrier` for inequalities and `log_channel` for equalities.

## What to read next

- [GMAC and C-GIES](../../gmac.md): how the `gmac` strategy uses `constraints`, `function` and `weight`. To practise, add the `box` example above to a small history-match case, run it with `uv run apex run my_config.toml --max-steps 1`, then change `a` to `0.01` and compare.
- `uv run apex plugins` shows every plugin with its options, and `uv run apex schema history_match` shows what the TOML file accepts.
