---
audience: public
items:
  - cli:apex plugins
  - cli:apex run
  - config:history_match:method
  - plugin:gmac_constraint_metrics:l1sq
  - plugin:gmac_constraints:tv
  - plugin:gmac_norms:l1sq
  - plugin:gmac_norms:l2sq
  - plugin:gmac_transforms:histogram_entropy
  - plugin:gmac_transforms:identity
  - plugin:gmac_transforms:state
  - plugin:gmac_transforms:tv
  - plugin:methods:es
  - plugin:methods:esmda
  - plugin:methods:gies
  - plugin:methods:gn_enrml
  - plugin:methods:lm_enrml
  - plugin:surrogate_designs:run
  - plugin:update_strategies:gmac
---

# Gmac transforms

The `gmac_transforms` registry holds four plugins: `state`, `identity`, `tv` and `histogram_entropy`. Each one turns the ensemble state into a different quantity. The `gmac` update strategy uses that quantity to build its step metric.

## Goal

By the end of this page you will know what each of the four transforms does, which options each accepts, and how to put one into a `gmac` term in a configuration.

## Prerequisites

- A working APEX installation and a TOML run configuration to edit.
- The `gmac` strategy used with the `gies` or `lm_enrml` method. The methods `es`, `esmda` and `gn_enrml` do not support it. See [GMAC and C-GIES](../../gmac.md) and [update strategies](update_strategies.md).
- The names of the state variables you want to transform. The example below uses `PORO` and `PERMX` as placeholders. Replace them with the variables in your own state.
- For `tv`: variables that live on a grid.

## The four transforms

| Plugin | What it produces | Options |
|---|---|---|
| `state` | The raw state, or some of its variables. It only selects variables and passes them through. The norm that is applied to them comes from the term's `norm` entry. (It corresponds to the l₁² term on `m` in the MATLAB routine `RLM_MAC_L1`.) | `variables` |
| `identity` | The "I term" of the GMAC metric: the ensemble-whitened state. | none |
| `tv` | First differences along each grid axis, per variable, stacked (called `S_V`; it follows the MATLAB routine `getTV2D`). | `variables`, `scale_per_variable` |
| `histogram_entropy` | A histogram's count-weighted entropy per bin, per variable (called `S_H`; it follows the MATLAB routine `getHistEntropy`). | `variables`, `bins`, `ranges` |

Every plugin rejects options it does not define. `identity` takes no options at all, so giving it one is an error.

### What "whitened" and the I term mean

"Whitened" means rescaled by the ensemble's own spread, so that the members' deviations become uncorrelated and of unit size. For `identity` this is stated as `S_Sᵀ S_S = I_N`, where `S_S` is the transformed ensemble matrix and `I_N` is the identity matrix with one row and column per ensemble member.

The I term is the part of the metric that does not depend on the particular state values. Choose `identity` when you want that term in your metric. When you give neither `terms` nor `code`, the `gmac` strategy uses exactly one `identity` term with the `l2sq` norm (`code = "100"`). That is the `rlmmac` metric. Add the other transforms when you also want to penalize the raw state, spatial roughness or histogram entropy.

## Steps

1. Decide which quantity you need: raw (`state`), whitened (`identity`), spatial differences (`tv`) or histogram entropy (`histogram_entropy`).
2. In the `gmac` strategy's options, add an entry to `terms` (a `[[method.strategy.options.terms]]` table). Each term has three parts:
   - `transform`: `{ name = "<plugin>", options = { ... } }`, which is the transform you chose.
   - `norm`: `{ name = "<norm>" }`, a plugin of the `gmac_norms` registry. `l2sq` is the squared 2-norm, whose Hessian is `2I`, so its metric is the same for every member. `l1sq` is the squared 1-norm, whose Hessian `2 sgn(x) sgn(x)ᵀ` has rank one.
   - `weight`: how strongly the term counts in the metric. Use `{ rule = "fixed", value = ... }` to give the weight directly as `value`. Use `{ rule = "trace", alpha = ... }` to choose the `trace` rule, with `alpha` as its coefficient. The values in the example below only show the syntax. [GMAC and C-GIES](../../gmac.md) covers how the weights enter the metric.
3. Set only the transform options you need. Anything you leave out keeps its default.
4. To restrict a transform to some variables, list them in `variables`. When `variables` is omitted (default `null`), `state` and `histogram_entropy` use all state variables, and `tv` uses every variable that has a grid.
5. To check the options your installation accepts, list the plugins:

```bash
uv run apex plugins
```

Add `--json` for the full descriptions as JSON.

### Option reference

`state`

- `variables`: list of strings or `null`. Default `null` (all state variables).

`identity`

- No options.

`tv`

- `variables`: list of strings or `null`. Default `null` (every variable with a grid).
- `scale_per_variable`: boolean. Default `false`. When `true`, each variable's differences are divided by their ensemble RMS, so no variable dominates because of its units. When `false`, the variables are stacked unscaled.

`histogram_entropy`

- `variables`: list of strings or `null`. Default `null` (all state variables).
- `bins`: integer. Default `100`. The number of bins per variable.
- `ranges`: a table that maps a variable name to `[low, high]`, or `null`. Default `null`. With `null`, `low` and `high` are the smallest and largest values found over the ensemble members and the ensemble mean, recomputed at each update. With a fixed range, values outside it fall in the first and last bins. Either way the bins are the same for every member and for the mean, so the entropy of each member can be compared with the entropy of the mean on the same bins.

## Worked example

This configuration uses all four transforms in one `gmac` strategy. `identity` takes no options. `state` and `tv` are restricted to two variables, and `tv` scales each variable. `histogram_entropy` uses 50 bins and a fixed range per variable. Every term has a `norm` and a `weight`.

```toml
[method]
name = "gies"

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

This is the `[method]` part of a run configuration. Put it into your own configuration file, next to the other sections your run needs, and start the run:

```bash
uv run apex run config.toml
```

How to read the example:

- `identity` returns the whitened ensemble state, scored with `l2sq`.
- `state` passes the two named variables through unchanged. The `l1sq` norm of the term is what penalizes them.
- `tv` takes first differences along each grid axis for each variable and stacks them. With `scale_per_variable = true`, each variable's differences are divided by their ensemble RMS.
- `histogram_entropy` builds a 50-bin histogram per variable over the given range and returns the count-weighted entropy per bin.

## Pitfalls

- **Passing options to `identity`.** It defines none, so any option you add is rejected.
- **Misspelled option names.** Unknown options are rejected rather than ignored, so a typo such as `bin` instead of `bins` raises an error.
- **Wrong types.** `variables` must be a list of strings, `bins` an integer and `scale_per_variable` a boolean. Write `bins = 50`, not `bins = "50"`.
- **`ranges` that do not match `variables`.** Use the names of the variables the transform works on as keys, and give a range for every variable the transform uses. When `variables` is omitted, that means all state variables.
- **Using `tv` on a variable without a grid.** `tv` works on gridded variables only.
- **Reading `tv` as one value per cell.** It returns first differences along every grid axis, stacked, so its output is larger than a single field.
- **Expecting `state` to apply a norm.** It only selects variables. Choose the norm in the term's `norm` entry.
- **Forgetting the method.** `gmac` works with `gies` or `lm_enrml`; `es`, `esmda` and `gn_enrml` do not support it.
- **Confusing similarly named plugins.** The `tv` constraint in `gmac_constraints` (total variation equal to zero) is a different plugin from the `tv` transform. The `l1sq` metric in `gmac_constraint_metrics` is not the `l1sq` norm in `gmac_norms`. The `run` plugin in `surrogate_designs` is unrelated to `apex run`.

## What to read next

- [GMAC and C-GIES](../../gmac.md), for the terms' norms and weights, the `code` shorthand and the constraints.
- [Update strategies](update_strategies.md), for the `gmac` strategy's other options (`energy`, `form`, `metric_floor`, `metric_energy`, `constraints`, `localize_constraints`) and the methods it works with.
