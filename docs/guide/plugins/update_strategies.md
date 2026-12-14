---
audience: public
items:
  - cli:apex plugins
  - cli:apex resume
  - cli:apex run
  - cli:apex stop
  - cli:apex validate
  - config:history_match:method
  - config:service:service
  - plugin:damping_schemes:rlmmac
  - plugin:gmac_constraint_metrics:log_barrier
  - plugin:gmac_constraint_metrics:log_channel
  - plugin:gmac_norms:l2sq
  - plugin:gmac_transforms:identity
  - plugin:localizations:adaptive
  - plugin:localizations:adaptive_per_update
  - plugin:localizations:distance
  - plugin:methods:chop
  - plugin:methods:es
  - plugin:methods:esmda
  - plugin:methods:gies
  - plugin:methods:gn_enrml
  - plugin:methods:lm_enrml
  - plugin:methods:multilevel_esmda
  - plugin:surrogate_designs:run
  - plugin:update_strategies:adaptive_rows
  - plugin:update_strategies:approx
  - plugin:update_strategies:ert_adaptive
  - plugin:update_strategies:ert_esmda
  - plugin:update_strategies:ert_localized
  - plugin:update_strategies:full
  - plugin:update_strategies:gmac
  - plugin:update_strategies:hybrid
  - plugin:update_strategies:local_analysis
  - plugin:update_strategies:local_rlmmac
  - plugin:update_strategies:margis
  - plugin:update_strategies:rlmmac
  - plugin:update_strategies:subspace
  - plugin:update_strategies:subspace2
---

# Update strategies

This page indexes 14 plugins: what each is, how to select it, and where to read more. Each plugin's options are in [the reference](../../reference/plugins/update_strategies.md); its family page, where it has one, explains when to choose it and how to use it.

## `adaptive_rows`

Adaptive localization per state row, recomputed at every update.

Select it with:

```toml
[method.strategy]
name = "adaptive_rows"
```

How to choose and use it: [its family page](../../update_strategies.md). Its options: [the reference](../../reference/plugins/update_strategies.md#adaptive_rows).

## `approx`

Approximate (TSVD) Levenberg-Marquardt update, the ES/ES-MDA analysis at `damping=0`.

Select it with:

```toml
[method.strategy]
name = "approx"
```

How to choose and use it: [its family page](../../update_strategies.md). Its options: [the reference](../../reference/plugins/update_strategies.md#approx).

## `ert_adaptive`

ERT's adaptive localization (`AdaptiveESMDA`).

Select it with:

```toml
[method.strategy]
name = "ert_adaptive"
```

How to choose and use it: [its family page](../../update_strategies.md). Its options: [the reference](../../reference/plugins/update_strategies.md#ert_adaptive).

## `ert_esmda`

ERT's ES-MDA analysis (`iterative_ensemble_smoother.ESMDA`).

Select it with:

```toml
[method.strategy]
name = "ert_esmda"
```

How to choose and use it: [its family page](../../update_strategies.md). Its options: [the reference](../../reference/plugins/update_strategies.md#ert_esmda).

## `ert_localized`

ERT's localized ES-MDA (`LocalizedESMDA`): the Kalman gain times a given taper.

Select it with:

```toml
[method.strategy]
name = "ert_localized"
```

How to choose and use it: [its family page](../../update_strategies.md). Its options: [the reference](../../reference/plugins/update_strategies.md#ert_localized).

## `full`

Full LM update with the prior-increment term; needs each member's prior state.

Select it with:

```toml
[method.strategy]
name = "full"
```

How to choose and use it: [its family page](../../update_strategies.md). Its options: [the reference](../../reference/plugins/update_strategies.md#full).

## `gmac`

GMAC: GIES's update with per-member step metrics from composable terms.

Select it with:

```toml
[method.strategy]
name = "gmac"
```

How to choose and use it: [its family page](../../update_strategies.md). Its options: [the reference](../../reference/plugins/update_strategies.md#gmac).

## `hybrid`

The multilevel hybrid update: one gain from every fidelity level's anomalies.

Select it with:

```toml
[method.strategy]
name = "hybrid"
```

How to choose and use it: [its family page](../../update_strategies.md). Its options: [the reference](../../reference/plugins/update_strategies.md#hybrid).

## `local_analysis`

Local analysis: groups of state updated with their locally selected data.

Select it with:

```toml
[method.strategy]
name = "local_analysis"
```

How to choose and use it: [its family page](../../update_strategies.md). Its options: [the reference](../../reference/plugins/update_strategies.md#local_analysis).

## `local_rlmmac`

Local analysis with GIES's RLM-MAC update in each group (for GIES).

Select it with:

```toml
[method.strategy]
name = "local_rlmmac"
```

How to choose and use it: [its family page](../../update_strategies.md). Its options: [the reference](../../reference/plugins/update_strategies.md#local_rlmmac).

## `margis`

Marginalised IES of Stordal et al. (2023), PET's `margis`.

Select it with:

```toml
[method.strategy]
name = "margis"
```

How to choose and use it: [its family page](../../update_strategies.md). Its options: [the reference](../../reference/plugins/update_strategies.md#margis).

## `rlmmac`

Regularised Levenberg-Marquardt update for the minimum-average-cost problem (RLM-MAC).

Select it with:

```toml
[method.strategy]
name = "rlmmac"
```

How to choose and use it: [its family page](../../update_strategies.md). Its options: [the reference](../../reference/plugins/update_strategies.md#rlmmac).

## `subspace`

Ensemble subspace update: an iterative update of each member's weights.

Select it with:

```toml
[method.strategy]
name = "subspace"
```

How to choose and use it: [its family page](../../update_strategies.md). Its options: [the reference](../../reference/plugins/update_strategies.md#subspace).

## `subspace2`

Ensemble-transform IES of Raanes et al. (2019), PET's `subspace2`.

Select it with:

```toml
[method.strategy]
name = "subspace2"
```

How to choose and use it: [its family page](../../update_strategies.md). Its options: [the reference](../../reference/plugins/update_strategies.md#subspace2).

## See also

- `apex plugins`: [The apex commands](../cli/commands.md)
- `apex resume`: [The apex commands](../cli/commands.md)
- `apex run`: [The apex commands](../cli/commands.md)
- `apex stop`: [The apex commands](../cli/commands.md)
- `apex validate`: [The apex commands](../cli/commands.md)
- `history_match:method`: [Configuring history match](../../reference/configuration/history_match.md)
- `service:service`: [Configuring service](../../reference/configuration/service.md)
- `rlmmac`: [Damping schemes](damping_schemes.md)
- `log_barrier`: [Gmac constraint metrics](gmac_constraint_metrics.md)
- `log_channel`: [Gmac constraint metrics](gmac_constraint_metrics.md)
- `l2sq`: [Gmac norms](gmac_norms.md)
- `identity`: [Gmac transforms](gmac_transforms.md)
- `adaptive`: [Localizations](localizations.md)
- `adaptive_per_update`: [Localizations](localizations.md)
- `distance`: [Localizations](localizations.md)
- `chop`: [Methods](methods.md)
- `es`: [Methods](methods.md)
- `esmda`: [Methods](methods.md)
- `gies`: [Methods](methods.md)
- `gn_enrml`: [Methods](methods.md)
- `lm_enrml`: [Methods](methods.md)
- `multilevel_esmda`: [Methods](methods.md)
- `run`: [Surrogate designs](surrogate_designs.md)
