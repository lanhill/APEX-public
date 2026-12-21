---
audience: public
items:
  - cli:apex plugins
  - cli:apex report
  - cli:apex resume
  - cli:apex run
  - cli:apex schema
  - cli:apex stop
  - config:history_match:method
  - plugin:damping_schemes:lm
  - plugin:damping_schemes:rlmmac
  - plugin:methods:gies
  - plugin:methods:lm_enrml
  - plugin:surrogate_designs:run
  - plugin:update_strategies:adaptive_rows
  - plugin:update_strategies:local_analysis
  - plugin:update_strategies:local_rlmmac
  - plugin:update_strategies:rlmmac
---

# Damping schemes

A damping scheme is a plugin in the `damping_schemes` registry. It controls the damping value λ (lambda) that the iterative methods use to limit the size of their steps. APEX provides two schemes: `lm` and `rlmmac`. Each has its own options, listed below with types, defaults and what they do.

## Goal

By the end of this lesson you will know:

- which scheme belongs to which method,
- what λ does and how each option changes it,
- how to write a `[method.damping]` block, start a run with it, stop and resume it, and check the result.

## Prerequisites

- A run configuration in TOML that you can pass to `apex run`. To see everything such a file accepts, run `uv run apex schema history_match` (`history_match` is the default kind). The damping settings live in its `[method]` section.
- You know whether you run LM-EnRML (`lm_enrml`) or GIES (`gies`, RLM-MAC). That decides the scheme.

## How damping works

In each analysis the method makes a trial step. λ limits the size of that step: a larger λ gives a more cautious update. After each trial the scheme adjusts λ:

- **A rejected trial** (the data mismatch got worse) raises λ by `factor`, so the next trial is more cautious.
- **An accepted trial** lowers λ. In `lm`, λ is divided by `factor` after an accepted trial whose data mismatch spread (how widely the mismatch varies) also fell. In `rlmmac`, λ is multiplied by `reduction`, which is `0.9` unless you set another value in `(0, 1]`.
- **`minimum`** is a floor: λ is not reduced once it is at or below it.
- **A small improvement** is an improving trial that changes the mean data mismatch by a relative amount below `data_mismatch_tolerance`. Small improvements are what the convergence options below react to.

## The two schemes

| Plugin | Used by | Default scheme of | PET equivalent |
|---|---|---|---|
| `lm` | LM-EnRML | `lm_enrml` | `[dataassim.iteration]` |
| `rlmmac` | GIES (RLM-MAC) | `gies` | `iteration` |

The last column is only for readers who come from PET. If you do not use PET, ignore it.

Both schemes accept only the options below. An unknown or misspelled option is rejected.

## Options of `lm`

| Option | Type | Default | Meaning |
|---|---|---|---|
| `initial` | number, or `"auto"` | `100.0` | λ of the first analysis (positive). `"auto"` sets it to half the prior's mean data mismatch per datum, so it adapts to your data instead of using a fixed number. |
| `factor` | number | `5.0` | Divide λ by this after an accepted trial whose data mismatch spread also fell; multiply by it after a rejected one. Greater than 1. |
| `minimum` | number | `0.01` | λ is not reduced once it is at or below this. |
| `maximum` | number | `10000000000.0` | The run stops once a trial's λ reaches this. Must be above `minimum`. |
| `data_mismatch_tolerance` | number | `0.01` | The run has converged when an improving trial changes the mean data mismatch by a relative amount below this. Positive. |
| `converge_on_rejection` | boolean | `false` | If `true`, a worse trial that is within the tolerance also stops the run. If `false`, that trial is rejected and λ is raised. |
| `max_stalled_rejections` | integer | `3` | Stop after this many consecutive rejected trials within the tolerance. At least 1. |
| `confirm_convergence` | boolean | `true` | If `true`, a small improvement stops the run only when λ is at its `minimum` or the previous accepted trial was small too; otherwise the trial is accepted and λ relaxed. If `false`, the first small improvement stops the run. |

## Options of `rlmmac`

| Option | Type | Default | Meaning |
|---|---|---|---|
| `initial` | number | `1.0` | The damping of the first analysis. Must be positive. |
| `factor` | number | `2.0` | Multiply the damping by this after a rejected trial. Greater than 1. |
| `minimum` | number | not set (no floor) | The damping is not reduced once it is at or below this. |
| `reduction` | number | `0.9` | Multiply the damping by this after an accepted trial; in `(0, 1]`. |
| `data_mismatch_tolerance` | number | `0.01` | Convergence when an improving trial changes the mean data mismatch by a relative amount below this. Positive. |
| `converge_on_rejection` | boolean | `false` | If `true`, a worse trial within the tolerance also stops the run. If `false`, it is rejected and the damping raised. |
| `max_stalled_rejections` | integer | `3` | Stop after this many consecutive rejected trials within the tolerance. At least 1. |
| `confirm_convergence` | boolean | `false` | If `true`, a small improvement stops the run only when the damping is at its `minimum` or the previous accepted trial was small too. If `false`, the first small improvement stops it. Set `true` for a run that seems to stop too early. |

TOML has no null value, so you cannot write an option as "unset". In a TOML file, leaving a line out gives the default: `minimum` has no floor, and `reduction` is `0.9`.

Three differences matter in practice:

- Only `lm` has `maximum`, and only `lm` accepts `"auto"` for `initial`.
- Only `rlmmac` has `reduction`, and its `minimum` is unset by default.
- `confirm_convergence` is `true` by default in `lm` and `false` in `rlmmac`. With `false`, the first small improvement ends the run; with `true`, APEX asks for more evidence first.

## The method's own stopping limits

Some limits are options of the method, not of the damping scheme. They go in `[method.options]`, not in `[method.damping.options]`.

- `max_inner_iterations` (method `lm_enrml`, integer, default `10`): the run stops after that many rejected trials in a row.
- `max_trials_per_iteration` (method `gies`, integer, unset by default): retry a rejected trial within the same iteration, with increased damping, up to this many trials. Unset, every trial counts as an iteration.
- `max_iterations` (in `[method]` itself, default `10`): the iteration budget.

**How `maximum` relates to `max_inner_iterations` in `lm`.** Every rejected trial multiplies λ by `factor`. Starting from the defaults (`initial = 100`, `factor = 5`, `maximum = 1e10`), λ after `n` rejections in a row is `100 × 5^n`. After 10 rejections it is about `9.8e8`, still below `1e10`; it takes 12 rejections to reach `maximum`. So which of the two limits stops a run depends on how high λ already is when the rejections begin. To make `maximum` the limit that ends the run, lower it (for example `1e8`, reached after 9 rejections from `initial = 100`) or raise `max_inner_iterations`.

With the `rlmmac` scheme there is no `maximum`, so the tolerance, `max_iterations`, or the method's rejection limit ends the run.

## The update strategy is separate

The damping scheme is not the same as the update strategy in `[method.strategy]`. The name `rlmmac` exists in both registries (`damping_schemes` and `update_strategies`) and the two have different options. The strategy section is optional, so the examples below leave it out and set only the damping. If you do choose a strategy:

- The `rlmmac` strategy has the options `energy` (number, default `0.95`: the fraction of the singular-value sum of `L^-1 dY` that is kept) and `scale_data_anomalies` (boolean, default `true`). It runs with `gies` and `lm_enrml`.
- The `local_rlmmac` strategy is the RLM-MAC update with local analysis (options `energy`, default `0.95`; `block_sizes`; `weight`, default `false`). It also runs with `gies` and `lm_enrml`.
- The `local_analysis` strategy (options `energy`, default `0.98`; `block_sizes`; `weight`, default `false`) and the `adaptive_rows` strategy (options `energy`, default `0.98`; `threshold`; `max_batch_mb`, default `256.0`; `block_sizes`) run with `lm_enrml` but not with `gies`; `adaptive_rows` has no RLM-MAC variant. For local analysis with `gies`, use `local_rlmmac`.
- Localization (`[method.localization]`) is a separate, optional topic. If you leave it out, there is no localization, except in the local-analysis strategies (`local_analysis`, `local_rlmmac`, `adaptive_rows`), which select data by prior correlation. You can skip it for this lesson.

The plugin named `run` belongs to the `surrogate_designs` registry and has nothing to do with damping.

## Steps

1. Decide which scheme matches your method: `lm` for LM-EnRML, `rlmmac` for GIES.
2. In your run configuration, add `[method.damping]` with `name = "lm"` or `name = "rlmmac"`, and put the scheme's options in `[method.damping.options]`.
3. If your configuration has a `[method.schedule]` table: without `[method.damping]`, that table gives the options of the method's default scheme. When you move to `[method.damping]`, move those values there and remove `[method.schedule]`, so the damping options are in one place.
4. Start with the defaults and change one option at a time. A concrete first experiment: if the report shows many rejected trials, raise `initial` (for example from `100.0` to `1000.0` with `lm`, or from `1.0` to `10.0` with `rlmmac`). Expect a more cautious first step: the mismatch falls more slowly at first, but fewer trials should be rejected. Two further cases:
   - If an `rlmmac` run stops after one or two iterations while the data mismatch is still falling, set `confirm_convergence = true`. This applies only to `rlmmac`, where it is `false` by default; `lm` already has `true`.
   - If a run keeps rejecting trials, a larger `initial` or `factor` makes the steps more cautious; for `lm`, `maximum` bounds how far λ can grow before the run stops.
5. Start the run. To work in pieces, add `--max-steps N`, which stops the run after `N` analysis steps (one analysis step is one update of the ensemble); leave it out to run to the end:

   ```bash
   uv run apex run run.toml --max-steps 3
   ```

   Progress is shown on standard error: bars on a terminal, timestamped lines otherwise. `--no-progress` turns it off; `--progress` is the default.
6. A checkpoint is the saved state of a run from which `apex resume` continues. Continue a stopped or interrupted run by giving `apex resume` the directory of that run (it also accepts `--max-steps` and `--progress`/`--no-progress`). Replace `RUN_DIR` with the directory of your run. The output settings of a run configuration are listed by `uv run apex schema history_match`.

   ```bash
   uv run apex resume RUN_DIR
   ```

   To ask a running run to stop at its next checkpoint, use `uv run apex stop RUN_DIR`; `apex resume` then continues it.
7. If the configuration has an unknown or misspelled option, the run is rejected. Compare your option names with the tables above (or run `uv run apex plugins`), correct them and start again.
8. When the run has finished (resumed to the end, if you started it with `--max-steps`), look at the data mismatch history and metrics:

   ```bash
   uv run apex report RUN_DIR
   ```

   Add `--plots` to also write the figures (to `RUN_DIR/report` unless you give `--output`). The data mismatch history has one entry per iteration: count the entries for the number of iterations, and read the last one for the final mismatch. A healthy run shows the mismatch falling over the iterations. If it ends after one or two iterations while the mismatch is still falling, see the pitfall "A run that stops too early".

## Worked example: `lm`

Only `max_stalled_rejections` differs from the damping defaults here (`2` instead of `3`). Every damping option is written out so you can see the full set, and `max_inner_iterations` is set in `[method.options]` at its default.

```toml
[method]
name = "lm_enrml"
max_iterations = 10

[method.options]
max_inner_iterations = 10

[method.damping]
name = "lm"

[method.damping.options]
initial = 100.0
factor = 5.0
minimum = 0.01
maximum = 10000000000.0
data_mismatch_tolerance = 0.01
converge_on_rejection = false
max_stalled_rejections = 2
confirm_convergence = true
```

To let APEX choose the starting value, replace the `initial` line with `initial = "auto"`.

This snippet shows only the `[method]` section. It belongs in your run configuration alongside the other sections it needs (`uv run apex schema history_match` lists them).

## Worked example: `rlmmac`

This block sets `minimum`, which is unset by default, to `0.001`, and sets `confirm_convergence` to `true` so that the first small improvement does not end the run. The other options are at their defaults.

```toml
[method]
name = "gies"
max_iterations = 10

[method.damping]
name = "rlmmac"

[method.damping.options]
initial = 1.0
factor = 2.0
minimum = 0.001
reduction = 0.9
data_mismatch_tolerance = 0.01
converge_on_rejection = false
max_stalled_rejections = 3
confirm_convergence = true
```

As above, this is only the `[method]` section; put it in a complete run configuration (`uv run apex schema history_match` lists the other sections, including the output settings). To compare, run a second copy of the full configuration with `confirm_convergence = false` (the default), with its output settings changed so that it does not write to the first run's directory.

Then run `uv run apex report RUN_DIR` for each of the two run directories: count the iterations in each data mismatch history and read the final mismatch. An illustration with made-up numbers: the default run stops after 2 iterations with a final mismatch of 480, while the `true` run goes on for 7 iterations and reaches 210. That is a clear gain, so keep the longer run. If the longer run ends at about 470, the extra iterations bought nothing and the default is fine.

## Pitfalls

- **Mixing the schemes' options.** Do not give `maximum` to `rlmmac`, or `reduction` to `lm`. They do not exist there, and unknown options are rejected.
- **`"auto"` is only for `lm`.** For `rlmmac`, `initial` must be a number. `"auto"` is a string and needs quotes; numbers must not be quoted.
- **Different defaults.** `initial` is `100.0` for `lm` but `1.0` for `rlmmac`, and `factor` is `5.0` versus `2.0`. Do not copy values from one scheme to the other without thinking.
- **A run that stops too early.** This concerns `rlmmac`, where `confirm_convergence` defaults to `false`: the first small improvement stops the run, for example after one or two iterations while the mismatch is still falling. Set `confirm_convergence = true`. `lm` already defaults to `true`.
- **Changing several stopping options at once.** `data_mismatch_tolerance`, `converge_on_rejection`, `max_stalled_rejections` and `confirm_convergence` all decide when the run ends. Change one at a time and compare with `apex report`.
- **Two plugins named `rlmmac`.** One is in `damping_schemes` (`[method.damping]`), the other in `update_strategies` (`[method.strategy]`). They have different options.
- **Leftover `[method.schedule]`.** Keep damping options in `[method.damping.options]`, not split between the two places.
- **Putting a method option in the damping options.** `max_inner_iterations` (`lm_enrml`) and `max_trials_per_iteration` (`gies`) go in `[method.options]`; in `[method.damping.options]` they are unknown options and are rejected.

## What to read next

- `uv run apex plugins --json` for the full option descriptions of every plugin (without `--json` you get the list of plugins with their options).
- `uv run apex schema history_match` for everything a run configuration accepts.
- The other plugin pages in this guide, especially the update strategies (`update_strategies.md`) and the reference for your chosen method (`lm_enrml` or `gies`).
