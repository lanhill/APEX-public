---
audience: public
items:
  - cli:apex plugins
  - cli:apex predict
  - cli:apex resume
  - cli:apex run
  - cli:apex stop
  - cli:apex surrogate build
  - cli:apex surrogate check
  - cli:apex surrogate register
  - cli:apex surrogate update
  - cli:apex surrogate versions
  - plugin:surrogate_designs:run
---

# The `apex surrogate` commands

A surrogate is a fast stand-in for a full model run. The `apex surrogate` commands build one, test it on new full runs, and keep versions of it in a model registry.

## Goal

By the end of this lesson you will be able to:

- build a surrogate with `apex surrogate build`, and continue or limit a build with `--resume` and `--max-runs`;
- test an existing surrogate on new full runs with `apex surrogate check`;
- put a passed build into a registry with `apex surrogate register`, list versions with `apex surrogate versions`, and build the next version with `apex surrogate update`.

## Prerequisites

- APEX installed as described in the README. `apex` is not on your PATH, so every command below is run from the APEX folder as `uv run apex ...`.
- For `build`: a surrogate build configuration, a TOML file that you pass as the `config` argument.
- For `check`: a surrogate you have already built (its manifest is `surrogate.json`), and either a history-matching configuration (TOML) or a history-matching run directory.
- For `register`, `versions` and `update`: a model registry folder (`--root`). `register` needs a finished build directory that passed. `update` also needs a run store (`--store`) that holds new runs.

To see which plugins are installed and what options they take, run `apex plugins`. Add `--json` for the full descriptions as JSON:

```bash
uv run apex plugins
uv run apex plugins --json
```

The plugin list includes the design plugin `run` in the plugin group `surrogate_designs`. It uses the forecasts that a history-matching run already holds (`run_dir`), so it needs no simulator runs, and it has no options. This plugin group is not the model registry that `--root` points to: the model registry stores the versions of your surrogates.

### Where a run directory comes from

A run directory for `check --against` comes from a history-matching run. Start one with `apex run` and continue a stopped or interrupted one with `apex resume`. Ask a running run to stop at its next checkpoint with `apex stop`:

```bash
uv run apex run path/to/history-matching.toml --max-steps 5
uv run apex resume path/to/run-directory
uv run apex stop path/to/run-directory
```

`--max-steps N` stops after `N` analysis steps; continue later with `apex resume`. `apex run` and `apex resume` accept `--progress` and `--no-progress`. To forecast the ensembles of a finished history-matching run beyond history, use `apex predict` with a prediction configuration (TOML):

```bash
uv run apex predict path/to/prediction.toml
```

## Terms used on this page

- **Full run**: a run of the full model, as opposed to a prediction of the surrogate. Full runs are the expensive part.
- **Design**: the set of full runs a build performs before it fits.
- **Domain**: the region the surrogate was fitted on. A run is "inside" if it lies in that region.
- **Gate**: the pass/fail test that decides whether a surrogate is good enough.
- **Member**: one parameter set used for a test run. It is drawn from the prior when `--against` is a configuration, and chosen from the posterior when it is a run directory.
- **Iterate**: the ensemble a history-matching run held at an iteration `N`, as opposed to its final posterior.
- **Current version**: the version of a model that `apex surrogate versions` marks. **Promoting** a version makes it the current one.

## Step 1: Build a surrogate with `apex surrogate build`

`apex surrogate build` performs the full runs of a design, then fits the surrogate and determines its domain and its gate.

```bash
uv run apex surrogate build build.toml
```

| Argument or flag | Meaning | Default |
|---|---|---|
| `config` (argument) | The surrogate build, a TOML file. | none |
| `--resume DIR` | Continue the build in the directory `DIR`. | none |
| `--max-runs N` | Run at most `N` full runs now; resume continues. | no limit |
| `--runs-only` | Make the design's runs, write `snapshots.npz` and stop: nothing is fitted or gated. The same build without it fits one. | off |
| `--progress` / `--no-progress` | `--progress` shows progress on standard error (bars, or timestamped lines); `--no-progress` hides it. | on |

To build in portions, cap the full runs per invocation with `--max-runs`, then continue the same build with `--resume`. When you resume, you give the build directory instead of the `config` argument:

```bash
uv run apex surrogate build build.toml --max-runs 20
uv run apex surrogate build --resume path/to/build-directory
```

## Step 2: Gate an existing surrogate with `apex surrogate check`

`apex surrogate check` gates an existing surrogate on new full runs. The model file never changes: the command tests the model and does not refit it. The build determines its own gate when it fits; `check` is a separate test on fresh runs, with the thresholds below.

```bash
uv run apex surrogate check path/to/surrogate.json --against path/to/history-matching.toml
```

| Argument or flag | Meaning | Default |
|---|---|---|
| `model` (argument, required) | The model's manifest, `surrogate.json`. | none |
| `--against` (required) | A history-matching configuration (members are drawn from its prior) or a run directory (members of its posterior). | none |
| `--runs N` | How many new full runs. | 10 |
| `--seed N` | Seed of the members drawn or chosen. | 0 |
| `--iteration N` | Use a run's iterate `N` instead of its posterior. Use it with a run directory. | none |
| `--min-success-fraction F` | Fail unless this share of the runs succeeds. | 0.9 |
| `--min-inside F` | Fail unless this share of the successful runs is inside the model's domain. | 0.8 |
| `--max-runs N` | Run at most `N` full runs now; resume continues. | no limit |
| `--progress` / `--no-progress` | `--progress` shows progress on standard error; `--no-progress` hides it. | on |

Two thresholds decide the outcome:

- the share of all runs that succeed must meet `--min-success-fraction`;
- the share of the successful runs that lie inside the model's domain must meet `--min-inside`.

If either share falls short, the check fails.

## Step 3: Keep versions in a registry

Three commands manage a model registry. Each takes the model's `name` and the registry folder `--root`.

`apex surrogate register` registers a finished, passed build as the model's first version:

```bash
uv run apex surrogate register path/to/build-directory my-model --root path/to/registry
```

`apex surrogate versions` lists the model's versions and marks the current one:

```bash
uv run apex surrogate versions my-model --root path/to/registry
```

`apex surrogate update` builds the model's next version from the run store. If the new version passes, it is promoted, that is, it becomes the current version. A version that does not pass is not promoted:

```bash
uv run apex surrogate update my-model --root path/to/registry --store path/to/run-store
```

| Command | Argument or flag | Meaning | Default |
|---|---|---|---|
| `register` | `build_dir` (argument, required) | A finished, passed surrogate build. | none |
| `register` | `name` (argument, required) | The model's name in the registry. | none |
| `register` | `--root` (required) | The registry's folder. | none |
| `versions` | `name` (argument, required) | The model's name in the registry. | none |
| `versions` | `--root` (required) | The registry's folder. | none |
| `update` | `name` (argument, required) | The model's name in the registry. | none |
| `update` | `--root` (required) | The registry's folder. | none |
| `update` | `--store` (required) | The run store holding new runs. | none |
| `update` | `--min-new-runs N` | Build a new version only with this many new runs. | 20 |
| `update` | `--force` / `--no-force` | `--force` builds it whatever the number of new runs; `--no-force` keeps the `--min-new-runs` rule. | off |

## Worked example

You have built a surrogate and want to know whether it still holds for the posterior of a finished history-matching run.

1. Check it on 10 new full runs (the default) against the run directory. This tests members of its posterior:

   ```bash
   uv run apex surrogate check path/to/surrogate.json --against path/to/run-directory
   ```

2. To test a particular iterate instead of the posterior, add `--iteration`:

   ```bash
   uv run apex surrogate check path/to/surrogate.json --against path/to/run-directory --iteration 3
   ```

3. To test members drawn from the prior of a configuration, with more runs, another seed and stricter thresholds:

   ```bash
   uv run apex surrogate check path/to/surrogate.json --against path/to/history-matching.toml --runs 20 --seed 1 --min-success-fraction 0.95 --min-inside 0.9
   ```

4. To hide progress output, add `--no-progress`:

   ```bash
   uv run apex surrogate check path/to/surrogate.json --against path/to/run-directory --no-progress
   ```

5. Once a build has passed, register it, and later build the next version from new runs. Add `--force` to build even when fewer than 20 new runs exist, then list the versions to see which one is current:

   ```bash
   uv run apex surrogate register path/to/build-directory my-model --root path/to/registry
   uv run apex surrogate update my-model --root path/to/registry --store path/to/run-store --force
   uv run apex surrogate versions my-model --root path/to/registry
   ```

### How the thresholds work out

With the default 10 runs and `--min-success-fraction` 0.9, at least 9 runs must succeed, so a single failed run is the most the check allows. If 9 runs succeed and `--min-inside` is 0.8, at least 8 of those 9 (7.2 rounded up) must lie inside the domain.

## Pitfalls

- `--against` is required for `check`. A configuration gives members from its prior, a run directory gives members of its posterior. Pick the one that matches your question.
- `--iteration` replaces the posterior with a run's iterate, so use it when `--against` is a run directory.
- `check` never modifies the model file. If the check fails, build a new surrogate with `apex surrogate build`.
- `--max-runs` caps the full runs done now. If it is smaller than the work to do (the full design for `build`, `--runs` for `check`), the work is not complete after that invocation. For `build`, continue with `--resume`; `check` has no `--resume` flag, so give `check` a `--max-runs` at least as large as `--runs` unless you want a partial test.
- With only a few runs, each failure moves the shares a lot.
- `--no-progress` only hides progress on standard error. It does not change the result.
- `--runs-only` stops before the fit and the gate, so a build made with it has no model to register.
- `register` needs a finished build that passed. `update` builds a new version only when the run store holds at least `--min-new-runs` new runs, unless you pass `--force`.
- `register`, `versions` and `update` all need `--root`, and `update` also needs `--store`.

## What to read next

- [Writing and registering your own plugin](../../getting_started/writing_a_plugin.md), for how surrogate models and designs come from installed plugins.
- The other pages of the command-line guide, for the history-matching runs that supply the configuration or run directory used with `--against`.
