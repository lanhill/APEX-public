---
audience: public
items:
  - cli:apex plugins
  - cli:apex resume
  - cli:apex run
  - cli:apex stop
  - plugin:gmac_constraints:box
  - plugin:priors:file
  - plugin:surrogate_designs:file
  - plugin:surrogate_designs:lhs
  - plugin:surrogate_designs:prior
  - plugin:surrogate_designs:run
  - plugin:surrogate_designs:snapshots
  - plugin:surrogate_designs:store
---

# Surrogate designs

A surrogate design plan decides which input points a surrogate is built from. APEX has six, registered in `surrogate_designs`: `prior`, `lhs`, `file`, `run`, `store` and `snapshots`. Each takes its points from a different source. This page helps you choose one and check it.

## Goal

By the end of this page you will know:

- where each design plan gets its points,
- which plan fits which situation,
- how to list the plans and confirm that they take no options of their own,
- how to stop a run and continue it later.

## Prerequisites

- APEX installed as described in the README. Run commands from the APEX folder as `uv run apex ...`.
- A run configuration (TOML) for your case, which you start with `uv run apex run <config>`. It is where you choose a design plan by name.

## Two terms

- **State**: the variables that history matching estimates (for example, fields and parameters).
- **Controls**: the variables an optimization is free to choose.

## The six plans

| Plan | Where the points come from |
|------|----------------------------|
| `prior` | Draws from the case's prior generators, the same ones that produce the case's prior ensemble. Fields keep their spatial structure (their geostatistics). |
| `lhs` | A Latin hypercube over the state, or over an optimization's controls (`[design.box]`). A Latin hypercube spreads points evenly: each variable's range is cut into slices and every slice is used once. |
| `file` | Columns of a stored ensemble, either of the state or of controls (`ensemble_file`). |
| `run` | The forecasts a history-matching run already holds (`run_dir`). No simulator runs are needed. |
| `store` | The runs that a run store holds for the case's stack (`store_dir`). No new runs are needed. |
| `snapshots` | Runs chosen by id from a build's `snapshots.npz` (`snapshots_file`, `runs_file`). No simulator runs are needed. |

## Choosing between `prior` and `lhs`

Use `prior` when the surrogate must see realistic fields, because its draws come from the case's own prior generators. Use `lhs` when you want even coverage of a box of values and realistic spatial structure does not matter. `lhs` needs the box to be given in `[design.box]`.

## Options

None of the six plans has options of its own. The option set of each is empty and unknown options are rejected, so do not add option keys under a design plan.

The names in parentheses in the table (`ensemble_file`, `run_dir`, `store_dir`, `snapshots_file`, `runs_file` and `[design.box]`) are not options of the plan. They are the inputs that the plan reads: a stored ensemble file, the directory of a run, the directory of a run store, a build's stored runs with the list of those to use, and the box of values. Supply them where your configuration asks for them; the guide's configuration pages show where.

## Steps

1. Decide where your design points should come from:
   - the case's priors, with realistic fields: `prior`;
   - an even, space-filling spread over a box of state or control values: `lhs`;
   - points you already stored in an ensemble file: `file`;
   - forecasts that a history-matching run already holds: `run`;
   - runs that a run store already holds for the case: `store`.
2. Write that name where your configuration asks for a surrogate design plan, and leave the plan's options empty. Also provide the input the plan reads (`ensemble_file`, `run_dir`, `store_dir` or `[design.box]`).
3. List the plugins to check the name and the empty option set:

```bash
uv run apex plugins
```

   Find the entries registered under `surrogate_designs`. For full descriptions in machine-readable form, add `--json`:

```bash
uv run apex plugins --json
```

4. Start the run:

```bash
uv run apex run <config>
```

   Progress is shown on standard error; `--no-progress` turns it off.

## Stopping and continuing

To do only part of the work, add `--max-steps N`. The run stops after N analysis steps (the units of work the run is divided into):

```bash
uv run apex run <config> --max-steps 5
```

To ask a running run to stop at its next checkpoint, give `apex stop` the run's directory:

```bash
uv run apex stop <run_dir>
```

In both cases, continue from the last checkpoint with:

```bash
uv run apex resume <run_dir>
```

`apex resume` also accepts `--max-steps` and `--no-progress`.

## Worked example

Suppose you have finished a history-matching run and want a surrogate without paying for new simulations. The plan that fits is `run`: it uses the forecasts that run already holds, found in its `run_dir`.

1. Write `run` as the surrogate design plan in your configuration, leave its options empty, and point `run_dir` at the finished run's directory.
2. Run `uv run apex plugins` and find `run` under `surrogate_designs`. Its option set is empty, which confirms that the plan name is all you write for it.
3. Start the work with `uv run apex run <config>`.

Now suppose you want to explore an optimization's controls evenly. The plan that fits is `lhs`: it builds a Latin hypercube over the controls in `[design.box]`. Follow the same steps, and give the box of control values instead of `run_dir`.

## Pitfalls

- **Treating the names as synonyms.** Each plan draws its points from a different source. Switching from `lhs` to `prior` changes the design.
- **Adding options.** The design plans have no options, and extra keys are rejected. Inputs such as `ensemble_file` or `run_dir` are set separately, not under the plan.
- **Confusing `file` in two registries.** The `file` plan in `surrogate_designs` has no options. The `file` plugin in `priors` is a different plugin: it reads a stored ensemble of shape `(size, n_ensemble)` (the number of values of the variable by the number of ensemble members) from an `.npz` file with one array per variable. It requires `ensemble_file` and accepts an optional `key`, the array name, which defaults to the variable's name.
- **Confusing `box` with `[design.box]`.** `box` is a constraint plugin in `gmac_constraints`; its option `bounds` maps each variable to `[lower, upper]`. It is a different thing from the box that `lhs` reads in `[design.box]`.
- **Expecting `run` or `store` to launch simulations.** They only reuse forecasts or runs that already exist.

## What to read next

- The other pages in the plugins section of the guide, for the surrogate plugins that use a design plan and for the `priors` plugins.
- The guide's configuration pages, for where plugin choices and inputs are written in your configuration.
