---
audience: public
items:
  - cli:apex ert history-match
  - cli:apex plugins
  - cli:apex report
  - cli:apex resume
  - cli:apex run
  - cli:apex stop
  - cli:apex summary
  - cli:apex validate
  - config:history_match:method
  - config:history_match:prior
  - plugin:executors:ert
  - plugin:gmac_constraints:linear
  - plugin:gmac_transforms:state
  - plugin:methods:multilevel_esmda
  - plugin:priors:file
  - plugin:simulators:eclipse
  - plugin:simulators:ert
  - plugin:simulators:linear
  - plugin:simulators:opm_flow
  - plugin:simulators:pointwise
  - plugin:simulators:toy_reservoir
  - plugin:surrogate_designs:file
  - plugin:surrogate_designs:prior
  - plugin:surrogate_designs:run
---

# Simulators

A simulator plugin turns the inputs of one member (one realization of the ensemble) into outputs. This page covers the plugins in the `simulators` registry: `eclipse`, `ert`, `linear`, `opm_flow`, `pointwise` and `toy_reservoir`. It shows their options and defaults and how to configure one.

Some of these names also exist in other registries, where they are different plugins. `ert` is also an executor, `linear` is also a `gmac_constraints` plugin, `file` is a prior generator and a `surrogate_designs` plugin, `state` is a `gmac_transforms` plugin, and `prior` and `run` are `surrogate_designs` plugins. This page covers only the `simulators` registry.

## Goal

By the end of this page you will be able to:

- choose the right simulator plugin for your case;
- write the simulator section of a configuration in TOML;
- check it with `uv run apex validate` before you start a run with `uv run apex run`;
- stop, resume and inspect a run.

## Prerequisites

- An APEX run configuration (TOML). The examples below show the `[simulator]` section, plus the `[prior]` and `[method]` sections where they matter; add the simulator section to your file. `uv run apex validate` tells you what else is missing.
- For `eclipse`: Eclipse (E100 or E300) and its `eclrun` launcher installed.
- For `opm_flow`: OPM Flow installed (the executable is called `flow` by default).
- For `ert`: an ERT case file (`.ert`).
- For `eclipse` and `opm_flow`: a deck template file, that is, your simulator input deck (`.DATA`) stored as a Mako template. See "Deck templates" below.

## The plugins at a glance

Run `uv run apex plugins` to list every plugin with its options. Add `--json` for the full descriptions as JSON.

| Plugin | What it does |
| --- | --- |
| `eclipse` | Runs Eclipse (E100 or E300) through `eclrun` for one member in its work directory. |
| `ert` | Runs an ERT case's forward model. ERT runs it, through the `ert` executor. |
| `linear` | Computes `y = f(G x)` for a fixed matrix `G`, where `f` is the identity or `tanh`. |
| `opm_flow` | Runs OPM Flow for one member in its work directory. |
| `pointwise` | Computes `y_i = f(x_i)` per datum, where `x_i` is one value: a cell of the state or a fixed input. |
| `toy_reservoir` | Returns field totals of a toy waterflood, for optimization tests and demos. Its status is `validated`. |

Only `toy_reservoir` reports a status; the others report none.

## Steps

1. Pick the plugin from the table above.
2. Add a `[simulator]` section to your configuration. Its `name` is the plugin name, and its settings go in a `[simulator.options]` table.
3. Set every required option for that plugin (listed below). Leave the others at their defaults unless you need to change them.
4. Use only the options listed for that plugin. Each plugin rejects options it does not define.
5. Check the file with `uv run apex validate your-config.toml`. This validates the configuration and plans its cost; nothing is simulated. `apex validate` accepts a run, prediction, optimization, study or surrogate build configuration. Add `--json` to get the validation as JSON, or `--root` to choose the services root (default: `$APEX_HOME`, else `~/.apex/service`).
6. Start the run with `uv run apex run your-config.toml`.

### Stopping and continuing a run

A run proceeds in analysis steps: one analysis step is one update of the ensemble by the method (an iteration, for an iterative method). After each step the run saves a checkpoint, so it can be stopped and continued. The commands below take the run's directory, written `RUN_DIR`. If you do not know it, `apex summary` also accepts a folder that holds runs and searches it.

- `uv run apex run your-config.toml --max-steps 3` stops after 3 analysis steps; continue later with `uv run apex resume RUN_DIR`.
- `uv run apex stop RUN_DIR` asks a running run to stop at its next checkpoint.
- `uv run apex resume RUN_DIR` continues a stopped or interrupted run from its last checkpoint. It also accepts `--max-steps`.
- `--no-progress` turns off the progress display on standard error (it is on by default) for `apex run` and `apex resume`.

To look at results, use `uv run apex report RUN_DIR` (data mismatch history and performance metrics; add `--plots` to also write figures, `--output` to choose their directory, `--font-size` to set the font size) or `uv run apex summary PATHS` (every metric at every step; `--output` writes the Markdown and a CSV next to it, `--title` sets the title). `PATHS` can be run directories or folders holding runs.

## Options

### Deck templates

For `eclipse` and `opm_flow`, `deck_template_file` is a [Mako](https://docs.makotemplates.org) template of the `.DATA` deck. In practice it is your normal deck with the parts that vary replaced by Mako expressions such as `${case_dir}`. Two things are passed to it:

- `${case_dir}` is the folder named by the option `case_dir` (default: the template's folder). Use it in `INCLUDE` paths so that the deck finds its data files.
- `template_values` is a table of extra fixed values passed to the template.

Before, in the original deck:

```
INCLUDE
  'grid.grdecl' /
```

After, in the template:

```
INCLUDE
  '${case_dir}/grid.grdecl' /
```

`${...}` is substituted, so a deck must not contain a stray `${`.

If the template lives in one folder and the data files in another, set `case_dir` to the data folder:

```toml
[simulator]
name = "opm_flow"

[simulator.options]
deck_template_file = "templates/DECK.DATA.tmpl"
case_dir = "model"
```

Here `${case_dir}/grid.grdecl` resolves to `model/grid.grdecl`, while the template stays in `templates`.

### `eclipse`

Required: `deck_template_file`.

| Option | Type | Default |
| --- | --- | --- |
| `deck_template_file` | string (path) | required |
| `version` | `e100` or `e300` | `e100` |
| `executable` | string | `eclrun` |
| `eclrun_args` | list of strings | `[]` |
| `timeout_s` | number | `3600.0` |
| `keep_files` | boolean | `true` |
| `licenses` | integer or none | none |
| `template_values` | table or none | none |
| `transient_patterns` | list of strings | `[]` |
| `levels` | list of tables or none | none |
| `upscale` | table or none | none |
| `case_dir` | string (path) or none | none |

- `version`: `e100` is black oil (`eclrun eclipse`), `e300` is compositional.
- `executable`: the `eclrun` command, looked up on `PATH`.
- `eclrun_args`: extra `eclrun` arguments before the program, for example `["--version=2023.1"]` or `["--nocleanup"]`.
- `timeout_s`: wall-clock limit per run; exceeding it kills the run and fails the member.
- `keep_files`: keeps the member's deck and outputs. With `false`, everything is deleted after reading except the log, the deck, the `.PRT` and `.ECLEND` reports and the summary files.
- `licenses`: the number of Eclipse licences available. At most this many members run at once; none means no cap.
- `upscale`: one grid coarsening with Eclipse's `COARSEN`, applied to every member whatever its id. It is a table (the same table a level's `upscale` is, with keys such as `method`, `dim` and `max_trunc`; `uv run apex plugins --json` describes it). It is exclusive with `levels`. The deck template then receives two values: `level`, which is 0, and `coarse`, the `COARSEN` records that APEX makes from your table.

### `opm_flow`

Required: `deck_template_file`.

| Option | Type | Default |
| --- | --- | --- |
| `deck_template_file` | string (path) | required |
| `executable` | string | `flow` |
| `flow_args` | list of strings | `[]` |
| `timeout_s` | number | `3600.0` |
| `keep_files` | boolean | `true` |
| `template_values` | table or none | none |
| `transient_patterns` | list of strings | `[]` |
| `levels` | list of tables or none | none |
| `upscale` | table or none | none (refused) |
| `case_dir` | string (path) or none | none |

- `executable`: the OPM Flow command, looked up on `PATH`.
- `flow_args`: extra command-line arguments, for example `["--threads-per-process=1"]`.
- `timeout_s`: wall-clock limit per run; exceeding it fails the member.
- `keep_files`: with `false`, everything is deleted after reading except the log and the summary files, to save disk space.
- `upscale`: refused, because OPM Flow has no `COARSEN`. A coarse level needs its own deck instead.

### Options shared by `eclipse` and `opm_flow`

- `transient_patterns`: extra case-insensitive regular expressions. A failed run whose log matches one is transient, and the executor retries it. This is on top of built-in licence and file-system patterns.
- `levels`: leave it at none. APEX fills it in only when you use the `multilevel_esmda` method, which you configure in `[method]` (see "Fidelity levels").

### Fidelity levels

A multilevel ensemble splits its members over several models of different fidelity: a cheap coarse model and the expensive fine model. Each part is a level. The `multilevel_esmda` method (ES-MDA's schedule on such an ensemble) is configured in `[method]` with one table per level, coarsest first. Each level table has two required keys:

- `members`: how many ensemble members run on this level (at least 2). The members of all levels add up to `[prior] ensemble_size`.
- `weight`: the level's weight in the hybrid gain, the combined update that uses all levels. Weights are normalised to sum 1. The weight is separate from the member count, so a level with many cheap members can still get a small weight and a level with few expensive members a large one.

A level may also have its own `deck_template_file` or, for `eclipse`, an `upscale` table that coarsens the grid with Eclipse's `COARSEN`. OPM Flow has no `COARSEN`, so a coarse `opm_flow` level needs its own deck. A level that names none of these (no `deck_template_file`, `upscale`, `forward_file` or `matrix`) runs the fine model, that is, the deck in `[simulator.options]`.

APEX passes these levels on to the simulator, so set them in `[method]`, not in `[simulator.options]`.

An example with two levels (15 + 5 = 20 members). Here the 15 coarse members get weight 0.3 and the 5 fine members weight 0.7, so the fine model dominates the update although it has fewer members. The `[prior]` reads a stored ensemble with the `file` generator, so the `.npz` needs one array per state variable:

```toml
[prior]
ensemble_size = 20

[prior.generator]
name = "file"

[prior.generator.options]
ensemble_file = "prior.npz"

[method]
name = "multilevel_esmda"

[method.options]
inflation = [2.0, 2.0]

[[method.options.levels]]
members = 15
weight = 0.3
deck_template_file = "templates/COARSE.DATA.tmpl"

[[method.options.levels]]
members = 5
weight = 0.7

[simulator]
name = "opm_flow"

[simulator.options]
deck_template_file = "templates/FINE.DATA.tmpl"
```

The `inflation` factors `alpha_i` must satisfy sum of `1 / alpha_i` = 1, so `[2.0, 2.0]` is valid. The other sections a run needs (such as the data to match) are not shown; `uv run apex validate` reports what is missing from your file.

### `ert`

Required: `case_file`, `fields`, `eclbase`.

| Option | Type | Default |
| --- | --- | --- |
| `case_file` | string (path) | required |
| `fields` | table of tables of strings | required |
| `eclbase` | string | required |
| `responses` | `summary` or `storage` | `summary` |
| `results_program` | list of strings | `[]` |
| `step_parameters` | table of strings or none | none |
| `parameter_step` | string or none | none |
| `skip_forward_steps` | integer | `0` |

Terms: the run path is the directory in which ERT runs one member's forward model. A state variable is a quantity APEX updates, such as porosity.

- `case_file`: the ERT configuration (`.ert`).
- `fields`: one entry per field state variable. The key is the state variable's name in APEX; its value is a table with two strings: `keyword`, the field's ERT name (its GRDECL keyword), and `file`, the file in the run path that APEX writes the field to and the forward model reads. In the worked example below, the state variable `poro` has keyword `PORO` and file `poro.grdecl`.
- `eclbase`: the case's `ECLBASE`, the simulator's case name in the run path (`<IENS>` and `<ITER>` are replaced).
- `responses`: with `summary`, each realization's summary is read. With `storage`, the batch keeps the case's `OBS_CONFIG` and the responses of every observation type are read from the batch's ERT storage.
- `results_program`: used with `storage`; it is the program that reads the responses. When APEX builds the configuration from an ERT case (see below), it sets this for you. If you write the options by hand with `responses = "storage"`, set it yourself to `["python", "-m", "apex.integrations.ert.observations"]`. With the default `summary` you do not need it.
- `step_parameters`: for parameters that are not plain fields written through `fields`, but that ERT's own writers put into the run path: `GEN_KW` groups, surfaces, and fields in other formats or with transforms. The table maps each state variable (or property) to its ERT name. APEX saves their values in `apex_parameters.npz`.
- `parameter_step`: the forward-model step that writes those parameters, of the form `APEX_WRITE_PARAMETERS(<CASE>=...)`. It is put before the case's first `FORWARD_MODEL`. The two options go together: `step_parameters` says which parameters, `parameter_step` is the step that writes them. Leave both at none if all your variables go through `fields`. When you let APEX read the case (next section), it sets both for you.
- `skip_forward_steps`: the number of the case's first `FORWARD_MODEL` steps to leave out of every batch. These are steps that make `FORWARD_INIT` parameters, run once for the prior.

#### The `ert` simulator and the `ert` executor

The `ert` simulator describes what to run; the `ert` executor (a different plugin, in the `executors` registry) is what runs a forecast's members, as one ERT ensemble experiment, locally. The simulator is meant to be used with this executor. The executor has its own options: `workers` (default `1`, realizations ERT runs at once), `retries` (default `0`, resubmissions of a failed realization), `timeout_s` (default `86400.0`, the longest a batch may take) and `ert_executable` (default none: the `ert` in APEX's environment, else on `PATH`). `uv run apex plugins` lists them.

#### Letting APEX read the case

Instead of writing the `ert` options yourself, you can run:

```bash
uv run apex ert history-match my_case.ert
```

This history-matches the ERT case with APEX's methods; ERT runs the forward model. The case supplies the fields, observations and steps. Your APEX choices come from the `apex.toml` next to the case, or from a file you pass after the case:

```bash
uv run apex ert history-match my_case.ert my_choices.toml
```

That file holds one `[methods.<label>]` section per method to run, with a label of your choice; the options inside a section are those of the method you pick (see the methods plugin page).

Choose this route when you already have a complete ERT case and want APEX's methods on it. Write the `ert` options by hand when you want a configuration for `apex run`, `apex validate` and `apex resume`.

Flags:

- `--methods a,b` runs only the listed `[methods.<label>]` (default: all), for example `uv run apex ert history-match my_case.ert --methods a,b`.
- `--max-steps N` stops after N analysis steps; run the same command again to resume.
- `--no-progress` hides progress output (`--progress` is the default).
- `--no-write-back` stops APEX adding the iterates to the case's ERT storage. By default they are added, so you can inspect them in ERT's GUI (`--write-back` is the default).

### `linear`

Required: `outputs`, `variables`.

| Option | Type | Default |
| --- | --- | --- |
| `outputs` | list of lists of strings | required |
| `variables` | list of strings | required |
| `fields` | list of lists (each item a string or integer) | `[]` |
| `matrix` | array-like or none | none |
| `forward_file` | string (path) or none | none |
| `nonlinearity` | `none` or `tanh` | `none` |
| `fail_members` | list of integers | `[]` |
| `fail_above` | number or none | none |
| `flaky_members` | table of integers or none | none |
| `delay_s` | number | `0.0` |
| `resources` | table of integers or none | none |
| `levels` | list of tables or none | none |
| `write_files` | boolean | `false` |

The plugin computes `y = f(G x)`:

- `variables` lists the state variables stacked, in this order, into `x`. For example `["a", "b"]`.
- `outputs` has one `[time, datatype]` label for each scalar row of `G`, in row order. For example `[["1", "oil"], ["2", "oil"]]` is two rows.
- `fields` has `[time, datatype, size]` for each field output. Each adds `size` further rows of `G`, after the scalar ones, with keys `(time, datatype, 0..size-1)`.
- `matrix` or `forward_file` gives `G` with shape `(n_outputs, n_state)`: `matrix` directly, `forward_file` as an `.npz` holding it as `matrix`. Neither is marked required, but you need one of them.
- `nonlinearity` chooses `f`: `none` is the identity, `tanh` applies tanh.

The remaining options are test aids; leave them at their defaults for normal use:

- `fail_members`: member ids whose runs fail with `SimulationError`.
- `fail_above`: runs whose state has a value above this fail, so failures appear mid-run as iterates move.
- `flaky_members`: member id to the number of times its run fails transiently before it succeeds, to test the executors' retries.
- `delay_s`: seconds each run waits before answering.
- `resources`: machine-wide tokens each run holds, for example `{ cpu = 1 }`, to test admission.
- `write_files`: gives each run a work directory and writes `output.txt` there, to test work-directory handling such as `[output] keep_simulations`.
- `levels`: filled in for multilevel ensembles (see "Fidelity levels"); per level `first`, `size` and optionally its own `G` (`matrix` or `forward_file`). You do not set it yourself.

### `pointwise`

No required options. Each datum is `y_i = f(x_i)`, where `x_i` is one value: either a cell of a state variable or a fixed input.

| Option | Type | Default |
| --- | --- | --- |
| `datatype` | string | `y` |
| `function` | `identity`, `square` or `luo2019` | `square` |
| `variable` | string or none | none |
| `points` | list of numbers | `[]` |
| `points_file` | string (path) or none | none |

- `datatype` is the datatype of the data the plugin returns.
- `function` chooses `f`: `identity`, `square` (`x^2`) or `luo2019` (`sqrt(|x|^3 + 1)`).
- `variable` names the state variable whose cells are the inputs. Or, instead of `variable`, give fixed inputs with `points` (a list) or `points_file` (an `.npz` holding `points`).

### `toy_reservoir`

No required options. All have defaults.

| Option | Type | Default |
| --- | --- | --- |
| `start` | string | `2000-01-01` |
| `control` | string | `inj` |
| `oil_rate` | number | `20.0` |
| `water_rate` | number | `1.0` |

The plugin returns field totals of a toy waterflood.

- `start` is the simulation's start as an ISO date; `TIME` is the days since.
- `control` is the name of the controls block, which is the key of the member's state that holds the controls the plugin reads.
- `oil_rate` is the yearly oil per square root of pressure, so raising it scales up the oil totals.
- `water_rate` is the water per unit of pressure, so raising it scales up the water totals.

## Worked example

The `toy_reservoir` plugin is the quickest to try because it needs no external program. This section changes the oil rate from 20.0 to 25.0, which raises the oil totals, and keeps the other defaults:

```toml
[simulator]
name = "toy_reservoir"

[simulator.options]
start = "2000-01-01"
control = "inj"
oil_rate = 25.0
water_rate = 1.0
```

A small `linear` simulator with two variables and two outputs, `G` given inline:

```toml
[simulator]
name = "linear"

[simulator.options]
variables = ["a", "b"]
outputs = [["1", "oil"], ["2", "oil"]]
matrix = [[1.0, 0.0], [0.5, 2.0]]
nonlinearity = "none"
```

A `pointwise` simulator that squares every cell of the state variable `x`:

```toml
[simulator]
name = "pointwise"

[simulator.options]
datatype = "y"
function = "square"
variable = "x"
```

For Eclipse, set the required deck template and, if needed, the version and timeout:

```toml
[simulator]
name = "eclipse"

[simulator.options]
deck_template_file = "model/DECK.DATA.tmpl"
version = "e300"
timeout_s = 7200.0
```

The `opm_flow` section looks the same, but without `version`:

```toml
[simulator]
name = "opm_flow"

[simulator.options]
deck_template_file = "model/DECK.DATA.tmpl"
timeout_s = 7200.0
keep_files = false
```

An `ert` section sets its three required options. The state variable `poro` is written as the GRDECL keyword `PORO` to the file `poro.grdecl` in each run path:

```toml
[simulator]
name = "ert"

[simulator.options]
case_file = "my_case.ert"
eclbase = "MODEL"

[simulator.options.fields.poro]
keyword = "PORO"
file = "poro.grdecl"
```

These examples show only the simulator section (plus `[prior]` and `[method]` in the multilevel example); the rest of your run configuration goes in the same file. After editing, run:

```bash
uv run apex validate your-config.toml
```

This confirms the file is accepted and plans its cost, and it catches mistakes such as a misspelled option. Then start with:

```bash
uv run apex run your-config.toml
```

## Pitfalls

- **Wrong section layout.** The plugin name goes in `name` under `[simulator]`, and its settings go under `[simulator.options]`. Do not write a section named after the plugin.
- **Missing required options.** `eclipse` and `opm_flow` need `deck_template_file`; `ert` needs `case_file`, `fields` and `eclbase`; `linear` needs `outputs` and `variables`, and in practice `matrix` or `forward_file`. `pointwise` needs either `variable` or fixed inputs (`points` or `points_file`).
- **Unknown options.** Every simulator rejects options it does not define. Do not carry an `eclipse` option such as `version` over to `opm_flow`.
- **`upscale` on `opm_flow`.** It is refused; give a coarse level its own deck instead.
- **Fixed choices.** `version` accepts only `e100` or `e300`. `nonlinearity` accepts only `none` or `tanh`. `responses` accepts only `summary` or `storage`. `function` accepts only `identity`, `square` or `luo2019`.
- **`storage` without a reader.** With `responses = "storage"` written by hand, set `results_program` as described above.
- **Timeouts.** `timeout_s` defaults to `3600.0` seconds for `eclipse` and `opm_flow`. Raise it for long runs.
- **Disk use.** `keep_files` defaults to `true`, so member files are kept. Set it to `false` if you do not need them.
- **Executable names.** `executable` defaults to `eclrun` for `eclipse` and `flow` for `opm_flow`. Set it only if your installation uses a different name.
- **Setting `levels` by hand.** Set levels in `[method]` for `multilevel_esmda`; leave the simulator's `levels` alone.
- **Demo plugin.** `toy_reservoir` is meant for optimization tests and demos, not for real reservoir models.

## What to read next

- Run `uv run apex plugins --json` for the full description of every option.
- Use `uv run apex validate` on your configuration, then `uv run apex run`, and inspect results with `uv run apex report` or `uv run apex summary` on the run directory.
- The other plugin pages in this guide, for the components around a simulator: the `[prior]` generators (such as `file`) and the `[method]` algorithms (such as `multilevel_esmda`).
