---
audience: public
items:
  - cli:apex approve
  - cli:apex data-split
  - cli:apex gc
  - cli:apex mcp
  - cli:apex optimize
  - cli:apex pet-import
  - cli:apex plugins
  - cli:apex predict
  - cli:apex qaqc
  - cli:apex report
  - cli:apex resume
  - cli:apex run
  - cli:apex schema
  - cli:apex service token
  - cli:apex stop
  - cli:apex submit
  - cli:apex summary
  - cli:apex validate
  - cli:apex version
  - config:history_match:method
  - config:history_match:prior
  - config:history_match:validation
  - config:prediction:prediction
  - config:service:approval
  - config:service:chat
  - config:service:guests
  - config:service:service
  - plugin:priors:file
  - plugin:priors:gaussian
  - plugin:priors:gaussian_field
  - plugin:priors:geostatspy_sgsim
  - plugin:simulators:opm_flow
  - plugin:surrogate_designs:file
  - plugin:surrogate_designs:prior
  - plugin:surrogate_designs:run
---

# The apex commands

## Goal

This page is a tour of the `apex` commands: `apex approve`, `apex data-split`, `apex gc`, `apex mcp`, `apex optimize`, `apex pet-import`, `apex plugins`, `apex predict`, `apex qaqc`, `apex report`, `apex resume`, `apex run`, `apex schema`, `apex service token`, `apex stop`, `apex submit`, `apex summary`, `apex validate` and `apex version`. By the end you will know what each command does, which arguments it needs, and which flags change its behavior.

## Prerequisites

- APEX installed, with the commands run from the APEX folder as `uv run apex ...`. Check with `uv run apex version`.
- For most commands, a TOML configuration of your case. To see what a configuration kind accepts, use `uv run apex schema`.

## How the options work

- An **argument** is positional: you write its value without a flag.
- An **option** is given with a flag, such as `--output`.
- Some options are on/off switches. The first flag turns the switch on and the other flag turns it off, for example `--plots` and `--no-plots`. They are two positions of one switch, not aliases.
- Several commands take `--root`, the services root: the folder that the services (job submission, the run catalogue, approvals) use. Its default is `$APEX_HOME`, otherwise `~/.apex/service`. Override it only if you keep your services somewhere else.
- Several commands take `--progress` / `--no-progress`. Progress is shown on standard error: bars on a terminal, timestamped lines otherwise. It is on by default.

## Words used on this page

- **Plugin**: a named, swappable component that you choose by name in a configuration and give options. Plugins come in kinds: for example simulators (`opm_flow`), prior generators (`gaussian`, `file`, `gaussian_field`, `geostatspy_sgsim`) and surrogate designs (`file`, `prior`, `run`). `uv run apex plugins` lists them all.
- **Analysis step**: one step of a history-matching run. `--max-steps` of `apex run` and `apex resume` counts these. A small value such as `1` or `2` makes the run pause early; you then continue with `apex resume`.
- **Checkpoint**: a point from which a run can be continued. `apex stop` and `apex resume` work with checkpoints.
- **Iterate**: the state of the run at one iteration. The **posterior** is the result of the run, and it is what `apex qaqc` checks unless you ask for another iterate.
- **Accepted iteration**: an iteration of an optimization that the optimizer accepted. `--max-iterations` of `apex optimize` counts these.
- **Iterative method**: a history-matching method that improves the ensemble over several iterations, such as GIES. ES-MDA follows a fixed schedule and is not iterative in this sense.
- **ES**: ensemble smoother, the update that `apex qaqc` uses when its damping is `0`.
- **PET**: the toolkit whose history-matching configurations `apex pet-import` converts, and whose optimizers `apex optimize` uses. The QA/QC checks of `apex qaqc` are PET's.
- **Run directory**: the folder that holds one run. Most commands after `apex run` take it as `run_dir`. The examples write it as `runs/case_run`, a placeholder: use the directory of your own run. If you do not know it, point `apex summary` at the folder that holds your runs; it searches the folder and lists the runs it finds. `apex submit` prints the folder of the job it starts.

## The commands at a glance

| Command | What it does |
|---|---|
| `apex version` | Print the installed APEX version. |
| `apex plugins` | List every plugin with its options. |
| `apex schema` | Print the JSON Schema of a configuration kind. |
| `apex validate` | Validate a configuration and plan its cost; nothing is simulated. |
| `apex run` | Start a history-matching run. |
| `apex submit` | Run a configuration, or resume a run, in the job service's background. |
| `apex stop` | Ask a running run to stop at its next checkpoint. |
| `apex resume` | Continue a stopped or interrupted run from its last checkpoint. |
| `apex predict` | Forecast ensembles of a history-matching run beyond history. |
| `apex report` | Print the data mismatch history and performance metrics of a run. |
| `apex summary` | Summarise runs: every metric at every step. |
| `apex qaqc` | QA/QC of an iterate of a run. |
| `apex data-split` | Explore how to split production data for cross validation. |
| `apex optimize` | Minimise an objective with one of PET's optimizers. |
| `apex pet-import` | Convert a PET history-matching configuration into an APEX case. |
| `apex approve` | Approve a pending submission. |
| `apex gc` | Forget runs whose folder is gone, and prune what the service keeps. |
| `apex service token` | Print the REST API's bearer token, or manage guests' web-UI tokens. |
| `apex mcp` | Serve APEX's tools to an MCP host. |

## Inspecting APEX

### `apex version`

Prints the installed APEX version. It has no options.

### `apex plugins`

Lists every plugin with its options. Add `--json` (off by default) to get the full descriptions as JSON, the form meant for clients.

### `apex schema`

Prints the JSON Schema of a configuration kind, that is, what its TOML file accepts. The optional argument `kind` is one of `history_match`, `prediction`, `study`, `optimization`, `optimization_study` or `service`; the default is `history_match`.

```bash
uv run apex schema prediction
```

## Checking, running and controlling a run

### `apex validate`

Validates a configuration and plans its cost. Nothing is simulated, so it is a safe first step.

- `config` (required): a run, prediction, optimization, study or surrogate build (TOML).
- `--json`: print the validation as JSON.
- `--root`: the services root.

```bash
uv run apex validate case/run.toml
```

### `apex run`

Starts a history-matching run.

- `config` (required): the run configuration (TOML).
- `--max-steps`: stop after this many analysis steps; continue later with `apex resume`.
- `--progress` / `--no-progress`: show or hide progress (default: on).

The `[method]` section of the run configuration chooses the ensemble algorithm. Its `name` is required. The other options are `options`, `strategy`, `localization`, `damping`, `schedule`, `diagnostics` and `max_iterations` (integer, at least 1, default `10`, used by iterative methods). `uv run apex schema` shows exactly what the section accepts.

The `[prior]` section says how the initial ensemble is generated:

- `ensemble_size`: the number of members, at least 2. Optional when every variable is read from a file.
- `generator`: a plugin name alone, or a section with `name` and `options`. It applies to every state variable unless `[prior.variables.<name>]` overrides it for one.
- `variables`: per-variable generators.
- `groups`: variables drawn together by one joint generator, each with `name`, `options` and a list of `variables`.

Realisations are clipped to the state bounds.

```toml
[prior]
ensemble_size = 100
generator = "gaussian"
```

This draws 100 members with independent normals for every state variable. It is only the `[prior]` part of a run configuration.

The plugin `gaussian` takes `mean` (scalar, or one value per state entry; default `0.0`) and `std` (positive; default `1.0`). The plugin `file` requires `ensemble_file`, an `.npz` with one array per variable, and takes `key`, the array name (default: the variable's name). The plugins `gaussian_field` and `geostatspy_sgsim` both require `grid`, `[nx, ny, nz]`, whose product must equal the variable's size; their other options (`mean`, `variance`, `major_range`, `minor_range`, `azimuth`, `variogram`, `conditioning`) describe the variogram, and `geostatspy_sgsim` adds `max_neighbours` (default `20`). `gaussian_field` also has `exponent`, for the `stable` variogram.

### `apex submit`

Runs a configuration, or resumes a run, in the background of the job service, so the command does not have to stay open. Without `--wait` the command returns at once and the job carries on. With `--wait` it waits for the job to end.

`apex submit` prints the run directory (`folder: ...`). Use `apex report` on that directory to look at the result.

- `config` (optional): a run, prediction, optimization or surrogate build.
- `--resume`: resume this run, optimization or build directory instead of starting a configuration.
- `--kind`: `run`, `prediction`, `optimization` or `surrogate`. Default: taken from the file.
- `--max-steps`: stop after this many steps. A step is an analysis step for a run, an iteration for an optimization, a member run for a surrogate build.
- `--code`: which copy of the APEX code the job runs with: `live` (the code as it is now), `frozen` (the copy of the last commit; for a resume, the run's own copy) or a commit. Default: the `[jobs]` setting `cli_code`, which is `frozen`.
- `--priority`: `high`, `normal` or `low`. Default: `normal`.
- `--yes`: approve a large job without asking.
- `--approval-token`: a token approved with `apex approve`.
- `--force-new` / `--no-force-new`: run again even if an identical run exists. Default: off.
- `--wait` / `--no-wait`: wait for the job to end. Default: off.
- `--client`: the client name, for quotas and grants. Default: `user`.
- `--annotation`: an annotation `key=value`, repeatable. `experiment=NAME` lets a grant of `--client` for that experiment approve the job. Grants are part of the job service; see [Studies, the job service and approvals](../../getting_started/studies_and_approvals.md).
- `--root`: the services root.

```bash
uv run apex submit case/run.toml --priority low --wait
uv run apex submit case/run.toml --code live
```

The first command submits the run in `case/run.toml` with low priority and waits for the job to end. The second runs the job with the code as it is now instead of the frozen copy.

The job service is set up in the `[service]` section of `service.toml` in the services root (`~/.apex/service`, or `$APEX_HOME` when it is set). Its options are `max_concurrent_jobs` (integer, at least 1, default `2`), `poll_s` (number greater than 0, default `1.0`), `max_retries` (integer, at least 0, default `2`) and `routines` (boolean, default `true`).

```toml
[service]
max_concurrent_jobs = 2
poll_s = 1.0
max_retries = 2
routines = true
```

This is the section with all four options at their defaults.

### `apex stop`

Asks a running run to stop at its next checkpoint. The run stops when it reaches that checkpoint, not necessarily when you type the command. `apex resume` continues it. The one argument, `run_dir` (required), is the directory of a running run.

### `apex resume`

Continues a stopped or interrupted run from its last checkpoint.

- `run_dir` (required): the directory of the run to continue.
- `--max-steps`: stop after this many analysis steps; continue later with `apex resume` again.
- `--progress` / `--no-progress`: show or hide progress (default: on).

### `apex predict`

Forecasts the ensembles of a history-matching run beyond history. You need a finished history-matching run first; `run_dir` in the prediction configuration points to its directory.

- `config` (required): the prediction configuration (TOML).
- `--progress` / `--no-progress`: show or hide progress (default: on).

The configuration has a `[prediction]` section and a `[prediction.outputs]` section. Required in `[prediction]`: `name` and `run_dir`. Required in `[prediction.outputs]`: `vectors`, summary vectors or shell-style patterns such as `WOPR:*`. Other options of `[prediction]`:

- `ensembles`: which ensembles to forecast: `posterior`, `prior`, `iteration:<k>` and, in synthetic cases, `truth`. At least one.
- `include_mean_model`: also forecast each ensemble's mean model. Default: `false`.
- `check_history`: fail unless the forecast reproduces the run's stored forecasts over the history period. Default: `true`.
- `percentile_convention`: `percentile` (p10 is the 10th percentile, the default) or `exceedance` (SPE-PRMS labels: P90 is the value exceeded with 90 % probability, the 10th percentile).
- `scores`: a list of strings naming forecast scores against the truth. It is for synthetic cases, together with `truth` in `ensembles`. `uv run apex schema prediction` prints what the section accepts.
- `output_dir`: default `<run_dir>/predictions/<name>`.
- `seed`: the seed of the prediction's own draws. Default: derived from the run's seed and the prediction's name. It is refused when nothing in the prediction draws.
- `truth_is_simulator` (default `false`) and `physics_only` (default `false`): for a run with a model-error model. With `truth_is_simulator`, `truth` is forecast by the simulator alone; without it, `truth` is refused for such a run. With `physics_only`, the members are forecast with the simulator alone, without the model-error residual, which tells whether the parameters themselves improved; the history check then compares with the run's stored forecasts less its stored residuals.

`[prediction.outputs]` also takes `times`: `report` (every report time, the default) or a list of ISO dates.

A minimal file, saved as `case/predict.toml`:

```toml
[prediction]
name = "forecast1"
run_dir = "runs/case_run"
ensembles = ["posterior", "prior"]

[prediction.outputs]
vectors = ["WOPR:*"]
```

This forecasts the posterior and prior ensembles of the run in `runs/case_run` for every oil-rate vector of the wells, at every report time. Replace `run_dir` with the directory of your own finished run. Then check the file and forecast:

```bash
uv run apex validate case/predict.toml
uv run apex predict case/predict.toml
```

`apex validate` checks your file and plans its cost; `apex predict` makes the forecast. `apex report` also accepts the directory of a prediction.

### `apex optimize`

Minimises an objective with one of PET's optimizers (EnOpt, GenOpt, SmcOpt, ...). `uv run apex schema optimization` prints what the optimization configuration accepts.

- `config` (optional): the optimization configuration (TOML).
- `--resume`: continue the optimization run in this directory.
- `--max-iterations`: stop after this many accepted iterations (resumable).
- `--progress` / `--no-progress`: show or hide progress (default: on).

```bash
uv run apex optimize case/optimize.toml --max-iterations 5
uv run apex optimize --resume path/to/optimization_run
```

The first command stops after 5 accepted iterations. The second continues the optimization run in the directory you give; replace the path with your own.

## Looking at results

### `apex report`

Prints the data mismatch history and the performance metrics of a run.

- `run_dir` (required): the directory of a run or of a prediction.
- `--plots` / `--no-plots`: also write the result figures (PNG and PDF). Default: off.
- `--output`: the directory for the figures. Default: `RUN_DIR/report`.
- `--font-size`: font size of the figures in points. Default: `12.0`.

### `apex summary`

Summarises runs, with every metric at every step (iterates, forecasts, optimization steps).

- `paths` (required): run directories, or folders holding runs (these are searched).
- `--output`: write the Markdown here, and the CSV next to it, instead of standard output.
- `--title`: the title of the report. Default: `Results summary`.

Because folders are searched, `apex summary` is also a way to find the run directories inside a folder.

### `apex qaqc`

QA/QC of an iterate of a history-matching run, with PET's checks. The report shows:

- **coverage**: whether the observations fall within the spread of the ensemble;
- **Mahalanobis scores**: how far the ensemble's data are from the observations, scaled by the uncertainties;
- **Kalman gains**: the weights the update gives to the data mismatch when it changes the parameters;
- **movement**: how far the parameters have moved.

By default it checks the posterior. Look first at coverage: observations far outside the ensemble spread, or large Mahalanobis scores, mean the ensemble does not describe the data well. Then look at movement: parameters that moved very far may be overfitting, and parameters that hardly moved were not constrained by the data.

- `run_dir` (required): the directory of a history-matching run.
- `--iteration`: the iterate to check. Default: the posterior. The iterates of your run are the steps that `apex report` or `apex summary` list for it.
- `--output`: the directory for the report. Default: `RUN_DIR/qaqc`.
- `--damping`: the lambda of the Kalman gains. `0` means ES, with no damping. Default: `0.0`.
- `--font-size`: font size of the figures in points. Default: `12.0`.

```bash
uv run apex qaqc runs/case_run --damping 0.5 --output runs/case_run/qaqc_damped
```

This checks the posterior of the run in `runs/case_run` with a damping of `0.5` and writes the report to `runs/case_run/qaqc_damped`. Replace the path with your own run.

## Cross validation and PET

### `apex data-split`

Explores how to split production data for cross validation. In cross validation you hold back a group of wells (a CV set), match the model to the rest, and check how well it predicts the held-back wells. This command explores candidate CV sets and writes results and figures. It needs only the run configuration of your case; you do not have to write a `[validation]` section first. The case must have at least two wells: with one well the command stops with the error "cross validation needs at least two wells".

- `config` (required): the run configuration (TOML) of the case.
- `--prior-run`: optional. A run of the same case that has a prior forecast, used for ensemble redundancy.
- `--max-cv`: optional. The largest candidate CV set, in wells. A larger cap means more candidate sets and more time; for a small first exploration, start with `--max-cv 3`.
- `--output`: the directory for the results. Default: a `data_split` folder in the directory of the configuration.
- `--font-size`: font size of the figures in points. Default: `12.0`.

```bash
uv run apex data-split case/run.toml --max-cv 3 --output case/split --font-size 14
uv run apex data-split case/run.toml --prior-run runs/prior_forecast --max-cv 3
```

The first command explores candidate splits of at most 3 wells for the case in `case/run.toml` and writes results and figures (font size 14) to `case/split`. The second also passes a run with a prior forecast; replace `runs/prior_forecast` with your own such run.

Once you have chosen a split, apply it in the `[validation]` section of the run configuration. The options are:

- `cv`: the cross-validation data. They are forecast at every iteration but never matched; their mean-square normalized data mismatch picks the posterior (the iterate where it is lowest).
- `test`: data that are only scored, never matched and never used to stop, to check that cross validation works.
- `history_matching`: the data that are matched. By default, every scalar datum that is in neither `cv` nor `test`.
- `stopping`: the rule that stops the run early. It needs `cv`. The default is the `patience` rule with `patience = 2`: the run stops early once the CV mismatch stops improving, and `patience` sets how many iterations it tolerates. `"select"` turns early stopping off: the run goes on to its usual end, and the posterior is still the iterate with the lowest CV mismatch.

Each of `cv`, `test` and `history_matching` is a data selection with `wells`, `datatypes`, `keywords` and optionally `times`; at least one of `wells`, `datatypes` and `keywords` must be given. Only iterative methods (for example GIES) take CV; ES-MDA's fixed schedule does not. Field data, such as seismic, are always history-matching data and cannot be put in `cv` or `test`. Without `cv` the method runs unchanged.

Hold back one well:

```toml
[validation]
cv = { wells = ["PRO3"] }
```

This is only the `[validation]` part; the rest of the run configuration stays as it is.

The `patience` rule assumes a roughly V-shaped CV curve. If the CV mismatch may first rise and then fall, use `stopping = "select"` or a larger patience; otherwise the run stops early and keeps the prior. To choose the patience yourself, write the rule as a section with its options:

```toml
[validation]
cv = { wells = ["PRO3"] }
stopping = { name = "patience", options = { patience = 4 } }
```

This tolerates more iterations without improvement before the run stops.

### `apex pet-import`

Converts a PET history-matching configuration into an APEX case.

- `pet_config` (required): the PET TOML configuration.
- `output_dir` (required): the directory for the APEX case.
- `--prior`: a stored prior ensemble (`.npz`), if the configuration samples one.
- `--simulator`: the APEX simulator for the runfile. Default: `opm_flow`.
- `--seed`: the run seed. Default: the seed of the configuration.
- `--truth`: the true model (`.npz`, one array per variable). Giving it makes the case synthetic.
- `--pet-geometry` / `--intended-geometry`: one switch for the prior correlation geometry. `--pet-geometry` (the default) uses the geometry that PET actually samples; `--intended-geometry` turns that off and uses the geometry that PET's keywords describe. Keep the default to reproduce PET's own prior.
- `--grid-file`: an EGRID of the deck, for geophysical data. Its active cells fix the AVO traces and the gravity and displacement stations.
- `--avo-angles-checked` / `--no-avo-angles-checked`: import multi-angle AVO data known to hold each angle's own traces. SimulatorWrap's data does not: it gives every angle the last one's. Default: off.

```bash
uv run apex pet-import pet/config.toml apex_case --seed 7
```

This reads `pet/config.toml`, fixes the seed at 7 and writes the APEX case to `apex_case`. Replace the paths with your own. If your PET configuration samples a stored prior, add `--prior` with the path to that `.npz` file.

#### The simulator `opm_flow`

The simulator `opm_flow` runs OPM Flow for one member in its work directory. Its one required option is `deck_template_file`, the Mako template of the `.DATA` deck. The others are optional:

- `executable`: the OPM Flow command, looked up on `PATH`. Default: `flow`.
- `flow_args`: extra command-line arguments, for example `["--threads-per-process=1"]`. Default: none.
- `timeout_s`: wall-clock limit per run; exceeding it fails the member. Default: `3600.0`.
- `keep_files`: keep the member's deck and outputs. With `false`, everything but the log and the summary files is deleted after reading, to save disk space. Default: `true`.
- `template_values`: extra fixed values passed to the template.
- `transient_patterns`: extra case-insensitive regular expressions; a failed run whose log matches one is treated as transient and retried, on top of the built-in licence and file-system patterns.
- `case_dir`: the folder that `${case_dir}` names in the template (its `INCLUDE` paths). Default: the template's folder.

Print every plugin option with `uv run apex plugins`.

#### Surrogate designs

Three surrogate-design plugins are listed by `uv run apex plugins`, and none has options. They are used by surrogate builds, which `apex validate` can check and `apex submit` can run (`--kind surrogate`). The plugin `file` takes the columns of a stored ensemble, of the state or of controls (`ensemble_file`). The plugin `prior` draws from the case's prior generators, so fields keep their geostatistics. The plugin `run` uses the forecasts a history-matching run already holds (`run_dir`), so it needs no simulator runs. The surrogate design `prior` and the `[prior]` section of a run configuration share a name but are different things.

## Housekeeping and integration

### `apex approve`

Approves a pending submission. Afterwards you submit it again with its token.

- `token` (required): the pending approval's token.
- `--root`: the services root.

Some submissions need a person's approval before they run. The `[approval]` section of `service.toml` (in the services root, `~/.apex/service` or `$APEX_HOME`) decides when. Both options are integers of at least 1:

- `max_runs`: a limit on the number of runs. Default: `20`.
- `max_simulator_runs`: a limit on the number of simulator runs. Default: `20000`.

`uv run apex schema service` prints the sections the service configuration accepts. See [Studies, the job service and approvals](../../getting_started/studies_and_approvals.md) for how the service works.

```toml
[approval]
max_runs = 20
max_simulator_runs = 20000
```

This is the section with both options at their defaults.

To get a large job started, `apex submit` offers `--yes`, which approves on the spot, or `--approval-token`, which takes the token of a pending approval. The token route has three steps:

1. Submit the configuration. A submission that needs approval is held as a pending approval with a token. Take the token from the output.
2. Approve it with `apex approve`.
3. Submit the same configuration again, giving the token to `--approval-token`.

```bash
uv run apex submit case/run.toml
uv run apex approve TOKEN
uv run apex submit case/run.toml --approval-token TOKEN
```

Replace `TOKEN` with the token of your pending approval and the path with your own configuration.

### `apex gc`

Forgets runs whose folder is gone, and prunes what the service keeps. The switches add further clean-up and are all off unless you ask for them.

- `--root`: the services root.
- `--chats` / `--no-chats`: also apply the chat history's limits now (`[chat]` `retention_days` and `max_history_mb`). Default: off.
- `--guests` / `--no-guests`: also apply the guests' limits now (`[guests]` `retention_days` and `max_storage_mb`; guests' work only). Default: off.
- `--code` / `--no-code`: also remove frozen copies of APEX that no job or process uses and that are older than `[jobs]` `keep_code_days`, and run the maintenance tasks installed in your service. Default: off.
- `--dry-run` / `--no-dry-run`: with `--code`, list what would go and remove nothing. Default: off.

```bash
uv run apex gc --code --dry-run
```

This lists what the clean-up would remove, without removing anything. Run it first, then repeat without `--dry-run` if the list is what you expect.

The `[chat]` section of the service configuration covers the chat assistant of the web UI. Two options set the history limits: `retention_days` (default `92.0`) and `max_history_mb` (default `200.0`). Others include `max_turns_per_chat` (default `500`), `context_turns` (default `20`), `max_model_calls` (default `10`), `tool_timeout_s` (default `120.0`), `isolate_tools` (default `true`) and `stream` (default `true`).

```toml
[chat]
retention_days = 92.0
max_history_mb = 200.0
```

This is the section with the two history limits at their defaults.

The `[guests]` section limits work that a guest of the web UI submitted; the owner's work and that of other local programs (the CLI, the Python client) is never pruned. Both options are numbers greater than 0:

- `retention_days`: how long guests' work is kept, in days. Default: `30.0`.
- `max_storage_mb`: how much guests' work is kept, in MB. Default: `500.0`.

```toml
[guests]
retention_days = 30.0
max_storage_mb = 500.0
```

This is the section with both options at their defaults.

### `apex service token`

Prints the REST API's bearer token. The token is created on first use and readable by you only. A client that talks to the API sends it as its bearer token.

- `--root`: the services root.
- `--rotate` / `--no-rotate`: replace the token; old clients are refused. Default: off.
- `--ui`: print a guest's web-UI token instead of the API token. The guest sees only their own work, within `<root>/ui_access.toml`. Default: off.
- `--guest`: with `--ui`, the guest whose token you want; each guest has a token of their own. Default: `guest`.
- `--revoke` / `--no-revoke`: with `--ui`, delete the guest's token; it is refused at once. Default: off.
- `--list-guests`: list the guests who have a token, and when each expires.
- `--owner`: with `--ui`, print the owner's web-UI token. The web UI does not accept the API token, so the owner needs this one. It expires, unlike the API token. Default: off.

```bash
uv run apex service token
uv run apex service token --ui --guest alice
uv run apex service token --ui --owner
uv run apex service token --list-guests
```

The commands print, in order: the API token, the web-UI token of the guest `alice`, the owner's web-UI token, and the list of guests who have a token.

### `apex mcp`

Serves APEX's tools to an MCP host, a client such as Claude Code that calls those tools. MCP support is the `mcp` extra, installed by default.

- `--http`: serve Streamable HTTP at `HOST:PORT`, behind the API token of `apex service token`. Default: stdio.
- `--client`: the client name, for quotas and the call log. Default: `mcp`.
- `--model`: the model driving the calls, for the log.
- `--budget-runs`: the number of simulator runs this session may submit.
- `--root`: the services root.

With stdio (the default), the host starts the command itself and talks to it through standard input and output, so no address and no token are needed. With `--http`, the command runs as a server at `HOST:PORT`; give the token printed by `uv run apex service token` to the host in its own settings.

```bash
uv run apex mcp --http 127.0.0.1:8770 --client myclient --budget-runs 10
```

This serves over HTTP at `127.0.0.1:8770`, names the client `myclient`, and lets the session submit at most 10 simulator runs.

## Worked example: a run from start to finish

```bash
uv run apex validate case/run.toml
uv run apex run case/run.toml --max-steps 2
uv run apex resume runs/case_run
uv run apex report runs/case_run --plots
uv run apex qaqc runs/case_run
uv run apex summary runs --output summary.md
```

1. `apex validate` checks the configuration and plans its cost without simulating anything.
2. `apex run` starts the run and stops after 2 analysis steps.
3. `apex resume` continues from the last checkpoint. `runs/case_run` is a placeholder for the run directory of your own run (see "Run directory" above for how to find it).
4. `apex report` prints the mismatch history and metrics and writes the figures to `runs/case_run/report`.
5. `apex qaqc` checks the posterior and writes its report to `runs/case_run/qaqc`.
6. `apex summary` searches `runs` for runs and writes a Markdown summary to `summary.md`, with a CSV next to it.

With a finished run you can forecast it with `apex predict`, as shown above. To pause a run that is still going, use `apex stop runs/case_run`, then `apex resume runs/case_run` later.

## Pitfalls

- Positional arguments are required where listed: `config` for `apex run`, `apex predict`, `apex validate` and `apex data-split`, and both `pet_config` and `output_dir` for `apex pet-import`.
- `apex optimize` and `apex submit` take `config` as optional, because you can continue with `--resume` instead.
- `--pet-geometry` and `--intended-geometry`, like `--chats` and `--no-chats`, are the on and off positions of one switch, not aliases.
- `--max-steps` and `--max-iterations` only pause the work. Continue with `apex resume`, `apex optimize --resume` or `apex submit --resume`.
- `apex stop` stops the run at its next checkpoint, so the run may continue for a while after you ask.
- The `--chats`, `--guests` and `--code` switches of `apex gc` are off unless you ask; use `--dry-run` with `--code` to look before you remove. `--dry-run` has no effect without `--code`.
- `--code` of `apex submit` takes one value (`live`, `frozen` or a commit); it is not the same switch as `--code` of `apex gc`.
- `apex data-split` needs at least two wells, and `--max-cv` counts wells, not data points.
- `stopping` in `[validation]` needs `cv`, and `cv` needs an iterative method; ES-MDA cannot use it.
- `--rotate` of `apex service token` refuses every client that still uses the old token.
- `--truth` is for synthetic cases and expects one array per variable.
- `--avo-angles-checked` is only for data you know holds each angle's own traces. Leave it off for SimulatorWrap's data.
- `apex submit` returns at once unless you add `--wait`.

## What to read next

- [Studies, the job service and approvals](../../getting_started/studies_and_approvals.md), for the service configuration that `apex submit`, `apex approve` and `apex gc` rely on, and for grants.
- The pages of this guide on the configuration sections, to understand the TOML files that `apex run`, `apex predict` and `apex validate` take.
- The output of `uv run apex schema` for the kind of configuration you want to write.
- The output of `uv run apex plugins` to see which plugins and options are available.
