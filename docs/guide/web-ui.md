---
audience: public
items:
  - cli:apex approve
  - cli:apex gc
  - cli:apex optimize
  - cli:apex plugins
  - cli:apex predict
  - cli:apex report
  - cli:apex resume
  - cli:apex run
  - cli:apex stop
  - cli:apex study compare
  - cli:apex submit
  - cli:apex summary
  - cli:apex validate
  - config:history_match:method
  - config:optimization:objectives
  - config:optimization:optimization
  - config:prediction:prediction
  - config:service:approval
  - config:service:chat
  - config:service:guests
  - config:service:service
  - config:service:workspace
  - plugin:methods:esmda
  - plugin:methods:gies
  - plugin:methods:gn_enrml
  - plugin:methods:lm_enrml
  - plugin:priors:file
  - plugin:surrogate_designs:file
  - plugin:surrogate_designs:prior
  - plugin:surrogate_designs:run
  - plugin:update_strategies:approx
  - plugin:update_strategies:full
  - webui:agents
  - webui:editor
  - webui:examples
  - webui:job
  - webui:jobs
  - webui:optimization
  - webui:optimizations
  - webui:plugins
  - webui:prediction
  - webui:run
  - webui:runs
  - webui:studies
---

# The web UI

## Goal

By the end of this lesson you will know what each page of the APEX web UI shows, how to move between the pages, and how to follow a piece of work from an example configuration to its results, including a forecast (prediction).

Two pages matter from the first minute. The `editor` page is where you open, edit, validate and save a TOML file. A configuration you submit from the web UI then appears on the `jobs` page. The `agents` page lists APEX's public agents and how to run each from the web UI (see [the agents page](agents.md)).

## Prerequisites

- A running APEX web UI that you can open in your browser.
- A terminal is optional, with one exception: if a submission is held for approval, you need a terminal to run `uv run apex approve TOKEN` before you submit it again.
- Every APEX command on this page is typed as `uv run apex ...` from the APEX folder, the folder you installed or cloned APEX into when you followed the README's installation. To check that you are in it, run `uv run apex plugins`: if it prints a list of plugins, you are in the right place.
- Work is started from the web UI itself: the `editor` page's submit, or a launch made through the web UI's chat assistant. The assistant is configured by the `[chat]` section of `service.toml`, a file in the services root (explained under "Words used on this page"). If you are new, you can ignore it.
- `jobs` lists only what you submitted from the web UI; work started from a terminal is not listed. If you are new, start work from the `editor`. The terminal commands `uv run apex run`, `uv run apex optimize` and `uv run apex predict` are for when you want to run something yourself without the web UI.

The pages `jobs`, `runs`, `optimizations` and `studies` are empty until work has been submitted from the web UI.

## Words used on this page

- **Job**: one piece of work you submitted from the web UI. The service runs it in the background, and `jobs` lists it with its kind, state and progress.
- **Services root**: the folder where APEX keeps its service data, including the record of your jobs and `service.toml`. The default is `$APEX_HOME` if that variable is set, else `~/.apex/service`.
  - To see what your terminal uses, run `echo "$APEX_HOME"`. A path means that is the root; an empty line means the default applies. (This is a shell command, not an APEX command.)
  - If you started the web UI from a terminal, it used the `APEX_HOME` of that terminal. If someone else runs it, ask which services root it uses.
  - To give your terminal a root, run `export APEX_HOME=/path/to/root`. You can instead add `--root /path/to/root` to a single command. `apex submit`, `apex validate`, `apex study compare`, `apex approve` and `apex gc` accept `--root`.
- **Section labels such as `history_match:method`**: names the plugin reference uses for a configuration section; you never type them. `history_match:method` is the `[method]` section of a history-matching configuration. `prediction:prediction` is `[prediction]`. `optimization:optimization` is `[optimization]` (it needs a `name` and a `seed`), and `optimization:objectives` is the list of objectives of an optimization. `service:service`, `service:approval`, `service:workspace`, `service:chat` and `service:guests` are the `[service]`, `[approval]`, `[workspace]`, `[chat]` and `[guests]` sections of `service.toml`.
- **Service settings** (`service:service`, the `[service]` section of `service.toml`): `max_concurrent_jobs` (default 2) is how many jobs may run at the same time. `poll_s` (default 1.0), `max_retries` (default 2) and `routines` (default true) are housekeeping settings of the job service. If you are new, leave all four at their defaults.
- **Workspace**: the folders whose `.toml` files the `editor` lists and may write. They are the `roots` of the `[workspace]` section of `service.toml`; when `roots` is empty, the workspace is the `configs` folder of the services root.
  - Runs, studies and drafts submitted from the web UI are written under the `ui_folder` (default `UI`) of the first root: your own to the literal folder `UI/owner/`, a guest called `<name>` to `UI/guests/<name>/`.
  - A terminal command that takes a configuration needs the path of the file. This page uses `my_configs/config.toml` as a stand-in; replace it with the real path.
- **Plugin**: a named, selectable component of APEX, such as an ensemble method, an update strategy or a source of prior ensembles. You choose a plugin by its name in a configuration and give it options. `plugins` lists them all.
- **Workflow** and **registry**: a workflow is the kind of work a configuration is for (a history-matching run, a prediction). A registry is a named group of plugins of one kind within a workflow, as `plugins` shows them. For example, `file` of the `priors` registry reads a stored ensemble from an `.npz` file. The `surrogate_designs` registry has `file` (columns of a stored ensemble), `prior` (draws from the case's prior generators) and `run` (the forecasts a history-matching run already holds, with no simulator runs).
- **History-matching run**: a run that adjusts an ensemble (a set of model versions differing in their uncertain inputs) to match observed data. Its `[method]` section names the algorithm from the `methods` registry and takes `max_iterations` (default 10) for iterative methods. The methods you will meet are `esmda` (a fixed schedule of inflation factors, one per step), `gies`, `gn_enrml` and `lm_enrml`.
- **Run and simulator run**: a *run* is one piece of work such as one history-matching run. A *simulator run* is one execution of the simulator for one ensemble member at one step. So one run contains many simulator runs. The two approval limits count them separately (see "Approval").
- **Analysis step**: one update of the ensemble against the data. With `esmda` there is one analysis step per inflation factor in `inflation`. The charts of `run` show the metrics at every step, and `--max-steps` counts these steps. For the iterative methods, `max_iterations` is the budget of iterations the method may use.
- **Strategy**: the update strategy of a method, a plugin of the `update_strategies` registry. `approx` is an approximate update that suits `esmda`. `full` is a full Levenberg-Marquardt update with a prior-increment term; it works with `gies`, `lm_enrml` and `gn_enrml` and is refused with `esmda`.
- **Data mismatch**: how far the simulated results are from the observed data. `run` charts it at every step.
- **Checkpoint**: a point where a run saves its state so it can be continued. A stop request takes effect at the next checkpoint.
- **Run directory**: the folder of one run. `apex stop`, `apex resume` and `apex report` take it; `apex summary` takes run directories or folders holding runs. See "Finding your run directory".
- **Annotation**: a `key=value` label attached with `uv run apex submit --annotation key=value`. `runs` can be filtered by annotation.
- **Prediction**: a forecast of a history-matching run's ensembles beyond the history. `prediction` shows its percentiles and forecast scores. See "Getting a prediction to show".
- **Synthetic case**: a test case whose observed data were generated from a known true model, so the truth is available to compare with. If your data are real observations, your run is not synthetic.
- **Front**: with several objectives, the set of best trade-offs. `optimization` shows it.
- **Study**: a set of variants you compare. Opening one in `studies` shows each method and variant's metrics over the replicates.
- **Surrogate build**: a stand-in model for the simulator. The web UI lists your builds and checks; opening a build shows its runs, its gate on the held-out runs (runs kept aside to test it), its timings, a check on new runs and its agents. You can ignore this for now.
- **Approval**: a large submission is held until a person approves it. The `[approval]` section sets the limits: `max_runs` (default 20) for runs and `max_simulator_runs` (default 20000) for simulator runs.

## How the UI is organised

Every route is written after a `#` in the address bar, for example `#/jobs`. Pages describing one item (`job`, `run`, `optimization`) are reached by opening an entry from the matching list; you never type the `{job}`, `{run}` or `{optimization}` part. The `prediction` page has no list in front of it: open `#/prediction` directly, after a prediction has been run (see "Getting a prediction to show").

### Setting up and configuring

| Page | Route | What it shows |
|---|---|---|
| `examples` | `#/examples` | The examples catalogue by workflow. Copy one into your workspace. |
| `editor` | `#/editor` | The workspace's configurations. Open, edit, validate and save a TOML file. |
| `plugins` | `#/plugins` | Every plugin by workflow and registry, with its options and defaults. |
| `agents` | `#/agents` | APEX's public agents: what each does and how to run it from the web UI. |

![The examples page](img/webui-examples.png)

![The editor page](img/webui-editor.png)

![The plugins page](img/webui-plugins.png)

The picture of `plugins` was taken with some optional add-on packages installed, so its tab counts may be a little higher than yours.

![The agents page](img/webui-agents.png)

The pictures of `editor` and `agents` may differ in detail from the pages you see, because both pages have changed since the pictures were taken.

### Following work in progress

| Page | Route | What it shows |
|---|---|---|
| `jobs` | `#/jobs` | Every job you submitted from the web UI: kind, state, progress and when it ran. Open one to follow it. Work started from a terminal is not listed. |
| `job` | `#/jobs/{job}` | One job's live events and progress, with Stop and Resume, and links to its runs. |

![The jobs page](img/webui-jobs.png)

![A single job](img/webui-job.png)

### Looking at results

| Page | Route | What it shows |
|---|---|---|
| `runs` | `#/runs` | The runs you can see, filterable by annotation, with their method and state. |
| `run` | `#/runs/{run}` | One run's summary and its performance metrics at every step, as charts. |
| `optimizations` | `#/optimizations` | Your optimizations and their state. |
| `optimization` | `#/optimizations?path={optimization}` | One optimization's objective over its steps, and its front with several objectives. |
| `studies` | `#/studies` | Your studies and their state. Open one to see its comparison. |
| `prediction` | `#/prediction` | A prediction's percentiles and forecast scores. |

![The runs page](img/webui-runs.png)

![A single run](img/webui-run.png)

![The optimizations page](img/webui-optimizations.png)

![A single optimization](img/webui-optimization.png)

![The studies page](img/webui-studies.png)

![The prediction page](img/webui-prediction.png)

For a study's comparison from a terminal, use `uv run apex study compare NAME` (replace `NAME` with the study's name; `--json` gives JSON, and `--metric` takes a `'metric:label'` and can be repeated).

## Steps

1. Open the web UI. Start at `examples` if you are new, or at `jobs` if you already have work going.
2. In `examples`, use the copy action on the entry you picked (each entry has its own, not the page header). The new file is then listed in the `editor`; that is how you know the copy worked.
3. While editing, look up plugin names, options and defaults in `plugins` instead of guessing. In a terminal:

   ```bash
   uv run apex plugins --json
   ```

   Without `--json` it lists every plugin with its options; with `--json` you get full descriptions as JSON.
4. Validate before you rely on a file. In the `editor`, open the file, edit it, use its validate control and read what it reports: problems, if any, and the plan of the cost. From a terminal:

   ```bash
   uv run apex validate my_configs/config.toml
   ```

   It accepts a run, prediction, optimization, study or surrogate build configuration, reports problems and plans the cost without simulating. A clean validation reports no problems. `--json` gives the same validation as JSON; `--root` names the services root.

   **Reading the plan.** The plan states how many runs and how many simulator runs the work would need. Compare each number with its own approval limit: runs with `max_runs` (default 20), simulator runs with `max_simulator_runs` (default 20000). For illustration only: a single history-matching run counts as 1 against `max_runs`, but if it updates an ensemble of 100 members in 4 steps it needs on the order of several hundred simulator runs, which is far below 20000. Raising the number of steps or the ensemble size grows the simulator runs, not the number of runs. A plan above either limit is held for approval when you submit; if you are unsure, submit anyway: the `editor` tells you when a submission is held and gives its token.

   A typical problem is a strategy that does not fit its method. This block pairs `esmda` with `full`:

   ```toml
   [method]
   name = "esmda"
   strategy = "full"

   [method.options]
   inflation = [4.0, 2.0, 1.0]
   ```

   The same choice written with a strategy table:

   ```toml
   [method]
   name = "esmda"

   [method.options]
   inflation = [4.0, 2.0, 1.0]

   [method.strategy]
   name = "full"
   ```

   Validation refuses either form, because `full` includes the prior-increment term of an iterative method and the steps of `esmda` have none. There are two fixes. The simplest keeps `esmda` and changes the strategy to `"approx"`:

   ```toml
   [method]
   name = "esmda"
   strategy = "approx"

   [method.options]
   inflation = [4.0, 2.0, 1.0]
   ```

   The other keeps `full` and switches to an iterative method such as `gies`. `inflation` belongs to `esmda` only, so it is dropped; `[method.options]` can be left out because the only option of `gies`, `max_trials_per_iteration`, is optional. The iteration budget is `max_iterations` in `[method]` (default 10):

   ```toml
   [method]
   name = "gies"
   strategy = "full"
   max_iterations = 10
   ```

   For the options of any other method, look it up in `plugins`.
5. Save the file in the `editor` and submit it with the editor's submit control. The service runs it as a job. If the submission is held for approval, the editor shows a notice that it is held, with its token. Copy the token exactly as shown and approve it in a terminal:

   ```bash
   uv run apex approve TOKEN
   ```

   Replace `TOKEN` with the token. If your terminal's services root differs from the web UI's, add the web UI's root:

   ```bash
   uv run apex approve TOKEN --root /path/to/root
   ```

   Then submit again from the web UI.
6. Find your work in `jobs` and open it to reach `job`.
7. From `job`, follow the links to its runs and open one in `run`.
8. For other results use `optimizations`, `studies` and `prediction`.

## Worked example: from an example to a result

The path is `examples` (copy) → `editor` (validate, save, submit) → `jobs` → `job` → `run`.

1. Go to `#/examples`, pick one example under a history-matching workflow and use its copy action. Copy only this one example before you submit, so that the job you create later is easy to recognise.
2. Go to `#/editor` and open the copied file. For a first run, do not edit anything. In particular do not raise `max_iterations` above its default of 10: every extra iteration is more simulator runs, and a plan above the approval limits is held.
   - **If the file is not listed**, check that you are looking at the web UI that did the copy, check the `[workspace]` `roots` in that root's `service.toml` (the `editor` lists only files in those folders, or in `configs` when `roots` is empty), and reload the page.
3. Use the validate control, fix anything reported, read the plan, then save.
4. Submit. If an error appears, fix, save and submit again. If the submission is held, copy the token from the editor's notice, run `uv run apex approve TOKEN` in a terminal (add `--root /path/to/root` if your terminal's services root differs from the web UI's), and submit again.
5. Go to `#/jobs`. Your job is the history-matching row whose start time is just after you submitted. Because you submitted only one example, that row is the one to open.
   - **If the list is empty**, the submission did not become a job. Go back to the `editor` and read what it showed after submit: an error (fix and submit again) or the held notice (approve, then submit again). Also check that the web UI uses the services root you expect.
6. On `job`, watch the live events and progress until run links appear or the events say the job has ended. Warnings, if any, appear among these live events.
7. Optional: Stop asks the run to stop at its next checkpoint, and Resume continues from the last checkpoint. From a terminal you can do the same with `uv run apex stop RUN_DIR` and `uv run apex resume RUN_DIR`, where `RUN_DIR` is the run's folder (see "Finding your run directory" below). `--max-steps` on `apex run` or `apex resume` stops after that many analysis steps (defined above); `apex resume` then continues later.
8. Follow a link from `job` to `run`. If the job stopped or failed and shows no run links, read its last events.
9. On `run`, find the data mismatch chart. In a healthy run it generally goes down from step to step.
   - **Down, no warnings:** nothing to change.
   - **Down, with warnings:** with the unedited example of this lesson you can leave them. If you edited the file and a warning names an option you changed, correct it, validate and submit again.
   - **Flat or rising, job ended normally:** fix what the job's warnings name; if nothing, copy a different history-matching example. Look up options in `plugins` and change one at a time.
   - **The job failed:** read the last events on `job`, fix the file or option named, validate and submit again.
10. To see all your runs, go to `#/runs` and open an entry.
11. Optional, in a terminal, with the run directory:

    ```bash
    uv run apex summary RUN_DIR --output report.md --title "My run"
    ```

    The Markdown goes to `report.md` with a CSV next to it. Without `--output` it prints; without `--title` the title is "Results summary".
12. Optional, in a terminal:

    ```bash
    uv run apex report RUN_DIR --plots
    ```

    It prints the data mismatch history and metrics, and `--plots` also writes PNG and PDF figures into `RUN_DIR/report`. To choose the folder:

    ```bash
    uv run apex report RUN_DIR --plots --output my_figures
    ```

    `--font-size` sets the font size (default 12). `--output` is a file for `apex summary` but a folder for `apex report`.

## Getting a prediction to show

The `prediction` page shows the percentiles and forecast scores of a prediction. A prediction does not appear by itself after a history-matching run: it is its own piece of work, forecast from a finished run, with its own configuration. The worked example above ends at `run`; to continue to `prediction`:

1. Finish a history-matching run and find its run directory (see "Finding your run directory").
2. Write a prediction configuration, for example in the `editor` as a new file in your workspace. `run_dir` is the history-matching run to forecast from; `ensembles` says which ensembles to forecast; `[prediction.outputs]` says which series, with `vectors` as summary vectors or shell-style patterns such as `WOPR:*`:

   ```toml
   [prediction]
   name = "forecast_1"
   run_dir = "/path/to/my_run"
   ensembles = ["prior", "posterior"]
   include_mean_model = false
   check_history = true
   percentile_convention = "percentile"

   [prediction.outputs]
   vectors = ["WOPR:*"]
   times = "report"
   ```

   Replace `/path/to/my_run` with your run directory. The options:
   - `ensembles` entries are `posterior`, `prior`, `iteration:<k>` and `truth`. `<k>` is the number of one of the run's iterations, written for example as `iteration:2` to forecast the ensemble of iteration 2; the charts of `run` show which steps your run has. `truth` works only in synthetic cases (defined above), where the true model is known.
   - `include_mean_model` (default `false`): when `true`, each ensemble's mean model is forecast as well.
   - `check_history` (default `true`) makes the prediction fail unless the forecast reproduces the run's stored forecasts over the history period.
   - `percentile_convention` is `percentile` (p10 is the 10th percentile) or `exceedance` (SPE-PRMS labels: P90 is the value exceeded with 90 % probability).
   - `times` is `report` (every report time) or a list of ISO dates.
   - Without `output_dir`, the results go to `predictions/<name>` inside the run directory.
3. Validate it with the `editor`'s validate control, or in a terminal with the command of step 4 above, giving the path of your prediction file instead of `my_configs/config.toml`.
4. Save and submit it from the `editor`, then follow it in `jobs` like any other job. Once it has ended, open `#/prediction`.

From a terminal, `uv run apex predict` followed by the path of the same configuration runs it without the web UI; that work is not listed in `jobs`. `uv run apex report PREDICTION_DIR` also accepts the directory of a prediction.

## Finding your run directory

Runs you submit from the web UI are written under `UI/owner/` in the first workspace root.

- With `roots` empty, that folder is `configs/UI/owner/` in the services root, for example `~/.apex/service/configs/UI/owner/`. If your services root differs, replace `~/.apex/service` with it.
- If `[workspace]` `roots` is set, the folder is your first root plus `UI/owner`: replace the whole prefix `~/.apex/service/configs` with that first root, for example `/path/to/first_root/UI/owner`. (If you changed `ui_folder` from `UI`, use your folder name in place of `UI`.)

In the commands below, `~/.apex/service/configs/UI/owner` stands for that folder; write yours instead.

That folder holds runs, studies and drafts side by side, and folder names alone do not tell you which is your run. Let `apex summary` search it: it reports only run directories and gives each one's path.

```bash
uv run apex summary ~/.apex/service/configs/UI/owner --output all_runs.md
```

Open `all_runs.md` and pick the entry whose method and number of steps match the run you followed (`runs` shows the method; the charts of `run` show the steps). If several match, list the folder newest first:

```bash
ls -t ~/.apex/service/configs/UI/owner/
```

Compare the names with the paths listed in `all_runs.md` and take the first one in this list that is also a path in `all_runs.md`: that is the most recent of your matching runs. Names in the list that are not in `all_runs.md` are studies or drafts; skip them.

`RUN_DIR` is the entry's whole path. For a run folder `my_run`:

```bash
uv run apex report ~/.apex/service/configs/UI/owner/my_run
```

The same value works for `apex stop`, `apex resume` and `apex summary`.

## Pitfalls

- **Empty lists.** `jobs`, `runs`, `optimizations` and `studies` show only what you submitted from the web UI. Empty usually means nothing was submitted from there, the submission was held or failed (the `editor` shows which), or the web UI uses a different services root.
- **An empty `prediction` page.** It has no list in front of it and shows something only after a prediction configuration has been submitted and has ended; a history-matching run alone does not produce one. See "Getting a prediction to show".
- **Different services roots.** The approval is kept under a services root, so a terminal on a different root than the web UI's may not find the token. Use the same `APEX_HOME` or pass `--root`.
- **A copied example that is not listed.** Check `[workspace]` `roots` in the web UI's own services root before copying again.
- **A held submission** does not run until `apex approve TOKEN` has been run; submit again afterwards.
- **A wrong run path.** The folder of your runs depends on `[workspace]` `roots`; see "Finding your run directory".
- **Tidying with `apex gc`.** It forgets runs whose folder is gone and prunes data the service keeps. You do not need it to use the web UI. Extra switches widen what it removes:
  - `--chats` also applies the chat history's limits now (`[chat]` `retention_days` and `max_history_mb`).
  - `--guests` also applies the guests' limits now (`[guests]` `retention_days` and `max_storage_mb`). Your own work is never pruned this way.
  - `--code` also removes frozen copies of APEX that no job or process uses and that are older than `[jobs]` `keep_code_days`, and runs the installed maintenance tasks.
  - `--dry-run` is meant to be used together with `--code`: it then lists what `--code` would remove and removes nothing. It does not preview the other removals (the plain forgetting and pruning, `--chats` and `--guests`), so do not count on it to make those safe.
- **Starting work from a terminal.** Work started in a terminal is not listed by the web UI. Submit from the `editor` to follow work there.
- **Pages that need an item.** `job`, `run` and `optimization` describe one item: open them from their list.
- **Wrong folder in the terminal.** Type `uv run apex ...` from the APEX folder.
- **Saving without validating.** Validate in the `editor` first.
- **Guessing option names.** Check `plugins` for exact names, types and defaults.
- **A strategy that does not fit the method.** `full` is refused by `esmda`.
- **Examples are copies.** Edit your copy, not the catalogue.
- **Stop is not instant.** A run stops at its next checkpoint.
- **Run directories.** `apex stop`, `apex resume` and `apex report` need a run directory; only `apex summary` searches folders.

## What to read next

1. [The agents page](agents.md): what `agents` offers and how to run each public agent.
2. Inside the web UI itself: `plugins` for every plugin's options and defaults, and `examples` for ready-made configurations to copy into the `editor`.
