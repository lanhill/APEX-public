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

By the end of this lesson you will know what each page of the APEX web UI shows, how to move between the pages, and how to follow a piece of work from an example configuration to its results.

Two pages matter from the first minute. The `editor` page is where you open, edit, validate, save and submit a configuration. The `agents` page lists APEX's public agents and how to run each from the web UI (see [agents.md](agents.md)).

## Prerequisites

- A running APEX web UI that you can open in your browser.
- A terminal is optional.
  - Every APEX command on this page is typed as `uv run apex ...` from the APEX folder. Where the web UI shows a bare `apex approve TOKEN`, type it as `uv run apex approve TOKEN`.
  - The few shell commands for `APEX_HOME` and `ls` are not APEX commands. Type them exactly as written, from any folder.
- Work is started from the web UI itself (the `editor` page's *submit*). Work started in a terminal with `uv run apex run`, `uv run apex optimize` or `uv run apex predict` runs in that terminal and is not a job. A job handed over with `uv run apex submit` from a terminal is not listed in the web UI either.

The pages `jobs`, `runs`, `optimizations` and `studies` are empty until work has been submitted from the web UI.

## Words used on this page

- **Ensemble**: a set of versions of a model (realisations) that differ in their uncertain inputs. History matching adjusts the whole set together, so that the spread of the set reflects what is still uncertain.
- **Job**: one piece of work you submitted from the web UI with the `editor`'s *submit*. The service runs it in the background, and the `jobs` page lists it with its kind, state and progress.
- **Services root**: the folder where APEX keeps its service data, including the record of your jobs and the service's settings file, `service.toml`. The default is `$APEX_HOME` if that variable is set, else `~/.apex/service`.
  - To see what your terminal uses, run `echo "$APEX_HOME"`. A path means that is the root; an empty line means the default applies.
  - If you started the web UI from a terminal, it used the `APEX_HOME` of that terminal. If someone else runs it, ask which services root it uses.
  - To give your terminal a root, run `export APEX_HOME=/path/to/root` (use the real path); `unset APEX_HOME` returns to the default. You can instead add `--root /path/to/root` to a single command.
  - `apex submit`, `apex validate`, `apex study compare`, `apex approve` and `apex gc` accept `--root`.
- **Section labels such as `history_match:method`**: names this guide and the plugin reference use for a configuration section. You never type them. `history_match:method` is the `[method]` section of a history-matching configuration. `prediction:prediction` is `[prediction]`. `optimization:optimization` is `[optimization]`. `optimization:objectives` is the list of objectives of an optimization. `service:service`, `service:approval`, `service:workspace`, `service:chat` and `service:guests` are the `[service]`, `[approval]`, `[workspace]`, `[chat]` and `[guests]` sections of `service.toml` in the services root.
- **Service settings** (`service:service`): `max_concurrent_jobs` (default 2), `poll_s` (default 1.0), `max_retries` (default 2) and `routines` (default true, on/off).
- **Workspace**: the set of configurations that the `editor` lists, and the only folders whose `.toml` files it may write. The folders are the `roots` of the `[workspace]` section of `service.toml` in the services root. When `roots` is empty, the workspace is the single `configs` folder of the services root. The `examples` page copies a configuration into it.
  - Runs, studies and drafts submitted from the web UI are written under the `ui_folder` (default `UI`) of the first folder in `roots`, or of `configs` when `roots` is empty. Your own submissions go to the literal folder `UI/owner/`, and a guest called `<name>` gets `UI/guests/<name>/`. Here `owner` is the folder's real name, not a placeholder for your user name.
  - A terminal command that takes a configuration needs the path of the file, absolute or relative to the APEX folder. This page uses `my_configs/config.toml` as a stand-in; replace it with the real path of your file.
- **Workflow**: the kind of work a configuration is for, for example a history-matching run or a prediction. `examples` and `plugins` both group their entries by workflow.
- **Registry**: a named group of plugins within a workflow, as `plugins` shows them. For example, `file` of the `priors` registry reads a stored ensemble from an `.npz` file. The `surrogate_designs` registry has `file` (columns of a stored ensemble), `prior` (draws from the case's prior generators) and `run` (the forecasts a history-matching run already holds, with no simulator runs).
- **Strategy**: the update strategy of a method, set in `[method.strategy]`. It is a plugin of the `update_strategies` registry. `full` is one: a full update with Levenberg-Marquardt (LM) damping, a way of making each step smaller and safer, and with a prior-increment term that pulls each member back towards its own prior state. `full` works with `gies`, `lm_enrml` and `gn_enrml`, and is refused with `esmda`.
- **History-matching run**: a run that adjusts an ensemble to match observed data. Each analysis step is one update of the whole ensemble. `apex run` starts one in your terminal. Its `[method]` section names the algorithm from the `methods` registry (`name` is required) and takes `max_iterations` (default 10) for iterative methods. The methods you will meet are `esmda` (a fixed schedule of inflation factors, one number per step that makes the observation uncertainty larger in that step), `gies`, `gn_enrml` and `lm_enrml`.
- **Data mismatch**: how far the simulated results are from the observed data. The `run` page charts it at every step.
- **Checkpoint**: a point where a run saves its state so it can be stopped and later continued with Resume (or `apex resume`). A stop request takes effect at the next checkpoint, so with long steps you may wait through a whole step.
- **Run directory**: the directory of one run. `apex stop`, `apex resume` and `apex report` take it as an argument; `apex summary` takes run directories or folders holding runs, which it searches. See "Finding your run directory" below. The web UI pages themselves do not need it.
- **Annotation**: a `key=value` label attached with `uv run apex submit --annotation key=value`. The `runs` page can be filtered by annotation.
- **Prediction**: a forecast of a history-matching run's ensembles beyond the history. Its configuration has a `[prediction]` section with a `name`, the `run_dir` of the run to forecast from and `ensembles`, plus a `[prediction.outputs]` section. The `prediction` page shows a prediction's percentiles and forecast scores. This lesson does not teach how to produce a prediction; see the lessons on predictions.
- **Optimization**: work that improves an objective over several steps; `apex optimize` runs one in a terminal. Its `[optimization]` section needs a `name` and a `seed`.
- **Front**: when an optimization has several objectives, no single answer is best at all of them. The front is the set of best trade-offs, where improving one objective would make another worse. The `optimization` page shows the objective over its steps, and the front when there are several objectives.
- **Study**: a set of variants that you compare. The `studies` page lists your studies, and opening one shows its comparison: each method and variant's metrics over the replicates.
- **Surrogate build**: a build of a stand-in model for the simulator. `apex submit` accepts its configuration (`--kind surrogate` states the kind if the file does not make it clear). The web UI also has pages for your surrogate builds and checks and their state, and for one build's runs, its gate, its timings and its check on new runs.
  - **Held-out runs**: simulator runs kept aside and not used to build the surrogate, so they can test it.
  - **Gate**: the test of the surrogate on those held-out runs, which it must pass before it is trusted.
  - You can ignore both for now; the lessons on surrogate builds explain them.
- **Approval**: a large submission is held until a person approves it. The `[approval]` section sets when: more than `max_runs` runs (default 20) or more than `max_simulator_runs` simulator runs (default 20000). If a submission is held, the `editor` shows an `apex approve TOKEN` command. Type it as `uv run apex approve TOKEN`, adding `--root /path/to/root` (or setting `APEX_HOME`) when your terminal's services root is not the web UI's. Then submit again. To see the planned counts of your own file before submitting, read the plan in the `editor`'s validation, or run `uv run apex validate my_configs/config.toml`; nothing is simulated.

## How the UI is organised

Every page with a route has it after a `#` in the address bar, for example `#/jobs`. Pages that describe one item (a job, a run, an optimization) are reached by opening an entry from the matching list page; the UI fills in the `{job}`, `{run}` and `{optimization}` parts. The `optimization` route ends in `?path={optimization}`, which you never type: open the entry from `optimizations`.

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
| `jobs` | `#/jobs` | Every job you submitted from the web UI: kind, state, progress and when it ran. Open one to follow it. |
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

1. Open the web UI. Start at `examples` if you are new, or at `jobs` if you already have work going. Visit `agents` to see which public agents exist.
2. Use `examples` to copy a configuration into your workspace. Each catalogue entry offers a copy into your workspace. You know the copy worked when the new file is listed in the `editor`.
3. While editing, look up plugin names, options and defaults in `plugins` instead of guessing. In a terminal:

   ```bash
   uv run apex plugins --json
   ```

   Without `--json` it lists every plugin with its options; with `--json` you get full descriptions as JSON.
4. Validate before you rely on a file. The `editor` validates a TOML file. From a terminal:

   ```bash
   uv run apex validate my_configs/config.toml
   ```

   It accepts a run, prediction, optimization, study or surrogate build configuration, reports problems and plans the cost without simulating. The plan is where you read how many runs and simulator runs the file would start, to compare with the approval limits. `--json` gives JSON; `--root` names the services root.
5. Save the file in the `editor` and press *submit*. The service runs it as a job. If the submission is held for approval, run the command the `editor` shows, with the `uv run` prefix:

   ```bash
   uv run apex approve TOKEN
   ```

   Replace `TOKEN` with the token shown. If your terminal's services root differs from the web UI's, add the web UI's root:

   ```bash
   uv run apex approve TOKEN --root /path/to/root
   ```

   Then submit again from the `editor`. For terminal work, `uv run apex run my_configs/config.toml` runs a history match in that terminal, and `uv run apex submit my_configs/config.toml` hands a configuration to the job service in the background (it also takes `--wait`, `--priority` and `--resume`). Neither appears in the web UI.
6. Find your work in `jobs` and open it to reach `job`.
7. From `job`, follow the links to its runs and open one in `run`.
8. For other results use `optimizations`, `studies` and `prediction`. They list work that has been submitted from the web UI; how to produce an optimization, a study or a prediction is covered in their own lessons.

## Worked example: from an example to a result

The path is `examples` (copy) → `editor` (validate, save, submit) → `jobs` → `job` → `run`.

1. Go to `#/examples` and pick an example under a **history-matching** workflow (not a prediction or study). Copy it into your workspace with the entry's copy option. The catalogue entry stays as it was; you get a new file.
2. Go to `#/editor`. The copied file appears in the list of the workspace's configurations, under the name of the example you copied. Seeing it there is your confirmation that the copy worked. Open it. For a first run, do not edit anything: keep the example's values. In particular do not raise `max_iterations` of `[method]` above its default of 10: every extra iteration is another round of simulator runs, and a plan above `max_runs` (20) or `max_simulator_runs` (20000) is held for approval.
   - **If the file is not listed**, copying again will not help if the cause is elsewhere. Check, in this order:
     - You are looking at the web UI that did the copy, and its services root is the one you think it is.
     - The `[workspace]` `roots` in that root's `service.toml`. The `editor` lists only files in those folders (or in `configs` when `roots` is empty), so a file written elsewhere does not show.
     - The list itself: reload the `editor` page, then look again.
3. Validate in the `editor`, fix anything reported, read the plan (it lists the runs and simulator runs the file would start, so you can see how close the example is to the approval limits), and save.
4. Press *submit*. If an error appears, fix, save and submit again. If an `apex approve TOKEN` command appears, run `uv run apex approve TOKEN` (add `--root /path/to/root` if your terminal's root differs from the web UI's) and submit again. A refused submission does not appear in `jobs`.
5. Go to `#/jobs`. Your job is the history-matching row with the latest time. If several rows look alike, open each one: the job you want is the one whose kind is the history-matching run, whose start time is just after you pressed *submit*, and whose live events mention the example you copied. If the list is empty, look for an error in the `editor`.
6. On `job`, watch the live events and progress until run links appear or the events say the job has ended.
7. Optional: try Stop and Resume. Stop asks the run to stop at its next checkpoint, so it may keep working until the current step is done. Then press Resume to continue from the last checkpoint. From a terminal: `uv run apex stop RUN_DIR` and `uv run apex resume RUN_DIR`; `--max-steps` on `apex run` or `apex resume` stops after that many analysis steps.
8. Follow a link from `job` to `run`. If the job stopped or failed and shows no run links, read its last events and error.
9. On `run`, find the data mismatch chart. In a healthy run it generally goes down from step to step. Warnings in the job's events can appear in any case; they name the option or input concerned. Then act on what you see:
   - **The chart goes down, with no warnings:** the run is working; nothing to change.
   - **The chart goes down, but the events show warnings:** the run is working, so the warnings are not urgent. Read each one. If it names an option you changed, correct that option in the `editor`, validate and submit again. If it names something in the example you did not touch and the chart looks right, you can leave it.
   - **The chart is flat or rises, but the job ended normally:** the example does not suit this case with its current settings. Read the job's events for warnings first and fix what they name, in the `editor`, then validate and submit again. If there is nothing to fix, copy a different history-matching example from `examples`, validate and submit that one instead. To change an option, look up its name, type and default in `plugins` and change one option at a time.
   - **The job failed:** open `job`, read the last events for the error message, fix the file named or the option it mentions in the `editor`, validate, and submit again.
10. To see all your runs, go to `#/runs` and open an entry.
11. Optional, in a terminal, with the run directory (see the next section):

    ```bash
    uv run apex summary RUN_DIR --output report.md --title "My run"
    ```

    It reports every metric at every step; the Markdown goes to `report.md` with a CSV next to it. Without `--output` it prints; without `--title` the title is "Results summary".
12. Optional, in a terminal:

    ```bash
    uv run apex report RUN_DIR --plots
    ```

    It prints the data mismatch history and metrics, and `--plots` also writes the figures as PNG and PDF files into the folder `RUN_DIR/report`. For `apex report`, `--output` takes a directory, not a file: the figures are written into that folder instead. For example, to put them in a folder called `my_figures`:

    ```bash
    uv run apex report RUN_DIR --plots --output my_figures
    ```

    `--font-size` sets the font size of the figures (default 12). Note that `--output` means a file for `apex summary` (the Markdown report) but a folder for `apex report`.

## Finding your run directory

Runs you submit from the web UI are written under `UI/owner/` in the first workspace root (`owner` is the literal folder name). With the default settings, where `[workspace]` `roots` is empty, that is `configs/UI/owner/` in the services root, for example `~/.apex/service/configs/UI/owner/`. If your services root is not the default, replace `~/.apex/service` with your root. If you set `roots` in `service.toml`, use the first folder you listed there instead of `configs`.

That folder can hold runs, studies and drafts side by side. To list it, newest first (a shell command, typed as written from any folder):

```bash
ls -t ~/.apex/service/configs/UI/owner/
```

The entry you touched last is at the top, but do not rely on the name alone. Let `apex summary` search the folder: it reports only on run directories, so drafts and other files are skipped, and each run it finds is listed with its metrics and its path.

```bash
uv run apex summary ~/.apex/service/configs/UI/owner --output all_runs.md
```

Open `all_runs.md` and pick the run whose method and step count match the job you followed in `job`; the path listed for that run is its directory.

`RUN_DIR` is that whole path, not only the part below `UI/owner/`. For example, if the run is the folder `my_run` under `~/.apex/service/configs/UI/owner/`, type:

```bash
uv run apex report ~/.apex/service/configs/UI/owner/my_run
```

The same value works for `apex stop`, `apex resume` and `apex summary`.

## Pitfalls

- **Empty lists.** `jobs`, `runs`, `optimizations` and `studies` show only what you submitted from the web UI. Empty usually means nothing was submitted or it was refused.
- **Different services roots.** If the terminal and web UI use different roots, `apex approve` will not find the token. Use the same `APEX_HOME` or pass `--root`.
- **A copied example that is not listed.** The `editor` shows only the workspace folders of the web UI's own services root. Check `[workspace]` `roots` there before copying again.
- **A submission waiting for approval** does not run until `apex approve TOKEN` has been run; submit again afterwards.
- **Tidying with `apex gc`.** `apex gc` is housekeeping for the service: it forgets runs whose folder is already gone and prunes data the service keeps. You do not need it to use the web UI; run it only to free space or tidy the service's records, and expect the web UI to stop listing runs whose folder you deleted. Extra switches widen what it removes:
  - `--chats` also applies the limits of the web UI's saved chat conversations now (`[chat]` `retention_days` and `max_history_mb`).
  - `--guests` also applies the limits on work submitted by guests of the web UI now (`[guests]` `retention_days` and `max_storage_mb`). Your own work is never pruned this way.
  - `--code` also removes saved copies of the APEX code that no job or process uses and that are older than `[jobs]` `keep_code_days`, and runs the installed maintenance tasks.
  - Only the `--code` removal can be previewed: `--dry-run` lists what would go and removes nothing, and does nothing without `--code`.
- **Starting work from a terminal.** `apex run`, `apex optimize` and `apex predict` run in the terminal, so the web UI never shows them. Submit from the `editor` to follow work there.
- **Pages that need an item.** `job`, `run` and `optimization` describe one item: open them from their list.
- **Wrong example type.** The worked example follows a history-matching run.
- **Wrong folder in the terminal.** Type `uv run apex ...` from the APEX folder.
- **Saving without validating.** Validate in the `editor` first.
- **Guessing option names.** Check `plugins` for exact names, types and defaults.
- **A strategy that does not fit the method.** `full` is refused by `esmda`.
- **Examples are copies.** Edit your copy, not the catalogue.
- **Stop is not instant.** A run stops at its next checkpoint.
- **Run directories.** `apex stop`, `apex resume` and `apex report` need a run directory; only `apex summary` searches folders.

## What to read next

- The lessons on writing and validating a TOML configuration, to get more from the `editor`.
- The lessons on plugins and their options, alongside `plugins`.
- The lessons on running work and following jobs.
- The lessons on optimizations, studies, surrogate builds and predictions.
- [The agents page](agents.md), to go deeper on what `agents` offers.
