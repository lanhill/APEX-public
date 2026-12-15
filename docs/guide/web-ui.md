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
  - plugin:damping_schemes:lm
  - plugin:damping_schemes:rlmmac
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

By the end of this lesson you will know what each page of the APEX web UI shows, how to move between pages, and how to follow a piece of work from an example configuration to its results, including a forecast (prediction).

Two pages matter from the first minute. The `editor` page is where you open, edit, validate and save an existing TOML file. A configuration you submit from the web UI then appears on the `jobs` page. The `agents` page lists APEX's public agents, which are assistants you can ask to do a task for you. You can skip it on a first pass; it is covered on [the agents page](agents.md).

## Prerequisites

- A running APEX web UI that you can open in your browser. It is served by whoever runs your APEX service. If that is not you, ask them for its address and for the services root it uses (defined below). Pages are reached by a `#` route after that address, for example `#/jobs`.
- A terminal, for approving a held submission, finding a run's directory, and the optional terminal commands.
- Every APEX command on this page is typed as `uv run apex ...` from the APEX folder, the folder you installed or cloned APEX into when you followed the README's installation. To check that you are in it, run `uv run apex plugins`: if it prints a list of plugins, you are in the right place.
- Work is started from the web UI itself: the `editor` page's submit, or a launch made through the web UI's chat assistant. The assistant is configured by the `[chat]` section (`service:chat`) of `service.toml`, which lives in the services root (`~/.apex/service`, or `$APEX_HOME` if set). If you are new, ignore it.
- `jobs` lists only what you submitted from the web UI. Work started from a terminal (`uv run apex run`, `uv run apex optimize`, `uv run apex predict` or `uv run apex submit`) is not listed there.

The pages `jobs`, `runs`, `optimizations` and `studies` are empty until work has been submitted from the web UI.

## Words used on this page

- **History matching**: adjusting the uncertain inputs of a model so that its simulated results match observed data. A history-matching run produces the runs you view in `runs` and `run`, and its result is what a prediction forecasts from.
- **Ensemble**: a set of versions of the model (its members) that differ in their uncertain inputs.
- **Prior and posterior**: the `prior` ensemble is the one before history matching; the `posterior` ensemble is the one after it has been matched to the data. A prediction can forecast either, so you can compare what the model said before and after matching.
- **Job**: one piece of work you submitted from the web UI. The service runs it in the background, and `jobs` lists it with its kind, state, progress and when it ran. The kinds are the four that `uv run apex submit --kind` accepts: `run` (history matching), `prediction`, `optimization` and `surrogate`.
- **Run and simulator run**: a *run* is one piece of work such as one history-matching run. A *simulator run* is one execution of the simulator for one member at one step.
- **Approval** (`service:approval`): a large submission is held until a person approves it. Two limits apply, counted separately: `max_runs` (default 20) limits runs and `max_simulator_runs` (default 20000) limits simulator runs. These are the "approval limits" mentioned later on this page.
- **Services root**: the folder where APEX keeps its service data, including the record of your jobs and `service.toml`. The default is `$APEX_HOME` if that variable is set, else `~/.apex/service`.
  - To see what your terminal uses, run `echo "$APEX_HOME"`. A path means that is the root; an empty line means the default applies. (This is a shell command, not an APEX command.)
  - To give your terminal a root, run `export APEX_HOME=/path/to/root`, or add `--root /path/to/root` to a single command. `apex submit`, `apex validate`, `apex study compare`, `apex approve` and `apex gc` accept `--root`.
- **Section labels such as `history_match:method`**: names the plugin reference uses for a configuration section; you never type them. `history_match:method` is the `[method]` section of a history-matching configuration. `prediction:prediction` is `[prediction]`. `optimization:optimization` is `[optimization]` (it needs a `name` and a `seed`), and `optimization:objectives` is the list of objectives of an optimization. `service:service`, `service:approval`, `service:workspace`, `service:chat` and `service:guests` are the `[service]`, `[approval]`, `[workspace]`, `[chat]` and `[guests]` sections of `service.toml`.
- **Service settings** (`service:service`): `max_concurrent_jobs` (default 2) is how many jobs may run at once. `poll_s` (default 1.0), `max_retries` (default 2) and `routines` (default true) are housekeeping settings. If you are new, leave all four at their defaults.
- **Workspace** (`service:workspace`): the folders whose `.toml` files the `editor` lists and may write. If `roots` is empty, the workspace is the `configs` folder of the services root; if `roots` is set, it is those folders, and a file must be saved directly in one of them.
  - Example with `roots` empty: `~/.apex/service/configs/my_config.toml`.
  - Example with `roots = ["/data/apex_configs"]`: `/data/apex_configs/my_config.toml`.
  - Runs, studies and drafts submitted from the web UI are written under the `ui_folder` (default `UI`) of the first root: your own to `UI/owner/`, a guest called `<name>` to `UI/guests/<name>/`.
  - A terminal command that takes a configuration needs the file's path. This page uses `my_configs/config.toml` as a stand-in; replace it.
- **Plugin**: a named, selectable component of APEX, such as an ensemble method, an update strategy or a source of prior ensembles. You choose a plugin by name in a configuration and give it options. `plugins` lists them all.
- **Workflow** and **registry**: a workflow is the kind of work a configuration is for. A registry is a named group of plugins of one kind. For example, `file` of the `priors` registry reads a stored ensemble from an `.npz` file (its `ensemble_file` option names the file). The `surrogate_designs` registry has `file` (columns of a stored ensemble), `prior` (draws from the case's prior generators) and `run` (the forecasts a history-matching run already holds, with no simulator runs).
- **History-matching run**: its `[method]` section names the algorithm from the `methods` registry. Iterative methods also take `max_iterations` (default 10). The methods you will meet are `esmda` (a fixed schedule of inflation factors, one per step), `gies`, `gn_enrml` and `lm_enrml`.
- **Analysis step**: one update of the ensemble against the data. With `esmda` there is one step per number in `inflation`, so `inflation = [4.0, 2.0, 1.0]` means 3 steps. For iterative methods, `max_iterations` is the budget. `--max-steps` counts these steps.
- **Strategy**: the update strategy of a method, from the `update_strategies` registry. `approx` is an approximate update that suits `esmda`. `full` is a full Levenberg-Marquardt update that includes a *prior-increment term* (each member is pulled back towards its own prior state). Only iterative methods have that term, so `full` works with `gies`, `lm_enrml` and `gn_enrml`, and is refused with `esmda`.
- **Optional method keys**: `[method]` also accepts `localization`, `damping`, `schedule` and `diagnostics`. You can leave all four out for a first run. `localization` chooses a localization plugin (unset means none, except for the local-analysis strategies, which select data by prior correlation). `damping` chooses a damping scheme from the `damping_schemes` registry, `rlmmac` or `lm`, for `gies` and `lm_enrml`; without it the method uses its own default scheme. `schedule` is a table of options for that default scheme. `diagnostics` switches individual diagnostics of the plugin on or off. Look up details in `plugins`.
- **Data mismatch**: how far the simulated results are from the observed data. `run` charts it at every step, and `uv run apex report` prints its history.
- **Checkpoint**: a point where a run saves its state so it can be continued. Stop (on `job`, or `apex stop`) asks the run to stop and it does so at its next checkpoint, so it can take a little while; Resume (or `apex resume`) continues from the last checkpoint. `--max-steps` makes a run stop after that many analysis steps, and `apex resume` continues from there.
- **Run directory**: the folder of one run. `apex stop`, `apex resume` and `apex report` take it; `apex summary` takes run directories or folders holding runs.
- **Annotation**: a `key=value` label attached when work is submitted from a terminal with `uv run apex submit --annotation key=value`. The filter on `runs` uses these labels. If you only submit from the `editor`, you can ignore the filter.
- **Prediction**: a forecast of a history-matching run's ensembles beyond the history.
- **Summary vector**: a time series that the simulator reports for your case, such as the oil production rate of a well. A name like `WOPR:*` is a shell-style pattern: it matches every vector whose name starts with `WOPR:`. The names that exist depend on your case.
- **Synthetic case**: a test case whose observed data were generated from a known true model. With real observations, your run is not synthetic.
- **Front**: with several objectives, the set of best trade-offs. `optimization` shows it.
- **Study**: a set of variants of a setup that you compare. Skip studies on a first pass.
- **Surrogate build**: a stand-in model for the simulator. You can ignore this for now.

## How the UI is organised

Every route is written after a `#` in the address bar. Pages describing one item (`job`, `run`, `optimization`) are reached by opening an entry from the matching list; you never type the `{job}`, `{run}` or `{optimization}` part. The `prediction` page has no list in front of it: you open `#/prediction` directly.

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
| `studies` | `#/studies` | Your studies and their state. Open one to see its comparison: each method and variant's metrics over the replicates. |
| `prediction` | `#/prediction` | A prediction's percentiles and forecast scores. |

The web UI also has a page for your surrogate builds and checks, and one for a single build (its runs, its gate on the held-out runs, its timings, a check on new runs and its agents). They follow the same pattern: open the list, then an entry. There are no pictures of the study and surrogate pages here.

![The runs page](img/webui-runs.png)

![A single run](img/webui-run.png)

![The optimizations page](img/webui-optimizations.png)

![A single optimization](img/webui-optimization.png)

![The studies page](img/webui-studies.png)

![The prediction page](img/webui-prediction.png)

For a study's comparison from a terminal, use `uv run apex study compare NAME` (replace `NAME` with the study's name; `--json` gives JSON, and `--metric` takes a `'metric:label'` and can be repeated):

```bash
uv run apex study compare NAME --json
```

## Steps

1. Open the web UI at the address given by whoever runs it. Start at `examples` if you are new, or at `jobs` if you already have work going.
2. In `examples`, use the copy action on the entry you picked. The new file is then listed in the `editor`; that is how you know the copy worked. Examples differ in cost; see the worked example below for how to pick a cheap first one.
3. While editing, look up plugin names, options and defaults in `plugins` instead of guessing. In a terminal:

   ```bash
   uv run apex plugins --json
   ```

   Without `--json` it lists every plugin with its options; with `--json` you get full descriptions as JSON.
4. Validate before you rely on a file. In the `editor`, open the file, edit it, use its validate control and read what it reports: problems, if any, and the plan of the cost. From a terminal:

   ```bash
   uv run apex validate my_configs/config.toml
   ```

   It accepts a run, prediction, optimization, study or surrogate build configuration, reports problems and plans the cost without simulating. `--json` gives the validation as JSON; `--root` names the services root.

   **Reading the plan.** The plan states how many runs and how many simulator runs your file would need. Compare each with its approval limit: runs with `max_runs` (default 20), simulator runs with `max_simulator_runs` (default 20000). More steps or more members grow the simulator runs, not the number of runs. For illustration, a plan of 400 simulator runs and 1 run is far below the limits, while 25000 simulator runs is above 20000, so the submission would be held for approval. A held submission is not running yet: when you submit it, the `editor` tells you it is held and gives its token, which you approve in a terminal (step 5).

   **Which option goes where.** In `[method]`, the keys that every method shares sit directly in the section: `name`, `strategy` and `max_iterations`, plus the optional `localization`, `damping`, `schedule` and `diagnostics`. The options of the chosen method itself (for example `inflation` of `esmda`, or `max_inner_iterations` of `lm_enrml`) go in `[method.options]`. `plugins` shows each method's own options.

   A typical problem is a strategy that does not fit its method. This block pairs `esmda` with `full`:

   ```toml
   [method]
   name = "esmda"
   strategy = "full"

   [method.options]
   inflation = [4.0, 2.0, 1.0]
   ```

   Validation refuses it: `full` pulls each member back towards its prior state (the prior-increment term), and the steps of `esmda` have no such term. The simplest fix keeps `esmda` and uses `approx`:

   ```toml
   [method]
   name = "esmda"
   strategy = "approx"

   [method.options]
   inflation = [4.0, 2.0, 1.0]
   ```

   The other fix keeps `full` and switches to an iterative method such as `lm_enrml`. `inflation` belongs to `esmda` only, so it is dropped:

   ```toml
   [method]
   name = "lm_enrml"
   strategy = "full"
   max_iterations = 10

   [method.options]
   max_inner_iterations = 10
   ```

   `gn_enrml` also takes `max_inner_iterations`; look up the options of other methods in `plugins`.
5. Save the file in the `editor` and submit it with the editor's submit control. If the submission is held for approval, the editor shows a notice with its token. Copy the token exactly and approve it in a terminal:

   ```bash
   uv run apex approve TOKEN
   ```

   If your terminal's services root differs from the web UI's, add the web UI's root (ask whoever runs the web UI for it):

   ```bash
   uv run apex approve TOKEN --root /path/to/root
   ```

   The approval does not start anything by itself. Submit the same file again from the web UI, unchanged. When the resubmission is accepted, the editor no longer shows the held notice, and a new row of kind `run` appears in `jobs`.

   If the held notice comes back with a token, one of two things is true:
   - You changed the file after approving, so it is a different submission. Approve the new token with `uv run apex approve NEW_TOKEN`, then submit again without touching the file.
   - The web UI uses a different services root from your terminal. Ask whoever runs the web UI for its root, approve again with `--root` set to it, and submit again.
6. Find your work in `jobs` and open it to reach `job`.
7. From `job`, follow the links to its runs and open one in `run`.
8. Optional: `optimizations`, `studies` and `prediction` stay empty until you submit the matching kind of work. Optimizations and studies are submitted the same way, from the `editor`; copy a matching example from `examples`, validate it and read its plan first. What to check afterwards:
   - **Optimization.** Once its job is listed in `jobs`, open the entry in `optimizations`. `optimization` charts the objective over its steps; an optimizer minimises it, so it should generally fall. With several objectives, `optimization` also shows the front.
   - **Study.** Open the entry in `studies`. The comparison shows each method and variant's metrics over the replicates; a variant with better metrics than the others is the one to prefer. The same comparison is available from a terminal with `uv run apex study compare NAME`.

   A forecast is the next thing to add: see "Getting a prediction to show".

## Worked example: from an example to a result

The path is `examples` (copy) → `editor` (validate, save, submit) → `jobs` → `job` → `run`. Throughout, `run_b` stands for the folder name of your own run.

1. Go to `#/examples`, pick one example under a history-matching workflow and use its copy action. Submit only one file, so the job you create is easy to recognise.
   - **Which one?** Examples differ in cost, and a costly one is held for approval. You cannot tell the cost from the catalogue, so copy one, validate it in the next steps and read its plan. A good first choice has a plan far below the limits: 1 run and a few hundred simulator runs, against `max_runs` 20 and `max_simulator_runs` 20000. If the plan is near or above a limit, copy a different history-matching example instead. Only files you submit become jobs, so an unsubmitted copy does no harm.
2. Go to `#/editor` and open the copied file. For a first run, do not edit anything.
   - If the file's `[method]` names an iterative method (`gies`, `gn_enrml` or `lm_enrml`), `max_iterations` is its budget (default 10); do not raise it above 10, because every extra iteration is more simulator runs.
   - If it names `esmda`, the steps come from `inflation`, one per number. Leave `inflation` as it is; adding numbers adds steps and simulator runs.
   - **If the file is not listed**, check that you are looking at the web UI that did the copy, check `roots` of `[workspace]` in that root's `service.toml` (or the `configs` folder when `roots` is empty), and reload the page.
3. Use the validate control, fix anything reported, read the plan against `max_runs` and `max_simulator_runs`, then save.
4. Submit. If an error appears, fix, save and submit again. If the submission is held, copy the token, run `uv run apex approve TOKEN` (add `--root /path/to/root` if needed), and submit the same file again.
5. Go to `#/jobs`. Your job is the row of kind `run` whose time matches when you submitted; with only one example submitted, there is one such row to open. Open it. It may take a while to finish; the `job` page keeps updating.
   - **If the list is empty**, the submission did not become a job. Go back to the `editor` and read what it showed after submit: an error (fix and submit again) or the held notice (approve, then submit again). Also check that the web UI uses the services root you expect.
6. On `job`, watch the live events and progress. Run links appear on the page, and the events say when the job has ended. Warnings, if any, appear among these events. If the events report an error and no run links appear, the job failed or was stopped: read the last events before doing anything else.
7. Optional: Stop on `job` asks the run to stop at its next checkpoint, and Resume continues from the last checkpoint. From a terminal the same is done with `apex stop` and `apex resume` on the directory of your own run (see "Finding your run directory" below). For example, with the run directory found there:

   ```bash
   uv run apex stop ~/.apex/service/configs/UI/owner/run_b
   uv run apex resume ~/.apex/service/configs/UI/owner/run_b
   ```

   `apex stop` only works on a run that is still running. `apex resume` also accepts `--max-steps`, to stop again after that many further steps.

   A run you start yourself in a terminal is not listed in `jobs` and is not under `UI/owner/`. It writes to the folder its own configuration names. To stop it after a number of analysis steps, add `--max-steps`, then continue it with `apex resume` and the folder it wrote to (`RUN_DIR` here; replace it):

   ```bash
   uv run apex run my_configs/config.toml --max-steps 2
   uv run apex resume RUN_DIR
   ```

8. Follow a link from `job` to `run`.
9. On `run`, the performance metrics are drawn as charts, one point per step. The charts are named after the metrics, so the exact titles depend on your case. The reliable way to see the data mismatch is to print its history in a terminal (the run directory is explained in "Finding your run directory" below):

   ```bash
   uv run apex report ~/.apex/service/configs/UI/owner/run_b
   ```

   It lists the data mismatch at each step. In a healthy run the data mismatch generally goes down: compare the first step with the last. For illustration, a first-step value of 5.0 that ends near 1.2 is a clear fall; small wobbles between neighbouring steps are normal. Your numbers will differ.
   - **Down, no warnings:** nothing to change.
   - **Down, with warnings:** with the unedited example you can leave them. If you edited the file and a warning names an option you changed, correct it, validate and submit again.
   - **Flat or rising, job ended normally:** fix what the job's warnings name. If there are none and you did not edit the file, copy a different history-matching example from `examples`. If you edited the file, change one option at a time, looking options up in `plugins`.
   - **The job failed:** read the last events on `job`, fix the file or option named, validate and submit again.
10. To see all your runs, go to `#/runs` and open an entry.
11. Optional, in a terminal, summarise a run (replace the path with your own run directory):

    ```bash
    uv run apex summary ~/.apex/service/configs/UI/owner/run_b --output report.md --title "My run"
    ```

    The Markdown goes to `report.md` with a CSV next to it. Without `--output` it prints; without `--title` the title is "Results summary".
12. Optional, in a terminal:

    ```bash
    uv run apex report ~/.apex/service/configs/UI/owner/run_b --plots
    ```

    It prints the data mismatch history and metrics, and `--plots` also writes PNG and PDF figures into the `report` folder of the run directory. To choose the folder:

    ```bash
    uv run apex report ~/.apex/service/configs/UI/owner/run_b --plots --output my_figures
    ```

    `--font-size` sets the font size (default 12). `--output` is a file for `apex summary` but a folder for `apex report`.
13. Once your run has ended normally (its events on `job` say it has ended and run links are there), continue to "Getting a prediction to show" with the run directory you found.

## Finding your run directory

A prediction needs the directory of a finished history-matching run, that is, a run whose job has ended without an error.

**A run submitted from the web UI** is written under `UI/owner/` in the first workspace root.

- With `roots` empty, that folder is `configs/UI/owner/` in the services root, for example `~/.apex/service/configs/UI/owner/`.
- If `roots` is set, it is your first root plus `UI/owner` (and your own folder name if you changed `ui_folder`).

That folder holds runs, studies and drafts side by side. To tell which entry is the run you opened, list the folder with modification times, newest first, and take the entry whose time matches when your job ended (the time `jobs` shows):

```bash
ls -lt ~/.apex/service/configs/UI/owner/
```

Submitting one example at a time makes the match unambiguous. To confirm that an entry is a run, give it to `apex report`, which takes the directory of a run or of a prediction:

```bash
uv run apex report ~/.apex/service/configs/UI/owner/run_b
```

If it prints the data mismatch history, that is your run directory. Here `run_b` is a placeholder for the name you found.

**Using the path.** In a terminal, `~` works because your shell expands it. In a TOML file write the whole path, starting from `/`, for example `/home/alice/.apex/service/configs/UI/owner/run_b`. To print the expanded path of a folder you confirmed with `~`, use the shell command `realpath` (not an APEX command):

```bash
realpath ~/.apex/service/configs/UI/owner/run_b
```

Copy its output into the TOML file. The same value works for `apex stop`, `apex resume` and `apex summary`.

**A run started from a terminal** is not under `UI/owner/`. It is written to the folder its own configuration names (look in the configuration you passed to `uv run apex run`). If you do not remember it, `apex summary` accepts a folder holding runs and searches it. `FOLDER_WITH_RESULTS` is that folder; use your own path:

```bash
uv run apex summary FOLDER_WITH_RESULTS
```

An optimization started from a terminal writes to `runs/<name>` next to its configuration unless its `[optimization]` section sets `output_dir`. A prediction writes to `predictions/<name>` inside its run directory unless its `[prediction]` section sets `output_dir`.

## Getting a prediction to show

A prediction does not appear by itself after a history-matching run: it is its own piece of work, forecast from a finished run, with its own configuration. First find the run's directory (see above), then:

1. **Choose the vectors.** `vectors` (in `[prediction.outputs]`) must name series your case reports. The safest source is a prediction example from `examples` made for the same kind of case as your run: copy it and keep the vector names or patterns in its `[prediction.outputs]` section. If you write a pattern such as `WOPR:*` that your case does not have, validate the file (step 3) and read what it reports before you submit.
2. **Create the prediction configuration.** The `editor` cannot create a new file: it only opens, edits and saves files that already exist in the workspace. So a new file must come from one of two places:
   - Copy a prediction example from `examples` (the copy appears in the `editor`) and change its `run_dir` and `ensembles` to your own, keeping its `vectors` if they suit your case;
   - or create the file in a terminal with any text editor and save it directly in the workspace folder. With `roots` empty that is `configs` of the services root, for example `~/.apex/service/configs/forecast_1.toml`; if the folder does not exist yet:

   ```bash
   mkdir -p ~/.apex/service/configs
   ```

   With `roots` set, save the file directly in one of your roots instead. Once saved there, reload the `editor` and it lists the file; from then on you can open, edit, validate and save it there. In the file, `run_dir` is the run to forecast from; `ensembles` says which ensembles; `[prediction.outputs]` says which series, with `vectors` as summary vectors or shell-style patterns:

   ```toml
   [prediction]
   name = "forecast_1"
   run_dir = "/home/alice/.apex/service/configs/UI/owner/run_b"
   ensembles = ["prior", "posterior"]
   include_mean_model = false
   check_history = true
   percentile_convention = "percentile"

   [prediction.outputs]
   vectors = ["WOPR:*"]
   times = "report"
   ```

   Replace `run_dir` with the whole path of your own run directory: the path you confirmed with `apex report`, written out from `/` (no `~`, no `$APEX_HOME`; `realpath` prints it), and replace `WOPR:*` with your own vectors. The options:
   - `ensembles` entries are `posterior` (after history matching), `prior` (before it), `iteration:<k>` (one earlier iteration, for example `iteration:2`) and, in synthetic cases only, `truth`. Listing both `prior` and `posterior` lets you compare them.
   - `include_mean_model` (default `false`): when `true`, each ensemble's mean model is forecast as well.
   - `check_history` (default `true`): the prediction fails unless the forecast reproduces the run's stored forecasts over the history period. If it fails, first check that `run_dir` is the finished run you meant to forecast from and that `vectors` are series that run reported; correct them and submit again. Keep the check on, so that a forecast that does not match the history is never presented as good.
   - `percentile_convention` is `percentile` (p10 is the 10th percentile) or `exceedance` (SPE-PRMS labels: P90 is the value exceeded with 90 % probability).
   - `scores` is for synthetic cases only: a list of forecast scores against the truth, used together with `truth` in `ensembles`. Skip it, as in the examples here, unless you are working on a synthetic case; then copy a prediction example from `examples` and keep the score names it already uses.
   - `times` is `"report"` (every report time) or a list of ISO dates, never a mix. A complete configuration with chosen dates:

     ```toml
     [prediction]
     name = "forecast_dates"
     run_dir = "/home/alice/.apex/service/configs/UI/owner/run_b"
     ensembles = ["posterior"]

     [prediction.outputs]
     vectors = ["WOPR:*"]
     times = ["2030-01-01", "2031-01-01"]
     ```
   - Without `output_dir`, the results go to `predictions/<name>` inside the run directory.
3. Validate it with the `editor`'s validate control (or `uv run apex validate` on the file).
4. Save and submit it from the `editor`, then follow it in `jobs`; its kind is `prediction`. Once its events say it has ended, open `#/prediction`.

   **Is it your forecast?** `#/prediction` has no list in front of it and no control on the page to choose between predictions. To confirm that what you see is the forecast you just ran, compare the prediction's `name` and the time its job ended in `jobs` with what the page shows. If you cannot tell, or if you have run several predictions, give each its own `name` in `[prediction]` and check a particular forecast from a terminal with `uv run apex report` on that prediction's directory (`predictions/<name>` inside its run directory):

   ```bash
   uv run apex report ~/.apex/service/configs/UI/owner/run_b/predictions/forecast_1
   ```

   A prediction that worked shows percentiles of the forecast and, in a synthetic case where you forecast `truth` and set `scores`, forecast scores. If the page shows nothing, check that the prediction job ended without an error and that the `editor` did not hold or refuse the submission.

## Pitfalls

- **Empty lists.** `jobs`, `runs`, `optimizations` and `studies` show only what you submitted from the web UI. Empty usually means nothing was submitted from there, the submission was held or failed, or the web UI uses a different services root.
- **An empty `prediction` page.** A history-matching run alone does not produce a prediction; submit a prediction configuration and let it end.
- **Several predictions.** `prediction` offers no way to choose between them; compare names and times with `jobs`, and use `uv run apex report` on a prediction's directory to look at a specific one.
- **A failing history check.** Check `run_dir` and `vectors` before anything else.
- **A new file that the `editor` does not list.** The `editor` cannot create files. Copy an example from `examples`, or save the file from a terminal in the workspace, then reload.
- **Vector patterns that match nothing.** Take `vectors` from a prediction example for your kind of case and validate the file before submitting.
- **Different services roots.** The approval is kept under a services root, so a terminal on a different root may not find the token. Use the same `APEX_HOME` or pass `--root`.
- **A copied example that is not listed.** Check `roots` of `[workspace]` in the web UI's own services root before copying again.
- **A costly first example.** If the plan is near or above `max_runs` or `max_simulator_runs`, the submission is held. Pick a cheaper example rather than editing a large one.
- **A held submission** does not run until `apex approve TOKEN` has been run; then submit the same file again, unchanged.
- **A wrong run path.** The folder of your runs depends on `roots`; the paths in the examples are placeholders. See "Finding your run directory".
- **`apex gc`.** If you are new, do not run it. `uv run apex gc` acts at once: it forgets runs whose folder is gone and prunes what the service keeps, with no preview. `--chats` and `--guests` also act at once (they apply the limits of `[chat]` and `[guests]`; your own work is never pruned that way). `--code` also removes old saved copies of APEX that no job or process uses, and runs the installed maintenance tasks. `uv run apex gc --code --dry-run` is the only preview: it lists what would go and removes nothing. `--dry-run` goes only with `--code`.
- **Starting work from a terminal.** Work started with `apex run`, `apex optimize`, `apex predict` or `apex submit` is not listed by the web UI.
- **Pages that need an item.** `job`, `run` and `optimization` describe one item: open them from their list.
- **Wrong folder in the terminal.** Type `uv run apex ...` from the APEX folder.
- **Saving without validating.** Validate in the `editor` first.
- **Guessing option names.** Check `plugins` for exact names, types and defaults.
- **A method option in the wrong section.** Shared keys such as `max_iterations` go in `[method]`; the method's own options go in `[method.options]`.
- **A strategy that does not fit the method.** `full` is refused by `esmda`; use `approx` there.
- **Examples are copies.** Edit your copy, not the catalogue.
- **Stop is not instant.** A run stops at its next checkpoint.
- **Run directories.** `apex stop`, `apex resume` and `apex report` need a run directory; only `apex summary` searches folders.

## What to read next

1. [The agents page](agents.md): what `agents` offers and how to run each public agent.
2. Inside the web UI itself: `plugins` for every plugin's options and defaults, and `examples` for ready-made configurations to copy into the `editor`.
