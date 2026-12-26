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
  - cli:apex surrogate build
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

By the end of this lesson you will know what the main pages of the APEX web UI show, how to move between them, and how to follow a piece of work from an example configuration to its results, including a forecast (prediction).

Two pages matter from the first minute: `editor` and `jobs`. The `editor` page is where you open, edit, validate and save a TOML file in your workspace. A history match, prediction or optimization that you submit from the web UI then appears on the `jobs` page. A study is followed on the `studies` page.

The `agents` page lists APEX's public agents and says how to run each from the web UI. You can skip it on a first pass; it is covered on [the agents page](agents.md).

## Prerequisites

- **A running APEX web UI and its address.** This lesson starts once the web UI is up and you can open it in your browser. If someone else runs the APEX service, ask them for the address and for the services root it uses (defined below). If nobody runs it for you, ask the person who installed APEX how to start it on your system. Pages are reached by a `#` route after that address, for example `#/jobs`.
- **A terminal on the machine that runs the service**, or one with access to its files. You use it to approve a held submission, find a run's directory and run the optional commands.
  - Paths such as `~/.apex/service/...` on this page mean the home folder of the account that runs the service. If you use a different account, `~` points to your own home, so write the service's full path instead, and pass its services root with `--root` where a command accepts it.
  - If you have no such access, you can still use the browser. Ask the person who runs the service to approve a held token for you, to give you the full path of your run directory, and to run `uv run apex report` when you need it.
- **The APEX folder.** Every APEX command on this page is typed as `uv run apex ...` from the folder you installed or cloned APEX into when you followed the README's installation. To check that you are in it, run `uv run apex plugins`: if it prints a list of plugins, you are in the right place.

**Without a web UI** you can still do history matching and forecasting from a terminal, with configuration files of your own. Replace the file names with yours; `RUN_DIR` is the folder your run configuration names:

```bash
uv run apex validate my_configs/config.toml
uv run apex run my_configs/config.toml
uv run apex report RUN_DIR
```

**Which route this lesson uses.** It submits from the web UI: the `editor` page's submit control (or a launch made through the web UI's chat assistant, which is configured by the `[chat]` section, `service:chat`, of `service.toml` in the services root; if you are new, ignore it). Work that you start from a terminal with `uv run apex run`, `uv run apex optimize`, `uv run apex predict`, `uv run apex surrogate build` or `uv run apex submit` is a separate path: it is not listed in `jobs`, `runs`, `optimizations` or `studies`, and it writes to the folder its own configuration names.

The pages `jobs`, `runs`, `optimizations` and `studies` are empty until work has been submitted from the web UI.

## Words used on this page

- **Ensemble**: a set of versions of the model (its members) that differ in their uncertain inputs.
- **History matching**: adjusting the uncertain inputs of a model so that its simulated results match observed data. A history-matching run produces what you view in `runs` and `run`, and its result is what a prediction forecasts from.
- **Prior and posterior**: the `prior` ensemble is the one before history matching; the `posterior` ensemble is the one after it has been matched to the data.
- **Prediction**: a forecast of a history-matching run's ensembles beyond the history.
- **Plugin**: a named, selectable component of APEX, such as an ensemble method or an update strategy. You choose a plugin by name in a configuration and give it options. The `plugins` page lists them all.
- **Registry**: a named group of plugins of one kind. For example, the `priors` registry has a plugin called `file`, which reads a stored ensemble from an `.npz` file (its `ensemble_file` option names the file). The `surrogate_designs` registry also has a plugin called `file`, which takes the columns of a stored ensemble, next to `prior` (draws from the case's prior generators) and `run` (the forecasts a history-matching run already holds). The same name in two registries is two different plugins. You do not need any of them on a first pass.
- **Workflow**: the kind of work a configuration is for: history matching, prediction, optimization, study or surrogate build. The `examples` page groups its catalogue by workflow, and the `plugins` page groups plugins by workflow and registry.
- **Job**: one piece of work you submitted from the web UI. The service runs it in the background, and `jobs` lists it with its kind, state, progress and when it ran. In this lesson the kinds you meet are `run` (history matching) and `prediction`; `optimization` and `surrogate` are kinds too.
- **Run and simulator run**: a *run* is one piece of work such as one history-matching run. A *simulator run* is one execution of the simulator for one member at one step.
- **Approval** (`service:approval`): a large submission is held until a person approves it. Two limits apply, counted separately: `max_runs` (default 20) limits runs and `max_simulator_runs` (default 20000) limits simulator runs. A submission is held as soon as either number exceeds its limit.
- **Services root**: the folder where APEX keeps its service data, including the record of your jobs and `service.toml`. The default is `$APEX_HOME` if that variable is set, else `~/.apex/service`.
  - To see what your terminal uses, run `echo "$APEX_HOME"`. A path means that is the root; an empty line means the default applies. (This is a shell command, not an APEX command.)
  - To give your terminal a root, run `export APEX_HOME=/path/to/root`, or add `--root /path/to/root` to a single command. `apex submit`, `apex validate`, `apex study compare`, `apex approve` and `apex gc` accept `--root`.
- **Section labels such as `history_match:method`**: names the plugin reference uses for a configuration section; you never type them. `history_match:method` is the `[method]` section of a history-matching configuration. `prediction:prediction` is `[prediction]`. `optimization:optimization` is `[optimization]` (it needs a `name` and a `seed`), and `optimization:objectives` is the list of objectives of an optimization. `service:service`, `service:approval`, `service:workspace`, `service:chat` and `service:guests` are the `[service]`, `[approval]`, `[workspace]`, `[chat]` and `[guests]` sections of `service.toml`, which lives in the services root.
- **Service settings** (`service:service`): `max_concurrent_jobs` (default 2) is how many jobs may run at once. `poll_s` (default 1.0), `max_retries` (default 2) and `routines` (default true) are housekeeping settings. If you are new, leave all four at their defaults.
- **Workspace** (`service:workspace`): the folders whose `.toml` files the `editor` lists and may write. If `roots` is empty, the workspace is the `configs` folder of the services root; if `roots` is set, it is those folders, and a file must be saved in one of them or in a folder below it.
  - Example with `roots` empty: `~/.apex/service/configs/my_config.toml`.
  - Example with `roots = ["/data/apex_configs"]`: `/data/apex_configs/my_config.toml`.
  - Work submitted from the web UI and copies of examples are written under the `ui_folder` (default `UI`) of the first root: your own to `UI/owner/`, a guest called `<name>` to `UI/guests/<name>/`.
  - Work a guest submitted is kept only for the limits of `[guests]` (`service:guests`): `retention_days` (default 30) and `max_storage_mb` (default 500). Your own work is never pruned by them.
  - A terminal command that takes a configuration needs the file's path. This page uses `my_configs/config.toml` as a stand-in; replace it.
- **History-matching method**: the `[method]` section names an algorithm from the `methods` registry. The methods you will meet are `esmda` (a fixed schedule of inflation factors, one per step) and the iterative methods `gies`, `gn_enrml` and `lm_enrml`. Iterative methods also take `max_iterations` (default 10).
- **Analysis step**: one update of the ensemble against the data. With `esmda` there is one step per number in `inflation`, so `inflation = [4.0, 2.0, 1.0]` means 3 steps. For iterative methods, `max_iterations` is the budget. `--max-steps` counts these steps.
- **Strategy**: the update strategy of a method, from the `update_strategies` registry. `approx` is an approximate update that suits `esmda`. `full` is a full Levenberg-Marquardt update that includes a *prior-increment term* (each member is pulled back towards its own prior state). Only iterative methods have that term, so `full` works with `gies`, `lm_enrml` and `gn_enrml`, and is refused with `esmda`.
- **Optional method keys**: `[method]` also accepts `localization`, `damping`, `schedule` and `diagnostics`. Leave all four out for a first run. `schedule` belongs to iterative methods. `damping` chooses a damping scheme from the `damping_schemes` registry, `rlmmac` or `lm`, for `gies` and `lm_enrml`; without it the method uses its own default scheme (`rlmmac` for `gies`, `lm` for `lm_enrml`). Look up details in `plugins`.
- **Data mismatch**: how far the simulated results are from the observed data; lower is better. `run` charts it at every step, and `uv run apex report` prints its history.
- **Checkpoint**: a point where a run saves its state so it can be continued. Stop (on `job`, or `apex stop`) asks the run to stop and it does so at its next checkpoint, so it can take a little while; Resume (or `apex resume`) continues from the last checkpoint.
- **Run directory**: the folder of one run. `apex stop`, `apex resume` and `apex report` take it; `apex summary` takes run directories or folders holding runs.
- **Annotation**: a `key=value` label attached when work is submitted from a terminal with `uv run apex submit --annotation key=value`. The filter on `runs` uses these labels. If you only submit from the `editor`, ignore the filter.
- **Summary vector**: a time series that the simulator reports for your case, such as the oil production rate of a well. A name like `WOPR:*` is a shell-style pattern: it matches every vector whose name starts with `WOPR:`. The names that exist depend on your case.
- **Synthetic case**: a test case whose observed data were generated from a known true model.
- **Front**: with several objectives, the set of best trade-offs. `optimization` shows it.
- **Study**: a set of variants of a setup that you compare. Skip studies on a first pass.
- **Surrogate build**: a stand-in model for the simulator, built from full simulator runs. You can ignore this for now.

## How the UI is organised

Every route is written after a `#` in the address bar. Pages describing one item (`job`, `run`, `optimization`) are reached by opening an entry from the matching list; you never type the `{job}`, `{run}` or `{optimization}` part. The `prediction` page has its own fixed route, `#/prediction`.

### Setting up and configuring

| Page | Route | What it shows |
|---|---|---|
| `examples` | `#/examples` | The examples catalogue by workflow. Copy one into your folder. |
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
| `studies` | `#/studies` | Your studies and their state. |
| `prediction` | `#/prediction` | A prediction's percentiles and forecast scores. |

![The runs page](img/webui-runs.png)

![A single run](img/webui-run.png)

![The optimizations page](img/webui-optimizations.png)

![A single optimization](img/webui-optimization.png)

![The studies page](img/webui-studies.png)

![The prediction page](img/webui-prediction.png)

Three further pages belong to studies and surrogates, and you can skip them on a first pass:

- A study's own page shows its comparison: each method and variant's metrics over the replicates.
- The `surrogates` page lists your surrogate builds and checks and their state.
- The `surrogate` page shows one surrogate build: its runs, its gate (the test of the fit on runs held out from it), its timings, a check on new runs and its agents.

## Steps

1. Open the web UI at its address. Start at `examples` if you are new, or at `jobs` if you already have work going.
2. In `examples`, use the copy action on an entry. The new file is then listed in the `editor` under the example's name; that is how you know the copy worked.
3. While editing, look up plugin names, options and defaults in `plugins` instead of guessing. In a terminal:

   ```bash
   uv run apex plugins --json
   ```

   Without `--json` it lists every plugin with its options; with `--json` you get full descriptions as JSON.
4. Validate before you rely on a file. In the `editor`, open the file, edit it if needed, use its validate control and read what it reports: problems, if any, and the plan of the cost. From a terminal:

   ```bash
   uv run apex validate my_configs/config.toml
   ```

   It accepts a run, prediction, optimization, study or surrogate build configuration, reports problems and plans the cost without simulating. `--json` gives the validation as JSON; `--root` names the services root.

   **Reading the plan.** The plan states how many runs and how many simulator runs your file would need. Compare each with its approval limit: runs with `max_runs` (default 20), simulator runs with `max_simulator_runs` (default 20000). The submission is held if either number is above its limit; being far below both is what you want for a first run. More steps or more members grow the simulator runs, not the number of runs. For illustration, a plan of 400 simulator runs and 1 run is far below both limits. A plan of 25000 simulator runs and 1 run is held, because the simulator runs are above 20000. A plan of 400 simulator runs and 25 runs is held too, because the runs are above 20.

   **Which option goes where.** In `[method]`, every method takes `name` and `strategy` directly in the section, with the optional `localization` and `diagnostics`. Iterative methods also take `max_iterations` and `schedule` there, and `gies` and `lm_enrml` take `damping`. The options of the chosen method itself (for example `inflation` of `esmda`, or `max_inner_iterations` of `lm_enrml`) go in `[method.options]`. `plugins` shows each method's own options.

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
5. Save the file in the `editor` and submit it with the editor's submit control. Right after you press submit, the `editor` shows a notice with one of three outcomes:
   - **Accepted:** no held notice and no error. A history match, prediction or optimization gets a new row in `jobs`.
   - **Refused (an error):** the notice names the problem. Fix the file, save and submit again.
   - **Held for approval:** the notice contains a token. Copy the token exactly and approve it in a terminal:

   ```bash
   uv run apex approve TOKEN
   ```

   If your terminal's services root differs from the web UI's, add the web UI's root:

   ```bash
   uv run apex approve TOKEN --root /path/to/root
   ```

   The approval does not start anything by itself. Go back to the `editor` and press submit again on the same file. Do not edit it and do not save it again first: any change makes it a different submission that needs its own token. When the resubmission is accepted, the editor no longer shows the held notice.

   If the held notice comes back with a token after you resubmitted, one of two things is true:
   - You changed the file after approving, so it is a different submission. Approve the new token with `uv run apex approve NEW_TOKEN`, then press submit again without touching the file.
   - The web UI uses a different services root from your terminal. Ask whoever runs the web UI for its root, approve again with `--root` set to it, and submit again.
6. Find your work in `jobs` and open it to reach `job`.
7. From `job`, follow the links to its runs and open one in `run`.
8. Optional: `optimizations`, `studies` and `prediction` stay empty until you submit the matching kind of work. Optimizations and studies are submitted the same way, from the `editor`; copy a matching example from `examples`, validate it and read its plan first. What to check afterwards:
   - **Optimization.** Once its job is listed in `jobs`, open the entry in `optimizations`. `optimization` charts the objective over its steps; an optimizer minimises it, so it should generally fall. With several objectives, `optimization` also shows the front.
   - **Study.** Follow it on the `studies` page, which shows each study's state: look there to see whether it has ended. Then open the entry, or run `uv run apex study compare NAME` in a terminal. See "Reading a study's comparison" below.

   A forecast is the next thing to add: see "Getting a prediction to show".

## Reading a study's comparison

A study's comparison lists each method and variant with its metrics over the replicates (repeats of the same setup). The metric names depend on your study, so read them on the page. Which direction is better follows from what the metric measures: for a metric that measures a mismatch or an error, such as the data mismatch, lower is better.

To print the comparison in a terminal, replace `NAME` with the study's name:

```bash
uv run apex study compare NAME
```

Add `--json` to get it as JSON:

```bash
uv run apex study compare NAME --json
```

For illustration only, with invented numbers and names, suppose two variants of one method were compared on a mismatch metric:

| Variant | Mismatch, mean over replicates |
|---|---|
| `variant_a` | 1.9 |
| `variant_b` | 1.2 |

Because lower is better for a mismatch, `variant_b` is the one to prefer. Check that the gap is larger than the spread between replicates; if the replicates of the two variants overlap, the study does not separate them.

## Finding your run directory

You need a run's directory to stop, resume or report on it from a terminal, and to forecast from it. Read this before the worked example, which uses it. The `~` in these commands is the home of the account that runs the service (see "Prerequisites").

**A run submitted from the web UI** is written to `UI/owner/runs/<name>` in the first workspace root, where `<name>` is the `name` in the `[run]` section of its configuration.

- With `roots` empty, your runs are in `configs/UI/owner/runs/` in the services root, for example `~/.apex/service/configs/UI/owner/runs/`.
- If `roots` is set, they are in your first root plus `UI/owner/runs` (with your own folder name in place of `UI` if you changed `ui_folder`).

`UI/owner/` holds one folder per kind of work: `runs`, `studies`, `optimizations` and `surrogates` for what you submitted, and `examples` for the examples you copied, each copy in a folder of its own.

List your runs, newest first, one name per line (`-t` sorts by modification time, `-1` prints only the names):

```bash
ls -1t ~/.apex/service/configs/UI/owner/runs/
```

The output looks like this (the names are stand-ins):

```text
run_b
run_a
```

The first line, here `run_b`, is the run changed most recently. If you have submitted only one run since you started, that is yours. Append the name to the folder path. Once the job has ended, confirm it:

```bash
uv run apex report ~/.apex/service/configs/UI/owner/runs/run_b
```

- **If it prints the data mismatch history**, the entry is a run directory.
- **If it prints an error and no history**, the run may have failed before its first result. Read its events on the `job` page, or try the next name in the list.
- A prediction is also accepted by `apex report`, but it is not in this list: it lives in `predictions/<name>` inside its run directory.

**Using the path.** In a terminal, `~` works because your shell expands it. In a TOML file write the whole path, starting from `/`, for example `/home/alice/.apex/service/configs/UI/owner/runs/run_b`. To print the expanded path, use the shell command `realpath` (not an APEX command):

```bash
realpath ~/.apex/service/configs/UI/owner/runs/run_b
```

**A run started from a terminal** is written to the folder its own configuration names. For a configuration of your own that is not under `UI/owner/`; a copy that the web UI made of an example may name that folder. If you do not remember it, `apex summary` accepts a folder holding runs and searches it. `FOLDER_WITH_RESULTS` is that folder; use your own path:

```bash
uv run apex summary FOLDER_WITH_RESULTS
```

An optimization started from a terminal writes to `runs/<name>` next to its configuration unless its `[optimization]` section sets `output_dir`. A prediction writes to `predictions/<name>` inside its run directory unless its `[prediction]` section sets `output_dir`.

## Worked example: from an example to a result

The path is `examples` (copy) -> `editor` (validate, save, submit) -> `jobs` -> `job` -> `run`. Throughout, `run_b` stands for the folder name of your own run.

1. **Pick a cheap example.** Go to `#/examples` and look under the history-matching group. Let the plan decide which is cheap. Copy two or three history-matching examples. Each copy is listed in the `editor` under the example's name, which tells them apart. Only submitted files become jobs, so you can leave the copies you do not keep alone. Open each copy in the `editor` and use its validate control: the plan it reports is what you compare. Keep the one whose plan is far below the limits: 1 run and a few hundred simulator runs, against `max_runs` 20 and `max_simulator_runs` 20000. Submit that one file only, so the job you create is easy to recognise. Note the name of the example you keep: you will need it again when you choose a prediction example.
2. Open the chosen copy in `#/editor`. For a first run, do not edit anything.
   - If the file's `[method]` names an iterative method (`gies`, `gn_enrml` or `lm_enrml`), `max_iterations` is its budget (default 10); do not raise it above 10, because every extra iteration is more simulator runs.
   - If it names `esmda`, the steps come from `inflation`, one per number. Leave `inflation` as it is; adding numbers adds steps and simulator runs.
   - **If the file is not listed**, check that you are looking at the web UI that did the copy, check `roots` of `[workspace]` in that root's `service.toml` (or the `configs` folder of the services root when `roots` is empty), and reload the page.
3. Validate again if you changed anything, fix what is reported, read the plan against `max_runs` and `max_simulator_runs`, then save.
4. Submit. If an error appears, fix, save and submit again. If the submission is held, copy the token from the notice, run `uv run apex approve TOKEN` (add `--root /path/to/root` if needed), and press submit again without editing or saving.
5. Go to `#/jobs`. Because you submitted only one file, the newest row of kind `run` is your job. Open it. It may take a while to finish; the `job` page keeps updating.
   - **If the list is empty**, the submission did not become a job. Go back to the `editor` and read what it showed after submit: an error (fix and submit again) or the held notice (approve, then submit again). Also check that the web UI uses the services root you expect.
6. On `job`, watch the live events and progress. Run links appear on the page, and the events say when the job has ended. Warnings, if any, appear among these events. If the events report an error and no run links appear, the job failed or was stopped: read the last events before doing anything else.
7. Optional: Stop on `job` asks the run to stop at its next checkpoint, and Resume continues from the last checkpoint. From a terminal the same is done with `apex stop` and `apex resume` on your run directory. Find it with the `ls -1t` command in "Finding your run directory" above; while the run is going, take the newest entry.

   ```bash
   uv run apex stop ~/.apex/service/configs/UI/owner/runs/run_b
   uv run apex resume ~/.apex/service/configs/UI/owner/runs/run_b
   ```

   `apex stop` only works on a run that is still running. `apex resume` also accepts `--max-steps`, to stop again after that many further analysis steps:

   ```bash
   uv run apex resume ~/.apex/service/configs/UI/owner/runs/run_b --max-steps 2
   ```

8. Follow a link from `job` to `run`.
9. On `run`, the performance metrics are drawn as charts, one point per step. The charts are named after the metrics, so the exact titles depend on your case. To see the data mismatch as numbers, print its history for your run directory:

   ```bash
   uv run apex report ~/.apex/service/configs/UI/owner/runs/run_b
   ```

   It lists the data mismatch at each step. In a healthy run the data mismatch generally goes down: compare the first step with the last. For illustration, a first-step value of 5.0 that ends near 1.2 is a clear fall; small wobbles between neighbouring steps are normal. Your numbers will differ.
   - **Down, no warnings:** nothing to change.
   - **Down, with warnings:** with the unedited example you can leave them. If you edited the file and a warning names an option you changed, correct it, validate and submit again.
   - **Flat or rising, job ended normally:** fix what the job's warnings name. If there are none and you did not edit the file, copy a different history-matching example from `examples`. If you edited the file, change one option at a time, looking options up in `plugins`.
   - **The job failed:** read the last events on `job`, fix the file or option named, validate and submit again.
10. To see all your runs, go to `#/runs` and open an entry.
11. Optional, in a terminal, summarise a run:

    ```bash
    uv run apex summary ~/.apex/service/configs/UI/owner/runs/run_b --output report.md --title "My run"
    ```

    The Markdown goes to `report.md` with a CSV next to it. Without `--output` it prints; without `--title` the title is "Results summary".
12. Optional, write figures:

    ```bash
    uv run apex report ~/.apex/service/configs/UI/owner/runs/run_b --plots
    ```

    It prints the data mismatch history and metrics, and `--plots` also writes PNG and PDF figures into the `report` folder of the run directory. To choose the folder:

    ```bash
    uv run apex report ~/.apex/service/configs/UI/owner/runs/run_b --plots --output my_figures
    ```

    `--font-size` sets the font size (default 12). `--output` is a file for `apex summary` but a folder for `apex report`.
13. Once your run has ended normally (its events on `job` say it has ended and run links are there), continue to "Getting a prediction to show" with the run directory you found.

## Getting a prediction to show

A prediction does not appear by itself after a history-matching run: it is its own piece of work, forecast from a finished run, with its own configuration. First find the run's directory (see "Finding your run directory"), then:

1. **Create the prediction file.** In `examples`, go to the prediction group and look for an entry that names the same case as the history-matching example you submitted (for illustration, if you submitted an example called `field_a_esmda`, look for a prediction entry with `field_a` in its name). Copy it and open the copy in the `editor`. Then:
   - set `name = "forecast_1"` in `[prediction]`, the name the later steps use;
   - set `run_dir` to the whole path of your run directory;
   - set `ensembles = ["prior", "posterior"]` for a first forecast;
   - keep the `vectors` in `[prediction.outputs]` as they are, because the example is for your case.

   **If no prediction example matches your case**, write the file yourself: save a `.toml` file directly in the workspace folder, with any text editor. With `roots` empty that is `configs` of the services root, for example `~/.apex/service/configs/forecast_1.toml`; if the folder does not exist yet:

   ```bash
   mkdir -p ~/.apex/service/configs
   ```

   With `roots` set, save the file directly in one of your roots instead. Reload the `editor` and it lists the file.

   The file needs `name`, `run_dir` and the `[prediction.outputs]` section with `vectors`:

   ```toml
   [prediction]
   name = "forecast_1"
   run_dir = "/home/alice/.apex/service/configs/UI/owner/runs/run_b"
   ensembles = ["prior", "posterior"]
   include_mean_model = false
   check_history = true
   percentile_convention = "percentile"

   [prediction.outputs]
   vectors = ["*"]
   times = "report"
   ```

   Replace `run_dir` with your own path, written out from `/` (no `~`, no `$APEX_HOME`; `realpath` prints it).

   The pattern `*` matches every vector name, so you do not need to know the names for a first forecast. To forecast only some, list their names or narrower patterns, such as `WOPR:*`. If your case uses an Eclipse-style input deck, the vector names are those requested in the deck's `SUMMARY` section.

   The options:
   - `ensembles` entries are `posterior` (after history matching), `prior` (before it), `iteration:<k>` (the ensemble at iteration `k` of the run) and, in synthetic cases only, `truth`. Listing both `prior` and `posterior` lets you compare them.
   - `include_mean_model` (default `false`): when `true`, each ensemble's mean model is forecast as well. The mean model is the single model whose uncertain inputs are the average of those of the ensemble's members. Its forecast is not the same thing as the average of the members' forecasts.
   - `check_history` (default `true`): the prediction fails unless the forecast reproduces the run's stored forecasts over the history period. If it fails, first check that `run_dir` is the finished run you meant to forecast from and that `vectors` are series that run reported; correct them and submit again. Keep the check on, so that a forecast that does not match the history is never presented as good.
   - `percentile_convention` is `percentile` (p10 is the 10th percentile) or `exceedance` (SPE-PRMS labels: P90 is the value exceeded with 90 % probability).
   - `scores` is for synthetic cases only: a list of forecast scores against the truth, used together with `truth` in `ensembles`. Skip it unless you are working on a synthetic case; then copy a prediction example from `examples` and keep the score names it already uses.
   - `times` is `"report"` (every report time) or a list of ISO dates, never a mix. A complete configuration with chosen dates:

     ```toml
     [prediction]
     name = "forecast_dates"
     run_dir = "/home/alice/.apex/service/configs/UI/owner/runs/run_b"
     ensembles = ["posterior"]

     [prediction.outputs]
     vectors = ["WOPR:*"]
     times = ["2030-01-01", "2031-01-01"]
     ```
   - Without `output_dir`, the results go to `predictions/<name>` inside the run directory.
2. **Validate it** with the `editor`'s validate control (or `uv run apex validate` on the file). Fix anything it reports, and validate again.
3. **Save and submit it** from the `editor`, then follow it in `jobs`; its kind is `prediction`. Once its events say it has ended, open `#/prediction`.

   **Reading one particular prediction.** Once you have more than one, do not assume that `#/prediction` shows the latest. Each prediction with its own `name` has its own directory, so report on the directory of the one you mean:

   ```bash
   uv run apex report ~/.apex/service/configs/UI/owner/runs/run_b/predictions/forecast_1 --plots
   ```

   The figures go to the `report` folder of that prediction directory. They belong to `forecast_1`, so read that prediction from them.

4. **Read it.** A prediction that worked shows percentiles of the forecast for each vector over time and, in a synthetic case where you forecast `truth` and set `scores`, forecast scores. With both `prior` and `posterior` listed, compare their percentiles: over the history period the posterior should follow the observed data more closely, and beyond it the posterior's p10 to p90 band is usually narrower than the prior's. If the page shows nothing, check that the prediction job ended without an error and that the `editor` did not hold or refuse the submission.

A natural next step is to vary one thing, such as `percentile_convention`, or to add `iteration:1` to `ensembles`. For `iteration:1`, first run `uv run apex report` on the history-matching run and check that its data mismatch history lists at least one step after the starting one, so that the run has made an update.

To keep your first file, make a copy of it in the workspace folder and edit the copy. Use your own file name if it differs from `forecast_1.toml`, and your own root if `roots` is set:

```bash
cp ~/.apex/service/configs/forecast_1.toml ~/.apex/service/configs/forecast_2.toml
```

Reload the `editor`, open `forecast_2.toml`, set `name = "forecast_2"`, make your change, then save, validate and submit it as a new prediction.

## Pitfalls

- **Empty lists.** `jobs`, `runs`, `optimizations` and `studies` show only what you submitted from the web UI. Empty usually means nothing was submitted from there, the submission was held or failed, or the web UI uses a different services root.
- **Starting work from a terminal.** Work started with `apex run`, `apex optimize`, `apex predict`, `apex surrogate build` or `apex submit` is not listed by the web UI.
- **An empty `prediction` page.** A history-matching run alone does not produce a prediction; submit a prediction configuration and let it end.
- **Several predictions.** Give each its own `name`, and use `uv run apex report` on a prediction's directory to look at a specific one.
- **A terminal on the wrong machine or account.** `~` then points to a different home folder, and your runs are not there.
- **A failing history check.** Check `run_dir` and `vectors` before anything else.
- **A new file that the `editor` does not list.** Copy an example from `examples`, or save the `.toml` file in the workspace folder, then reload.
- **Vectors from another case.** Keep an example's `vectors` only if the example is for your case; otherwise use the ones your case reports, or `*`.
- **Different services roots.** The approval is kept under a services root, so a terminal on a different root may not find the token. Use the same `APEX_HOME` or pass `--root`.
- **A costly first example.** If the plan is above `max_runs` or `max_simulator_runs` (either one), the submission is held. Pick a cheaper example rather than editing a large one.
- **A held submission** does not run until `apex approve TOKEN` has been run; then press submit again on the unchanged file.
- **A wrong run path.** The paths in the examples are placeholders. Confirm yours with `apex report`.
- **Preferring the wrong study variant.** Check which direction is better for the metric before choosing; for a mismatch or an error, lower is better.
- **`apex gc`.** If you are new, do not run it. `uv run apex gc` acts at once: it forgets runs whose folder is gone and prunes what the service keeps, with no preview. `--chats` and `--guests` also act at once (they apply the limits of `[chat]` and `[guests]`; your own work is never pruned by the guests' limits). `--code` also removes old frozen copies of APEX that no job or process uses, and runs the installed maintenance tasks. `uv run apex gc --code --dry-run` is the preview for `--code`: it lists what would go and removes nothing. `--dry-run` goes only with `--code`.
- **Pages that need an item.** `job`, `run` and `optimization` describe one item: open them from their list.
- **Wrong folder in the terminal.** Type `uv run apex ...` from the APEX folder.
- **Saving without validating.** Validate in the `editor` first.
- **Guessing option names.** Check `plugins` for exact names, types and defaults.
- **A method option in the wrong section.** Keys such as `strategy` and `max_iterations` go in `[method]`; the method's own options go in `[method.options]`.
- **A strategy that does not fit the method.** `full` is refused by `esmda`; use `approx` there.
- **Examples are copies.** Edit your copy, not the catalogue.
- **Stop is not instant.** A run stops at its next checkpoint.
- **Run directories.** `apex stop`, `apex resume` and `apex report` need a run directory; only `apex summary` searches folders.

## What to read next

1. [The agents page](agents.md): what `agents` offers and how to run each public agent.
2. Inside the web UI itself: `plugins` for every plugin's options and defaults, and `examples` for ready-made configurations to copy into the `editor`.
