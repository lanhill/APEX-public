---
audience: public
---

# Surrogate models

!!! note "No surrogate model plugin is included yet"
    APEX's core ships the surrogate interface and the workflows on this page, but no surrogate model plugin yet: models come from installed packages, and `uv run apex plugins` lists those in the registry `surrogate_models`. A model implements the protocol `apex.core.surrogates.SurrogateModel` and is registered through the entry-point group `apex.surrogate_models`; to write one, see [Writing and registering your own plugin](getting_started/writing_a_plugin.md).

## Goal

A surrogate model is a fast model fitted to full simulator runs of one case, which can later stand in for the simulator. `apex surrogate build` makes one: it runs a design of full simulations, fits a surrogate plugin to some of them, and gates it on the others, which it never saw. `apex surrogate check` gates an existing model on new full runs.

After this page you can build a surrogate of a history-matching case, read its gate, check it again later, resume a build that stopped, and history-match the case with the surrogate making the forecasts, checked by the simulator. You can also build one over an optimization's controls and optimize with it, and use one in predictions (see [Predictions with a surrogate](#predictions-with-a-surrogate) below). A model is only ever used inside the domain where it was validated and within its gate's tolerance; outside, it refuses to answer, unless a history match or an optimization explicitly asks it to extrapolate (`outside = "surrogate"`, below).

## Prerequisites

- A history-matching or optimization configuration (`CASE.toml`) whose simulator you can run. A surrogate stands in for its whole simulator stack: the simulator, its parameterizations and its geophysics.
- A surrogate plugin. `uv run apex plugins` lists the registry `surrogate_models`; plugins come from installed packages.
- Times you can name. A surrogate answers *keys*: a key is one output vector of the case, such as `WOPR:P1`, at the times you ask for. Those times must be step indices or ISO dates (for example `2020-01-01`). Check the `times` you list in the build's `[case] outputs`, or the report dates of the observations when you use `outputs = "observations"`; if a time is neither a step index nor an ISO date, change it before building.

## Terms used on this page

- **Snapshot:** one full run of the design: what the simulator received and what it answered.
- **Training runs:** the snapshots the plugin is fitted on.
- **Held-out runs:** the snapshots the gate judges the fitted model on. They are drawn first, from the seed, so they stay the same whatever the number of training runs.
- **Reduced input space:** the compact coordinates the model itself uses to describe an input (for a field, far fewer numbers than cells). The domain is measured in these coordinates.
- **Mahalanobis ellipsoid:** an ellipsoid around the training and held-out points in those coordinates, shaped by how the points spread, so it is longer along directions where the runs varied more.
- **Domain:** where the model was validated. It is a box per coordinate (or, with `extent`, their convex hull or their Mahalanobis ellipsoid), a bound on how far an input may lie from the model's reduced input space, and the keys and times it was gated on. A member outside it is refused, never answered.
- **Gate:** the accuracy test on the held-out runs (see [The gate](#the-gate)).

## Steps

1. Write a build configuration next to the case and save it as `BUILD.toml`:

   ```toml
   [surrogate]
   name = "box_surrogate"
   model = "PLUGIN"                 # a name from the surrogate_models registry
   options = {}                     # the plugin's options
   seed = 7
   # extent = "box"                 # or "hull", "mahalanobis"

   [case]
   config_file = "CASE.toml"
   outputs = "observations"         # or { vectors = ["WOPR:P1"], times = ["2020-01-01"] }

   [design]
   plan = "prior"                   # "prior" | "lhs" | "file" | "run"
   training = 80
   held_out = 20

   [gate]
   sigma_ratio = 0.5
   ```

   `training` and `held_out` are counted separately: this design runs the simulator 100 times.

   `extent` chooses the shape of the domain. The default box is the widest: an input is accepted if each coordinate lies within the range the design covered. `"hull"` and `"mahalanobis"` are narrower, so more members are refused. Choose them when you want the model to answer only close to where the runs actually were; the narrower the domain, the more members a later history match or check will find outside it.

2. Check what it will cost; nothing runs:

   ```bash
   uv run apex validate BUILD.toml
   ```

   The plan counts the simulator runs the build will make (100 for the file above). Decide from that count whether the cost is acceptable, or whether the design should be smaller, before you build.

3. Build it. The full runs go through the case's `[execution]` (or the build's own `[execution]`), as `apex run` does:

   ```bash
   uv run apex surrogate build BUILD.toml
   ```

   The command prints the gate per datatype and exits with status 1 if the gate fails. A datatype passes when its error is within the tolerance (with `outputs = "observations"`, an RMS of `(surrogate − simulator) / σ` at most `sigma_ratio`). A passing build prints every datatype within its tolerance and exits with status 0.

   **If the gate fails,** the model is not usable. Typical remedies, then rebuild:
   - add training runs (raise `training`): with plan `file` or `run` the runs already made are kept (with `store`, only while the store has not grown), so only the missing members are simulated; with `prior` or `lhs` the members are drawn, so a larger count is a new build in another `output_dir`;
   - change the plugin's `options`: they are refitted on the runs already made;
   - use a design that fits the case better (`prior` for fields, `lhs` for a few scalar inputs);
   - loosen `sigma_ratio` only if the observation errors really allow it: the surrogate's error should lie well inside the data noise.

   A build also requires at least 90 % of its design's runs to succeed by default; a build whose runs mostly fail is refused rather than fitted.

4. Check the model on new full runs, drawn from the case's prior or taken from a history-matching run's posterior:

   ```bash
   uv run apex surrogate check runs/box_surrogate/model/surrogate.json --against CASE.toml --runs 10
   uv run apex surrogate check runs/box_surrogate/model/surrogate.json --against runs/my_gies_run --runs 10
   ```

   The model file never changes. The verdict goes to `runs/box_surrogate/checks/<id>/`, and `apex summary` reports the latest check with the build.

   - A member equal to one of the model's own runs (training or held-out) is left out and reported as trained on. If fewer than `--runs` members are new to the model, the check is refused: a stored prior returns its first columns whatever the seed, so check a stored-prior case against a run directory instead.
   - A model that can predict only the runs it was built on is refused before any run, with its reason: the check draws new members.
   - Members outside the model's domain are reported and not gated: the model refuses them.
   - The check passes only if the gate passes, at least `--min-success-fraction` of the runs succeed (0.9 by default) and at least `--min-inside` of the successful runs lie inside the domain (0.8 by default). A check that fails on too few successful runs is still recorded, as failed, and becomes the model's latest check.
   - Choosing `--min-inside`: the domain is only as wide as the design's runs, so new draws from the same prior often fall outside a small design's box. With 25 runs in a few coordinates, 30–50 % of prior draws can lie outside, and the default 0.8 then fails the check: this is the check working (the model cannot answer those members), not a fault of the model. A larger design, or checking against members like those the model will be asked about (a run's posterior, which lies inside the prior's bulk), raises the share. Lower `--min-inside` only to judge the model's accuracy where it is valid, knowing that the members outside will be refused when it is used.

5. Summarise builds with `uv run apex summary runs/` (see [Run summaries](summaries.md)).

## A worked example

Suppose a history-matching case `CASE.toml` has 20 uncertain scalar inputs and you want a surrogate for the observed data.

1. Save the file from step 1 as `BUILD.toml`, with `model` set to a name that `uv run apex plugins` lists.
2. Run `uv run apex validate BUILD.toml`: it reports 100 simulator runs. You accept that cost.
3. Run `uv run apex surrogate build BUILD.toml`. The gate prints per datatype. Suppose one datatype is above `sigma_ratio`: raise `training` to 160 in `BUILD.toml` and run the same command again; the first 100 runs are reused.
4. When the exit status is 0, run `uv run apex surrogate check runs/box_surrogate/model/surrogate.json --against CASE.toml --runs 10`. If it fails only on `--min-inside`, the design is small for the prior: enlarge it, or check against a run's posterior.
5. Add the `[surrogate]` section of [History matching with a surrogate](#history-matching-with-a-surrogate) to `CASE.toml` and run `uv run apex run CASE.toml`.

## Designs

- `prior`: draws from the case's prior generators, so fields keep their geostatistics. A prior that gives stored columns (`file`) is refused: use plan `file` with its ensemble. In any design, a held-out run equal to a training run is refused.
- `lhs`: a Latin hypercube over the state, one point per stratum of each coordinate. The box is `[design.box]` per state variable (`x = [lo, hi]` for every entry), else the variables' bounds, which must then be finite. It suits a few scalar inputs; draw fields from their prior.
- `file`: columns of a stored ensemble, `ensemble_file`, an `.npz` with one `(size, n)` array per state variable.
- `run`: the forecasts a history-matching run already holds. No simulator runs. The run must be of the same simulator stack, and its stored forecasts must be the keys' raw values. Members whose stored forecasts are not finite at every key are recorded as failed and left out. The held-out members are taken first from the run's members, chosen by the seed, and the training members come from the rest.
- `store`: the runs a run store holds of the case's simulator stack (`store_dir`). No simulator runs. Each run is read again at the keys from its stored summary files, so a build may take keys the producing workflow never asked for. The stack is named by the `[simulator]` section alone: the simulator, the version its program reports where the members ran, its options without the program and without options that never change a run (`keep_files`, `timeout_s`, ...), and the deck template's folder by content. The version is the one where the case's members run, so the build's case keeps the `[execution]` the runs were made with (an executor that runs members on other machines asks them). Runs are taken in the order of their input digests; the held-out and training members are chosen among them by the seed, as with `run`. A build is named by the runs the store holds, not by its folder, so once the store has grown a new build goes in another `output_dir`. For a history-matching case without `[[parameterizations]]` (the store keeps the simulator's inputs, which are then the state), without fields and without a coarse stack. Runs a history match already kept enter a store with `apex runstore import RUN_DIR --store DIR`: only the members that finished (no failure marker, a log that ends normally, the case's keys and the schedule's last report date read), each with its attempts, under the program version the run recorded; a live run, a run whose input files changed since, and a run with model error are refused (files the deck includes are not recorded by a run, so a change to them is not seen: keep them as the run had them).
- `snapshots`: runs chosen by id from a build's `snapshots.npz`. No simulator runs. See [Several models from the same runs](#several-models-from-the-same-runs).

### Several models from the same runs

To compare surrogates, fit them on the same runs and gate them on the same held-out runs. Make the runs once, then build each model from them:

1. Write a build whose `[design]` gives every run you need, and make them with `uv run apex surrogate build BANK.toml --runs-only`. It writes `snapshots.npz` and stops; no model is fitted. (The same command without `--runs-only` fits one on these runs.)
2. Name the runs each model takes in a JSON file, by their ids in `snapshots.npz` (its array `run_ids`):

   ```json
   {"training": [12, 13, 14, 15], "held_out": [0, 1]}
   ```

3. Give each model's build the plan `snapshots`:

   ```toml
   [design]
   plan = "snapshots"
   snapshots_file = "runs/bank/snapshots.npz"
   runs_file = "split.json"
   training = 4
   held_out = 2
   ```

- Exactly the runs named are used, in that order. A run that is missing, failed or named twice is refused and named, and so is a held-out run whose inputs equal a training run's.
- The case may ask for fewer keys, fields or field times than the file holds, but for none it lacks. Its simulator, options and deck must be those of the runs. The simulator's version is not compared, nor are the options, the deck and the case of a file that does not record their digests: check these yourself.
- `calibration` names calibration runs, for a plugin that takes them (the file's own, or any of its runs). Without it there are none. `coarse_only` names runs on the coarse stack only, by position, since the file keeps them without ids; give their number as `coarse_only` in `[design]` too.
- `[[parameterizations]]` are allowed: the file holds what the simulator received. For an optimization with them, keep the `design.npz` of the build that made the runs beside the file. It holds the controls, whose range the model's checks need. Name that build's file, not one of a build that itself took its runs from a file.
- The build is identified by the file's content and the ids, so moving the files does not change it. For a plugin that takes the cell graph, building again after the graph beside the file changed fits the model again. A resume reads the file again, so keep it as long as you may resume.
- With `--max-runs`, continue with `--resume DIR --runs-only`. A resume without `--runs-only`, or by the job service, fits a model once the runs are made.
- `--runs-only` also records the simulator's cell graph when its case-state reader gives one, for surrogates on unstructured grids. An executor that reads the members' results on other hosts records none, and warns.
- Not for plugins that learn from the simulator's gradients, nor with `--runs-only` for a plan that chooses its runs by fitting the surrogate.

### Versions updated from new runs

A model registry keeps a surrogate's versions under `<registry>/<name>/versions/v<n>/`, each a complete build that is never changed in place; `registry.json` names the current one. `apex surrogate register BUILD_DIR NAME --root REGISTRY` takes a finished build that passed its gate in as version 1. `apex surrogate update NAME --root REGISTRY --store STORE` builds the next version from every run of the model's stack in the store (plan `store`), with the first version's share of held-out runs, once at least `--min-new-runs` (20) new runs reached the store (`--force` builds anyway); it runs no simulator. Every run keeps its role from version to version: what a promoted version trained on is never held out later. Only the new runs are divided, and runs that reach the store while an update is building wait for the next one. The new version is promoted only if it passes its gate; one that fails is kept, marked failed, and the current version stays. Each version's `lineage.json` records its parent, its runs and their roles, and the current version's error on the new runs. `apex surrogate versions NAME --root REGISTRY` lists them.

A history match keeps its runs and updates models through `[collect]`:

```toml
[collect]
store = "/path/to/store"        # every successful deck run kept here
registry = "/path/to/registry"
models = ["my_model"]           # updated when the run ends
update = "auto"                 # or "off"
min_new_runs = 20
```

`[collect]` changes none of the run's results; its `store` and `registry` count in the run's identity by their paths, not their contents, so a run that collects elsewhere is a run of its own. The simulator's files must come back to the machine running the history match.

  ```toml
  [surrogate]
  name = "from_run"
  model = "PLUGIN"
  options = {}
  seed = 7

  [case]
  config_file = "CASE.toml"
  outputs = "observations"

  [design]
  plan = "run"
  run_dir = "runs/my_gies_run"
  iterations = "all"        # the default: every iteration's forecasts
  training = 80
  held_out = 20

  [gate]
  sigma_ratio = 0.5
  ```

With `[[parameterizations]]` the design is drawn in state space; the surrogate's inputs are the properties the simulator reads.

For an optimization's case the design is over its controls: `lhs` (the controls' bounds, or `[design.box]`) and `file` (an ensemble of controls) apply, `prior` and `run` do not. With `[model] realizations_file` (robust optimization), design member `m` is given realization `m mod n`, so the surrogate learns the realizations too.

Design plans are plugins of the registry `surrogate_designs` (entry-point group `apex.surrogate_designs`). The four above are core's own. Packages may add adaptive plans, which choose training runs from a fitted surrogate; such a plan takes its settings from `[design] options`.

An adaptive build runs in rounds:
1. The held-out runs and the plan's initial training runs are drawn from the prior. The held-out runs are drawn first and fixed by the seed, so the gate stays an unbiased test.
2. A pool of candidate prior draws is drawn.
3. The build runs the members, fits the surrogate on the training runs so far, and runs the batch of candidates the plan chooses. This repeats until `training` runs are made.
4. The build then fits and gates the model as any other.

The batches chosen are recorded, so an interrupted build resumes to the same choices and byte-identical model files. Because the surrogate chose the runs, an adaptive build's runs depend on its plugin and options. Changing them is refused in the same build directory, where a core plan would refit on the runs already made.

## Extra calibration runs

A surrogate that declares `uses_calibration_runs` (one with a spread to calibrate: a Laplace posterior, `uncertainty = "laplace"`, or a deep ensemble) gets extra full runs for its spread. They are used only to fit the spread's calibration (a Laplace spread's two scales, an ensemble's factor per datatype): never trained on, never used for early stopping, never gated on. Calibrating on the validation runs instead reuses runs that also chose the training's stopping: for a Laplace spread that made it about 20 % too narrow on new runs; for an ensemble's factors no bias was measured, and the runs only remove the reuse (users who do not want their cost set `calibration = 0`).

- **Default:** when `[design]` does not set `calibration`, the build adds them itself: **30 runs for a case of up to 20,000 grid cells, 20 for a larger one**. The cells are the deck's `DIMENS`/`SPECGRID` (every cell, active or not); without a readable grid, the largest state variable's size counts.
- **Told before it runs:** `apex validate` (and the REST plan, so the web UI and the assistant) counts them among the simulator runs and states the line `N extra calibration runs for the surrogate's spread (<rule>); set [design] calibration = K to change, 0 to calibrate on the validation runs instead`. The build's log says it again at the start (event `surrogate_calibration_runs`). Approval thresholds and quotas count them.
- **To change the count:** `[design] calibration = K`. `calibration = 0` adds none: the spread is then calibrated on the validation runs, with a warning (`laplace_calibration_on_validation` for a Laplace spread, `spread_calibration_on_validation` for an ensemble's).
- **Where they come from:** drawn after every other run (held-out, training, coarse-only), from the same plan, so the other runs are those of the build without them. With plans `file` and `run` they are further columns of the ensemble (with `run` at no cost, and the plan's line says so); the automatic count is capped at the columns left after the other runs (the plan says so), and a given count beyond them is refused. They run on the fine stack only.
- **Adaptive plans** take none yet: the automatic count is 0 there, the plan says so, and the spread is calibrated on the validation runs with the warning. An explicit `calibration = K > 0` with an adaptive plan is refused, as is one for a surrogate that does not declare `uses_calibration_runs`.
- **Kept:** the snapshots hold them apart (`calibration_inputs`, `calibration_outputs`, `calibration_ids`), and refits keep them. A failed calibration run is reported apart (`calibration_failed`). If fewer than `min_success_fraction` of them succeed, the build is not lost (the design keeps their ids, the summary reports `calibration_runs = 0` and `calibration_fallback`): the spread is calibrated on the validation runs instead, with a warning (`surrogate_calibration_runs_failed`). The build's summary reports `calibration_runs`.
- **Asked at validation:** whether a surrogate wants them is asked of the plugin, so `apex validate` creates it: a plugin refusing its options fails there, before any run, not only in the build.
- **Unchanged:** builds of surrogates that do not declare it draw none, and their configurations, fingerprints and files are those of before. The calibration runs are never part of a build's fingerprint (they change no other run), so models built before reload and predict unchanged, and a complete build is found without its plugin.
- **In an existing build folder:** turning the option on adds the calibration runs there, reusing the runs already made, and refits; `calibration = 0` drops them. A surrogate build made before calibration runs existed (a Laplace one, and since the ensembles' extension a deep ensemble's) gets them on its next build and refits, as its plan and a resume's charge count them. With a drawn plan (`prior`, `lhs`) members are reused by their ids, so changing the count once calibration runs were made there is refused (keep the count, give 0, or build in another folder), though returning to the count they were made with (after 0) reuses them; if too many fail, the summary's `calibration_fallback` says the spread fell back to the validation runs; with `file` and `run` an id is its ensemble's column, and the count may change.

## Runs with their gradients

A surrogate that declares `uses_gradients` learns from each run's derivatives as well as its values (gradient-enhanced models). Its build runs every member, held-out ones included, with the simulator's sensitivities (`run_with_sensitivities`, the capability the adjoint update uses), and the snapshot set keeps them as `gradients`, `(n_keys, n_inputs, n_runs)`: each run's derivatives of its values at the keys with respect to its inputs, in the inputs' layout order.

- **Which simulators:** only those with sensitivities. Today that is the analytic `linear` model (its exact Jacobian), not OPM Flow or Eclipse; such a surrogate is validated on analytic cases.
- **Refused, with the reason:** a simulator without sensitivities, `[[parameterizations]]` (the derivatives would be with respect to the state, not the surrogate's inputs), state fields (`[case] fields`), a `[coarse]` stack, a plan other than `prior`, `lhs` and `file`, a surrogate that also calibrates its spread on calibration runs (`uses_calibration_runs`: those runs would pay for unused sensitivities), and gradients of more than 50 million numbers (`n_keys × n_inputs ×` the training and held-out runs: 400 MB in `snapshots.npz`; the build holds a few copies while assembling them). A history-matching run refuses `on_check_failure = "refit"` with such a surrogate: its checks are plain simulator runs, without the gradients a refit would need.
- **In the files:** the gradients are part of `snapshots.npz` and of its digest; a build with them has the part `gradients` in its fingerprint. So a build folder made without them is not resumed with them, and one made with them is not refitted by a surrogate without the capability (though its runs hold the plain values): compare such surrogates in two folders. A complete build is found again without its plugin, as any.
- **Unchanged:** builds of surrogates that do not declare it, their snapshot files, digests and fingerprints.

## A coarse stack

Some surrogates correct a coarse simulation of each member instead of predicting from the inputs alone. Their builds name a coarse stack in `[coarse]`:

```toml
[surrogate]
name = "corrected"
model = "PLUGIN"
options = {}
seed = 7

[case]
config_file = "CASE.toml"
outputs = "observations"

[design]
plan = "prior"
training = 80
held_out = 20

[gate]
sigma_ratio = 0.5

[coarse]
options = { deck_template_file = "coarse/deck.mako" }   # merged over the case's simulator options

[[coarse.parameterizations]]
name = "block_average"
options = { dims = [50, 50, 1], factors = [2, 2, 1], means = { poro = "arithmetic", permx = "arithmetic" } }
```

- **The coarse stack** is the case's, with `simulator` (default: the case's) and `options` merged over the case's simulator options. Its `parameterizations` are applied after the case's.
- **`block_average`** averages fields over blocks of `factors` cells onto the coarser grid. Each variable takes its own mean:
  - `arithmetic` for porosity, and for ln k, which gives k's geometric mean;
  - `geometric` or `harmonic` for positive variables.
- **Every design run** also runs on the coarse stack, in the build's `coarse/` folder, so a build makes twice the simulator runs. The snapshots keep both stacks' outputs.
- **Coarse-only members:** `[design] coarse_only = N` adds N members run on the coarse stack only, for surrogates that learn from many cheap coarse runs and fewer fine ones (pretrained on the coarse runs, then fine-tuned on the fine ones):
  - they are drawn from the same plan after the held-out and training runs, so those stay the same for a given seed; with plan `file`, they are the next columns of the ensemble, which must have enough;
  - they run in `coarse/` after the paired coarse runs; `apex validate` counts them among the simulator runs, the build's summary reports `coarse_only_runs`, and a resumed build reuses those already made;
  - the snapshots keep their inputs and coarse outputs apart (`coarse_only_inputs`, `coarse_only_outputs`) and the plugin's fit receives them; they are never gated;
  - a failed one is reported apart, as the summary's `coarse_only_failed` (`failed` lists the runs the fit and the gate lost), and `min_success_fraction` applies to them on their own;
  - `coarse_only` needs `[coarse]` and a surrogate that trains on coarse runs, and is refused with plan `run`; with N > 0 it joins the build's fingerprint, so changing it is refused in the same build directory.
- **Surrogates that train on coarse runs** declare the capability `trains_on_coarse`. They take a `[coarse]` stack (and need one) without correcting a coarse forecast: they learn from the coarse runs in training only, so history matching runs no coarse stack for them, a `[policy]` judges none of that stack's files in a run, and `on_check_failure = "refit"` is refused for them.
- **The gate** judges the corrected prediction. The validated domain bounds the coarse forecast's coordinates as well as the inputs'.
- **The model's manifest names its coarse stack,** with its file options relative to the model's folder. History matching, optimization and `apex surrogate check` rebuild the stack from there over the case, and refuse it if it is not the stack the model was built with.
- **In history matching,** each surrogate forecast first runs every member on the coarse stack, with the run's own executor (pools, licences, retries and `keep_simulations` apply), in `simulations/coarse_<iteration>/`; then the domain check and the corrected prediction follow. A member whose coarse run fails is a failed member, counted against `min_success_fraction`.
- **Counting:** `apex validate` counts one coarse run per surrogate evaluation among the simulator runs; the run's summary reports `coarse_runs`; the timing reports the coarse runs apart (`coarse`) and adds their cost to each corrected prediction's.
- **A refit** pairs the checked runs with their coarse runs, made once.
- **`apex surrogate check`** runs each member on both stacks, in the check's folder and `coarse/` in it, and gates the corrected prediction.
- **Not yet supported:** a coarse stack with an adaptive or `run` design; reusing a forecast's coarse runs after a resume (they are made again, with the same results).
- **Optimizations** take a coarse stack too: see [A coarse stack in an optimization](#a-coarse-stack-in-an-optimization).

## Early-start surrogates

Some surrogates continue a member's own run instead of replacing it: each member is simulated up to a report date, and the model predicts the later report dates from the member's data up to that date.

- **Running to a date:** a member can carry a stop date (`MemberInput.stop_at`, an ISO report date). `opm_flow` and `eclipse` honour it by cutting the rendered deck after that report date (a `DATES` record, or a `TSTEP` step reaching it) and closing it with `END`. The `SCHEDULE` section's includes are first written into the deck in place of their `INCLUDE` records, so a schedule kept in include files is cut too. The date must be a report date of the deck's schedule, in whole days. Includes named by a relative path or a `PATHS` alias are left as they are, and when they hold report dates before the date the deck is refused, as is one that skips or restarts before it; a schedule include that is not UTF-8 text is left as it is, and refused by name if it holds report dates. Executors refuse a stop date for a simulator that cannot honour it, so no run silently goes to the end of its schedule.
- **The protocol:** such a model is a `core.surrogates.EarlyStartSurrogate`. It names the keys it reads up to its date (`early_keys()`), places a member's early data in the validated domain (`early_coordinates`), and predicts from them (`predict_from_early`); it returns the early keys unchanged.
- **The domain** bounds the early data rather than the inputs, so a member whose early behaviour lies outside the training runs' is refused.
- **The gate** uses the held-out runs' own values up to the date as their early data, so it judges exactly what a member would get, with no extra run. It scores only the keys after the date.
- **In history matching,** each surrogate forecast first runs every member up to the model's date, with the run's own simulator and executor, in `simulations/early_<iteration>/`, asked only for the model's early keys:
  - then the domain check and the prediction follow; a member whose early run fails is a failed member, and one outside the domain runs whole;
  - the checks, and the posterior's comparison in the summary, gate only the keys after the date; data transforms make keys of their own, which are gated whole (the run logs `surrogate_early_transformed`);
  - `apex validate` counts one early run per surrogate evaluation among the simulator runs (members outside the domain, or whose early run fails, make one more each), the run's summary reports `early_runs`, and the timing reports them apart (`early`);
  - the run's simulator must stop at report dates (`opm_flow`, `eclipse`; not with model error or geophysics), its executor must carry the stop date to it (executors that rebuild members on other hosts do not), the date must be a report date of the deck, and some history-matching or cross-validation observation must lie after it; otherwise the run is refused.
- **Predictions** take early-start surrogates too. Optimizations refuse them, since their controls change the whole schedule.

## State fields

A field surrogate, one that predicts state fields as well as data, is built on snapshots of those fields. The build's `[case]` names them:

```toml
[surrogate]
name = "field_surrogate"
model = "PLUGIN"                 # a plugin that predicts fields
options = {}
seed = 7

[case]
config_file = "case.toml"
outputs = "observations"
fields = ["PRESSURE", "SWAT"]               # restart arrays
field_times = ["2025-01-01", "2026-01-01"]  # ISO dates

[design]
plan = "prior"
training = 80
held_out = 20

[gate]
sigma_ratio = 0.5
```

- **Deck simulators** (`opm_flow`, `eclipse`): every run reads the fields from its restart files at those dates, on the deck's whole grid (`DIMENS` or `SPECGRID`) in Eclipse order, with inactive cells 0. The deck must write a restart at each date with those arrays (`RPTRST`).
- **Other simulators** with a case-state reader read the fields through it; a simulator that states what its input writes checks it before any run. Any other simulator must answer the field keys itself; give `field_cells`.
- **Unstructured meshes.** A reader whose mesh is not a structured grid gives the fields over its cells in its own order, never mapped onto a grid. Only a plugin that declares it takes such fields (`unstructured_fields`); a plugin that needs a grid is refused before any run, with the reason.
- **The cells' faces.** A case-state reader may also give the faces between its cells (`connectivity`: each pair of cells sharing a face, with the face's area and the distance between the cells' centres; the deck simulators' reader gives the grid's faces between active cells, without non-neighbour connections). A surrogate that takes them gets the first run's, recorded in the build's `fields_connectivity.npz`.
- **Times in seconds.** `field_times` may instead be numbers: seconds since the run's start, for a simulator whose run has no calendar (`field_times = [86400, 2592000]`). A state matches when its time equals the number to the millisecond, the later of two. A list is all dates or all seconds, never a mix. A number's label in the snapshots is its text as given. Eight digits that are also a date (`20200101`) are refused: write `2020-01-01`, or `20200101.0` for seconds. Seconds are never taken as the keys' times: they do not extend the times a surrogate is validated at. With a deck simulator, seconds skip the restart check before the run (that check is by date).
- **Regions.** A simulator whose cases have several regions reads the fields of one: `field_region = "NAME"`. All the fields of a build come from that region's mesh (one cell count, one set of keys); a build per region reads two. A simulator of one region refuses `field_region` before any run.
- **The state files' size.** `apex validate` states about how much the runs' state files add, per run and over the plan's runs: cells × fields × field times × the bytes the simulator's format takes per value (4 for a deck's restarts, over its active cells where the template's `ACTNUM` tells them; a simulator that states what its input writes gives its own, else 8). It is an estimate of the fields read: a simulator may write more arrays or times than are read (a deck's restarts hold every array it writes at every report step), and compression may shrink them. The web UI's editor shows it with the plan. The files stay in the runs' folders unless the simulator's options or `[output] keep_simulations` prune them.
- **The snapshots** keep the fields beside the data (`snapshots.npz`), covered by its digest; the fields join the build's fingerprint.
- **The gate** judges each predicted field by one pooled relative RMS error over its cells, dates and held-out runs: the RMS error over the RMS change from the first date for a pressure, over the field's range for other fields. Cells that are 0 throughout (inactive) are left out. The tolerance is `[gate] relative`'s for the field's kind (0.05 for pressures and saturations). `apex surrogate check` runs and gates the fields too.
- **The deck's restarts** are checked before any run, as far as its text tells: a field date with no restart is refused.
- **Refused:** a plugin that predicts no fields; fields with a `[coarse]` stack, an adaptive plan or plan `run`; a case with `[geophysics]`.
- **History matching** can match logs and maps computed from these fields ([Logs and maps as data](field_responses.md)). A build with `outputs = "observations"` then saves the fields they need itself. The gate marks a field saved only for them as not required: the logs and maps must pass instead. Other field observations are refused with a surrogate.
- **Seismic, gravity and displacement data** (`[geophysics]`) can be computed from the predicted fields too: the case with `[geophysics]` names a field surrogate built on the same case without it. The build keeps what its deck runs share, the grid, units, static arrays and initial state, in the model's *reference pack* (`<name>.reference_pack.npz` beside the model; copy all the model's files together). `[case] reference_pack = true` refuses a build whose runs cannot give one, saying why; `false` leaves it out; unset, it is kept when the runs give it. The model must predict what the data read at every survey date in `field_times`: the pressure and the saturations; each phase's density too (`WAT_DEN`, `OIL_DEN`, `GAS_DEN`) for a petro-elastic model that reads them (`soft_sand`), and `TEMP` in a thermal run; for gravity the densities and the pore volume `RPORV`; for displacement from pore volumes, `RPORV`. The same holds at the baseline, unless that is the run's start and its state is the same in every run.
- **Static arrays that differ between members**, such as an estimated porosity, are not in the pack. Say which variable the deck takes each from, unchanged:

  ```toml
  [geophysics]
  static_from_state = { PORO = "poro" }   # INIT array = state variable, or a parameterization's property
  ```

  The run is refused, naming the array, until every static array the data read is in the pack or listed here.

- **Every uncertain variable must have been varied in the build.** A run whose deck reads a state variable the surrogate was not trained on is refused: the predicted fields and the pack would be the same for every value of it. A variable that had one value in every run of the build may have that same value here. A run whose prior varies it is refused at the start, and by `apex validate` when the prior is quick to draw. A member with another value is never forecast from the predicted fields: the run stops, or with `outside = "simulator"` the simulator runs the member if it lies outside the domain. `apex validate` names such variables. A run that does not give its deck a variable the build had is refused too, before any run: its deck may have another value; add the variable to the state, with the build's value if it had only one (the message states it; a `file` prior whose members are all equal gives it), or build the surrogate again without it. A variable with several values counts as varied if any of them was: vary every value the run estimates.
- **Saturations out of range.** A simulator's saturations lie within 0 to 1 but for its solver's round-off; a surrogate's need not. Within 0.03 they are clipped and scaled to add up to 1, as a simulator run's are. Beyond it the run stops, naming the member, the date and the cell. Some models can hold their fields within limits themselves: the stop's message then gives the option to set. Build the model again under a new name from the runs it has, without a simulator run (plan `snapshots` with a `runs_file`: [Several models from the same runs](#several-models-from-the-same-runs)), and start a new run with it. The message says so only when the limits would let the predicted saturations pass.
  - The limits are off unless you set them: clipping hides the model's error.
  - With limits on, `summary.json` states under `surrogate.field_corrections`, for each field, how many member forecasts were made and corrected (members dropped later included), how many values in all (over cells and dates), and the largest change. The event `surrogate_field_corrections` gives them member by member. A value moved by at most 0.000001 is not counted. If the counts are large, the model is too far off for these data.
  - A model may tell more about the same predictions, under names of its own, which its page explains; for example, how many values had an input outside the training runs' range. Each name in `counts` has the total (`values`), the member forecasts with any (`members`), and the member forecasts it covers (`member_forecasts`: fewer than the field's when part of the run did not tell it). `extremes` has the largest value of each name over the forecasts that told it; it does not say how many did, so after resuming a run begun without them it covers only the later part.
  - The model is asked once more, in the run's own process, for what its limits changed; no result changes. This pass is serial, whatever the executor, and may take longer than a parallel forecast: the event's `seconds` gives its time.
  - `surrogate.field_corrections_uncounted`, when present, is the number of member forecasts that the totals of at least one field leave out: a report failed (the run warns and goes on), or part of the run was made by an older version of APEX.
  - The limits do not cure saturations whose sum is more than 0.03 off 1, above or below: the run still stops for those.
- **How good these data are** is told by the run's checks against the simulator only; the build gates the fields, not the data computed from them. With `check_every = 3` a run of one or two updates has no check, and `check_every = 0` turns them off; `apex validate` warns when no check will compare them. Set `check_every = 1` for such runs.

## Responses for the fit only

`[case] fit_only = { vectors = [...], times = [...] }` lists summary vectors every run also returns for the plugin's fit to read, for example a field's average pressure `FPR`, without making them outputs: the surrogate does not predict them, the gate does not check them, and a history-matching case does not need them observed. They are stored with the build's runs. A plugin that does not read them ignores them. An optimization that refits asks the simulator for them too, at every run of its own (its schedule's and its checks'), and keeps them in its journal apart from the objective's responses; a refit then gives its plugin the build's and the journal's together. A history match's checks that may refit run them as well. Rows journaled without them (by an older version) leave them out of that refit, all or none, and the run says so. A fitted model may hand what it estimated from them, or any other option it fitted, to its refits in history matching and optimization through `refit_options()` (`RefitOptions`): only options that name no file, code, program, arguments, host or mapping are accepted.

## Capabilities

Each surrogate plugin declares what it takes and gives: its inputs (the member's `state`, the wells' `controls`, the member's own `early_responses`, a `coarse_responses` forecast), its outputs (`responses` at data keys, state `fields`), and whether it extrapolates in time, gives an uncertainty (`predict_std`) or supplies gradients. `apex plugins` prints them under each surrogate plugin, with the workflows it serves (`--json`: `capabilities` and `serves`). Each workflow refuses a model that lacks what it needs, naming the plugin, the capability and what to use instead: a history match refuses a model that does not take the member's state (the state is what it updates); a prediction refuses a model that needs a coarse forecast (its coarse stack would have to run to the horizon), and a prediction with a control scenario (`[controls]`) also a model that does not take the wells' controls (it would forecast as if the controls were its build's; listed as the use `prediction_scenarios`); and an optimization refuses a model that does not take the wells' controls (the controls are what it changes) or one that needs each member's early responses. A build over an optimization's controls whose outputs are the objective's responses is for that optimization, so a plugin, with its options, that does not take controls is refused there before any run; other builds are not refused by these rules, since a model built on a history-matching case, or on an optimization's listed series, may serve predictions. A plugin written before declarations gets capabilities derived from its methods (the state and the controls).

## The gate

- With `outputs = "observations"`, per datatype the RMS over the held-out runs and keys of `(surrogate − simulator) / σ` must be at most `sigma_ratio` (0.5 by default), σ being the observation error's standard deviation. The surrogate's error must lie well inside the data noise the methods assume.
- With `outputs = "responses"` (an optimization's objective's keys), relative errors as below, and the held-out runs' objectives must keep their order: Spearman's rank correlation of the surrogate's objective against the simulator's is at least `[gate] min_rank_correlation` (0.95). With several objectives, each one's.
- With listed vectors and times, relative errors by kind of quantity: pressures against their change from the first value, rates and other quantities against their magnitude; tolerances in `[gate] relative` (`pressure`, `rate`, `plume`, `mass`, `other`; 0.05, 0.05, 0.1, 0.01, 0.05 by default) and `[gate] kinds` where a vector's mnemonic would mislead. Each run's scale is at least 0.1 % of the largest among the gated series of its vector (every well's `WOPR`). A vector that is zero in every gated run (a check of one run whose controls shut every injector, so its `FWIT` is 0 throughout) has no scale of its own: it is then judged against 0.1 % of the vector's largest magnitude over the model's training runs, so its error stays finite. A vector with a scale of its own is judged exactly as before.

A case that transforms its field data (`[[data_transforms]]`) cannot have its observations as outputs yet: list scalar vectors instead.

## Validation by folds

By default (`[design] validation = "held_out"`) the model is gated on held-out runs it never saw. With few runs, holding some out costs training data. `validation = "folds"` instead makes every design run a training run and gates the plugin's fitting procedure by K-fold cross-validation:

```toml
[design]
plan = "prior"
training = 100
validation = "folds"
folds = 5          # K (default 5; at least 2, at most the training runs)
# fold_seed = 7    # the split's seed (default: [surrogate] seed)
# fold_by = "model"  # keep all runs of a model in one fold (default: "run")
# held_out = 0     # must be 0 (or left out) with folds
```

- **The split.** The successful runs, in id order, are permuted by `numpy.random.default_rng(fold_seed)` and cut into K near-equal folds by `numpy.array_split` (the first `n mod K` folds one run larger). With plan `run`, a member's id is its column in the run, so the split of a run's members is `array_split(default_rng(fold_seed).permutation(n), K)`.
- **Runs that share a model.** When the design holds several runs of the same model (equal states, different controls), a fold of single runs predicts a run with a surrogate fitted on other runs of its model, and the gate does not show the error on models it has not seen. `fold_by = "model"` cuts the models into folds instead, each with all its runs, permuted and cut as above in the order of their first run. The folds are then near-equal in models, not in runs; the gate is still evaluated once over all runs, and `folds.json` records `fold_by` and the models in each fold beside its runs. A run's model is its inputs other than the controls, compared exactly. The controls are an optimization's own; in a history-matching case, the state variables that the surrogate names as its controls (e.g. those of `cnn_lstm`'s option `controls`). A surrogate that takes controls but does not name them (`pod_rbf`, `pod_gp`, `pce`, `gek`) cannot tell the models there: `fold_by = "model"` is refused, and a build in which runs have equal values of some input says what follows if these are runs of one model (a single variable that holds the model and its controls together cannot be told apart, and gives no such note). Each fold of models is also fitted without the calibration runs and the coarse-only runs of the models it leaves out; a fold left with no calibration runs is warned of. The default is `fold_by = "run"`, except for a surrogate that needs whole models left out; `apex validate` shows the choice for models. Leaving `fold_by` out changes nothing for existing builds; naming `"run"` gives the same folds, but may give the build another identity. A build with folds of runs, or with held-out runs, warns how many validated runs share their model with training runs (not when all runs have one model: the gate then says nothing about others); a surrogate that needs whole models left out refuses such held-out runs. What the configuration or the drawn design already rules out is refused before any simulator run, by `apex validate` where it can tell; a design refused once drawn has claimed its folder, so correct the ensemble in a build of another name.
- **Each fold.** The plugin is fitted, through its own `fit`, on the other folds' runs with a generator of the fold's own (the `k`-th child of the build's stream `folds`), and predicts the fold's runs. A model that implements `FoldAwareSurrogate` (`set_validation_fold`) is told its fold before its fit, for a plugin whose draws do not all come from its generator; the shipped model is never told.
- **The gate** is evaluated once over every run's out-of-fold prediction: the same measures and tolerances as [the gate](#the-gate), over all the runs (`gate.json`, and the model's `gate`). Each fold's own measures are recorded beside it (`folds.json`, the manifest's `validation`, the summary's `validation`, and `apex summary`'s `fold_<k>_gate_error`); the pooled gate is the verdict (a fold's own rank check is recorded only for folds of at least 3 runs).
- **The shipped model** is fitted on every run, with the build's stream `surrogate`, and its domain is every run's inputs. Since every input is in sample for it, the domain's residual bound is at least the largest out-of-fold residual (each fold's model's residual of the runs it left out), as a held-out run's residual would set it. **It is not itself gated: only its fitting procedure is.** The manifest, `folds.json`, the summary, `apex validate`'s plan and `apex surrogate build`'s output all say so.
- **Resuming.** Each fold's predictions are saved as it ends (`folds/fold_<k>.npz`), so a build stopped between folds resumes with the remaining folds only, and writes the files an uninterrupted build writes. Changing `folds`, `fold_seed` or `fold_by` refits on the runs made (they change no run); changing `validation` or `held_out` is another build.
- **Checks and runs.** `apex surrogate check` gates such a model on new runs as any other. In a history match, a refit after a failed check has no held-out runs of the build to keep: it trains on every build run and the checked runs it does not hold out, and is gated on those it holds out (`refit_held_out`), so it needs at least two checked runs.
- **Refused:** `held_out > 0`, `folds` greater than `training`, fewer successful runs than folds, `folds`, `fold_seed` or `fold_by` without `validation = "folds"`, `fold_by = "model"` for a surrogate of the controls alone or with fewer models than folds, and plans other than `prior`, `lhs`, `file` and `run` (an adaptive plan chooses its runs with held-out runs of its own).

## Resuming and refitting

Each finished run is saved at once. Running the same configuration again (or `uv run apex surrogate build --resume runs/NAME`) runs only the missing members, and the model files it writes are identical, byte for byte, to an uninterrupted build's. `--max-runs N` runs at most N full runs now. A configuration whose plugin, options or gate changed is fitted again on the runs already made; one whose case, design or seed changed is refused in the same directory, naming what differs (for example `stack.simulator_version` or `design`). The exception is a larger `training` with plan `file` or `run` and nothing else changed: the columns are permuted once by the seed (held-out runs first, then training, then calibration), so the held-out runs stay, every training run made stays a training run, and the old calibration runs fall into the new training or calibration runs (by column); the design is drawn again, checked to keep them, and only the new members run. A smaller count, or one with coarse-only runs, is still another build.

A build on a case with `[model_error]` simulates the deck alone: the model error and its parameters are left out of the runs and of the surrogate's inputs, so the surrogate stands for the deck, and a run may add the model error back on it ([Model error on a surrogate](mec.md#model-error-on-a-surrogate)). The model's provenance records it (`model_error_left_out`), and so does the build's fingerprint, so such a build never resumes a build of the same case without `[model_error]`, or the reverse. A build refuses stacks whose coupling reads each step's restart files.

## Builds and checks as jobs

The job service runs builds and checks in the background, as it runs history matches and optimizations:

```bash
uv run apex submit build.toml                 # a build: recognised by its [surrogate] and [design] tables
uv run apex submit build.toml --max-steps 20  # at most 20 member runs now; the rest later
uv run apex submit --resume runs/NAME         # continue a stopped build
uv run apex jobs list
uv run apex jobs stop JOB                     # a build stops between waves of member runs
```

- **Approval.** A build is gated by its simulator runs (training and held-out runs, twice with a coarse stack), a check by its `runs`, as any submission is: above the service's limits it needs approval or a budget grant. An approval is for the build's content (its configuration and its case's, with the files they name), whatever its folder: an edited build needs a new one.
- **Where it goes.** `apex submit` places a build beside its file (`runs/<name>`), as `apex surrogate build` does. Submitted through the client, the REST API (`POST /v1/surrogates`, `POST /v1/surrogates:check`) or the tools (`submit_surrogate`, `surrogate_summary`) without an `output_dir`, it goes to `<root>/surrogates/<name>/<id>`, named by its content: submitting the same build again finds it there instead of running it again. A web-UI user's build goes to their own folder.
- **Stopping.** A stopped build ends after its current wave of member runs: four times the executor's parallel width, capped by the simulator's (an Eclipse licence count). An executor that does not say its width runs the design in one batch, which a stop cannot interrupt. Every finished member is kept, and resuming (`uv run apex submit --resume BUILD_DIR`, or the job's resume) writes the same model files as an uninterrupted build, on the same code. A stopped check is submitted again. `uv run apex stop BUILD_DIR` stops a build running as a job; a build run by `apex surrogate build` stops with Ctrl-C and resumes the same way.
- **Checks** write their verdict beside the model, and a model's last verdict decides whether runs may use it: a web-UI user checks only models of their own folder, and under a `[policy]` the verdicts' folder must lie in the output roots. A check runs against a history-matching or optimization configuration, or a run.
- **Pinned code.** A job pinned to a commit whose worker cannot run surrogate jobs is refused when it is submitted.
- **Under a `[policy]`** a build is judged with its case's configuration, which it runs, and a model file with what its manifest names (its plugin's file options and its snapshot file).
- **In the web UI** the Surrogates page lists your builds and checks; a build's page shows its runs, its gate on the held-out runs datatype by datatype, its fit and prediction times, and a form that checks the model on new runs of a case. Submit a build from the Editor.
- **The monitor and report agents** can read a build (`apex agent monitor`, `apex agent report`). Their rules say whether the gate failed or the latest check failed (then runs refuse the model), whether more than `[agents.monitor] surrogate_max_failed_share` (5 %) of the design's runs failed, whether a prediction is less than `surrogate_min_speedup` (10) times faster than the median full run, and how many runs a stopped build has pending. They advise only: neither stops a build.

## The build's directory

```text
runs/<name>/
  config.json, state.json, provenance.json, events.jsonl, run.lock
  design.npz          the design: member ids and inputs of the held-out and training runs
  members/            one file per finished full run
  snapshots.jsonl     each finished run's outcome (failed runs are recorded with their message)
  snapshots.npz       the snapshots the model was fitted and gated on
  simulations/        work directories ([output] keep_simulations: "failed" by default)
  model/surrogate.json, model/surrogate.npz   the model: a JSON manifest and plain arrays
  model/surrogate.cost.json   the full runs' times (mean, median, total), for the runs that use it
  gate.json, summary.json
  folds/, folds.json  validation by folds only: each fold's predictions, and the folds' record
  checks/<id>/        the checks of the model
```

A model's files execute no code when they are read: the manifest is JSON and the arrays are numbers. Its identity is the SHA-256 of both; any changed byte gives another identity. The plugin's options that name files (`*_file`, `*_dir`, `*_path`) are written in the manifest relative to the model's folder, so a build and its input files moved together keep the model's identity, and a refit in history matching finds the files there. The cost file is not part of the identity, since run times differ between builds that give identical models. It names the model it belongs to, and a run passes over another model's file. Copy it with the model so that runs with the model can compare their times with the full runs. A build whose members run whole on other hosts gets their results back untimed, so it writes no cost file and logs `surrogate_untimed`.

## History matching with a surrogate

A `[surrogate]` section in a history-matching configuration makes every forecast the method asks for with a built model, on this machine; the configured `[simulator]` and `[execution]` run only the checks, the fallbacks and the final forecast of the posterior. The method, its strategy, localization and damping are unchanged: the surrogate stands in for the simulator stack only.

```toml
[surrogate]
model_file = "runs/box_surrogate/model/surrogate.json"
check_every = 3            # iterations 3, 6, 9, ... are also checked by the simulator (0: none)
check_members = 10         # members checked then (or "all"), drawn from the stream "surrogate"
on_check_failure = "stop"  # "stop" | "refit" | "simulator"
outside = "stop"           # members outside the model's domain: "stop" | "simulator" | "surrogate"
max_refits = 2
# refit_held_out = 0.5     # a refit's share of the checked runs held out for its gate
# variance_in_errors = false   # ES-MDA, ES: add the model's predictive variance to C_d
# sigma_ratio = 0.3        # the checks' tolerance: may only tighten the model's gate
# workers = 4              # local processes for the surrogate's forecasts (none: in this process)
# max_evaluations = 50000  # the run's bound on surrogate evaluations
```

1. Validate the run: `uv run apex validate CASE.toml`. The plan counts the surrogate's evaluations apart from the simulator's runs (the checks, the posterior's forecast, and every forecast where the simulator may take over); only the simulator's runs count towards approval. The run is refused when:
   - the model did not pass its gate, or its last check failed;
   - its plugin does not take the member's state ([Capabilities](#capabilities));
   - it was built for another simulator stack or case;
   - the run observes a key (in any role: history matching, cross validation, test) the model was not gated on;
   - the case has `[model_error]` and the surrogate gives no block states, or its model-error model cannot read them, or `on_check_failure = "refit"` (see [Model error on a surrogate](mec.md#model-error-on-a-surrogate));
   - the case has fidelity levels, the adjoint update (`sensitivities`), an executor running members on other hosts (remote mode; use the executor's other mode), or `[[data_transforms]]` on field data (or any, with `refit` or `variance_in_errors`);
   - `on_check_failure = "refit"` with a model fitted on state fields whose plugin cannot be fitted without them (it does not declare `refits_without_fields`): a run's checks save no fields;
   - the plan would exceed `max_evaluations`;
   - `sigma_ratio` would loosen the model's gate;
   - `variance_in_errors` names a model without a predictive variance, or an iterative method (GIES, LM-EnRML, GN-EnRML, CHOP draw their perturbations once and judge trials on the observation errors alone). With ES-MDA and ES, the members' mean predictive variance per datum is added to the observation errors of each step, in its perturbations and gain; the variance is that step's, and diagonal.
2. Run it as any run: `uv run apex run CASE.toml`.
3. Read `summary.json`'s `surrogate` section, or `uv run apex summary runs/NAME`.

What happens during the run:

- **Every decision is made on the surrogate's forecasts:** the acceptance of trials and their damping, the stopping criteria and, with `[validation]`, the cross-validation rule and its choice of the minimum-CV iterate. The update uses the surrogate's forecast of every member, so that the members' errors stay alike.
- **Every variable the run estimates must have been varied in the build.** A surrogate gives the same forecast for every value of a variable it was not trained on, so the data would change that variable by chance only. `apex validate` and the run refuse it, naming the variable, whatever `outside` says. They judge what the deck reads, after any `[[parameterizations]]`; the parameters of `[model_error]` are left out, and so are petro-elastic ones when no `[geophysics]` datum is observed.
  - *A variable that had one value in every run of the build* was not learnt either: it is refused when this run's prior varies it. (A variable of several values counts as varied if the build varied any of them: a layer the build kept fixed is not noticed.) One value here too is accepted; if it is another value than the build's, `apex validate` warns that the forecasts are those of the build's value.
  - *When this is judged:* at the run's start, on the ensemble it draws, before its first forecast; a refused start leaves the run's folder without results, and the corrected configuration can use it. `apex validate` says it earlier when the prior is quick to draw (generators `file`, `gaussian` and `gaussian_field`, up to 3,000 values per variable and a million in all); otherwise it warns that the start will tell.
  - *What to do:* build the surrogate again on a case that varies the variable; or run without `[surrogate]`; or do not estimate it. For a variable the build never had, that means taking it out of `[[state.variables]]`. For one the build held at one value, keep it and give every member that value, which the message states (a `file` prior whose members are all equal; for an output of `[[parameterizations]]`, hold the state variables it is computed from): the deck template must stay the build's.
  - *A run started before this check* can still be read, and resumed if it is complete or the simulator had taken over; otherwise start it again.
  - *A model built before 2026-12-23,* or a refit copied out of a run's folder, does not record its inputs in its manifest; they are read from its reference pack or its build's `snapshots.npz`. Copy that file with the model, at the same relative place (one folder above it): without it, or beside another build's, the run is accepted with a warning.
  - *Older versions of APEX and newer models.* A history match's model built from 2026-12-23 on with an input that had one value in every run cannot be read by an older version, which stops with `constant_inputs: Extra inputs are not permitted`. The file is not damaged: use the current version (for a job pinned to an older commit, a model built by that commit). Other models are read by both.
- **Members outside the domain** stop the run with the members, the coordinates outside and by how much (`outside = "stop"`), or are run by the simulator and recorded as such (`outside = "simulator"`). They are never dropped. `outside = "surrogate"` answers them by the surrogate anyway: an explicit choice to extrapolate beyond where the model was validated, for a study that wants one source for every member (a simulator forecast beside surrogate forecasts mixes two error levels in one ensemble). Every forecast with members outside logs `surrogate_outside` (policy `surrogate`) as a warning, its `surrogate_forecast` event counts them (`extrapolated`), and `summary.json`'s `surrogate.extrapolated` gives the run's total of member forecasts outside the domain (a member counts at every forecast it is outside in: trials and repeated forecasts included). Keys or times outside the domain still stop the run. History matching and optimization (see below); predictions take `stop` or `simulator`.
- **Checks:** at the check iterations, `check_members` members are run by the simulator too and gated against the surrogate's forecasts, with observation errors (`sigma_ratio`, in the space the method sees), the history-matching data and the cross-validation data apart. A check that fails:
  - `stop` (default): the run stops before the update, at its last checkpoint, with the event `surrogate_check_failed` and the errors per datatype. Set `on_check_failure` in the run's `config.json` and resume; the message names the choices that a resume accepts (`refit` is refused, for example, with model error, data transforms or data computed from predicted fields; a method that cannot rescore its accepted iterate takes neither). A rebuilt model is another model (another identity), which a resume refuses: start a new run with it.
  - `refit`: the checked runs join the model's snapshots, the plugin is fitted again and gated on the held-out runs plus a share of the new ones, and the iteration's forecast is repeated with the refit. After `max_refits` refits a failing check stops the run.
  - `simulator`: the rest of the run uses the simulator.

  After a refit or a switch, an iterative method's accepted iterate (and its mean model) is forecast again by the new source before the trial is judged (event `surrogate_rescored`, `checkpoints/rescored_<k>.npz`). With `[validation]`, the stopping rule then starts again from that iterate: iterates scored by the old source are no longer candidates for the posterior.
- **The posterior is always the simulator's:** when the run completes, the posterior iterate (the last accepted one, or the minimum-CV iterate with `[validation]`) is forecast by the simulator. `posterior.npz`, the run's reported data mismatch and metrics of the posterior, and the forecasts predictions start from are the simulator's. `summary.json` gives both forecasts' scores (data mismatch, normalized data mismatch, and the cross-validation mismatch), their difference, and whether the difference is beyond the model's gate. Its `data_mismatch_reduction` compares the simulator's posterior with the prior's forecast, whose source `prior_source` names (`data_mismatch_reduction_basis`); `surrogate_data_mismatch_reduction` compares the surrogate's posterior with the same forecast.
- **The cost:** `summary.json`'s `surrogate.timing` compares the forecasts' times with the full model's, and `apex summary` states it in one note:
  - `surrogate` and `simulator`: the forecasts, members, wall seconds, and worker-seconds per member, over every session of the run. Worker-seconds are wall time multiplied by the members run at once, and include waiting and retries, so they overstate the time of a short forecast. `simulator` is the run's own full runs: checks, members outside the domain, the posterior's forecast, and runs after a switch.
  - `full_model`: the build's mean, median and total time per full run, from `model/surrogate.cost.json`.
  - `speedup`: the full model's mean time over the surrogate's worker-seconds per member.
  - `simulator_equivalent_worker_seconds`: what the surrogate's members would have taken as full runs, against `run_worker_seconds`. The build's total is a one-off cost beside both.

  The times are measured from the run's events and do not change its results.
- **Resume** is bit-identical to an uninterrupted run, across checks and refits. It refuses a model file whose identity differs from the one the run started with.

What the run directory adds:

```text
runs/<name>/
  checkpoints/iter_<k>.npz     forecast_source per member ("surrogate" or "simulator") and surrogate_id
  checkpoints/check_<k>.npz    a check: the checked members' simulator and surrogate forecasts, the gate
  checkpoints/rescored_<k>.npz the accepted iterate forecast again after the source changed at k
  checkpoints/full_<k>.npz     the simulator's forecast of the posterior iterate k, scored
  surrogates/refit_<k>/        a refit: its snapshot set and model
  events.jsonl                 surrogate_forecast, surrogate_check, surrogate_check_failed,
                               surrogate_refit, surrogate_switched, surrogate_rescored,
                               surrogate_outside, surrogate_posterior
```

`history.json` records each forecast's source, and `apex report --plots` marks the surrogate's steps (`S`, or `M` where some members were simulated).

## Optimization with a surrogate

1. Build a surrogate of the optimization (its configuration as `[case] config_file`, `outputs = "responses"`, `[design] plan = "lhs"`), and read its gate. Its plugin must take the wells' controls ([Capabilities](#capabilities)); one that does not is refused before any run.
2. Add a `[surrogate]` section to the optimization's configuration:

   ```toml
   [surrogate]
   model_file = "runs/opt_surrogate/model/surrogate.json"
   # check_every = 3          # also check accepted steps 3, 6, 9, ... (default 0: none,
   #                          # the run is validated at its end, below)
   # final_ensemble_check = true  # at the end, the last step's ensemble by the simulator too
   # optimum_tolerance = 0.02 # judge the final check (default: report only)
   on_check_failure = "stop"  # "stop" | "simulator"
   outside = "stop"           # controls outside the model's domain: "stop" | "simulator" | "surrogate"
   # relative = { rate = 0.02 }   # the checks' tolerances: may only tighten the model's gate
   # workers = 4              # local processes for the surrogate's evaluations
   # max_evaluations = 50000  # the run's bound on surrogate evaluations
   # simulate_every = 3       # iterations 1, 4, 7, ... wholly by the simulator (0: none)
   #                          # (with outside = "simulator")
   # refit = true             # refit after each of them, from the journal's simulator rows
   #                          # (needs 1 <= check_every <= simulate_every - 1)
   # refit_rows = "all"       # "all": the build's runs and every simulator row; "latest"
   ```

3. Validate it: `uv run apex validate OPT.toml`. The plan gives the surrogate's evaluations apart from the simulator's runs; only the simulator's runs count towards approval. The run is refused when the model's plugin does not take the controls, the model did not pass its gate or its last check failed, was built for another simulator stack, or on other inputs (controls, parameterizations, `[model]` arrays), or does not answer the objective's keys.
4. Run it: `uv run apex optimize OPT.toml`.

What happens during the run:

- **Every evaluation the optimizer asks for is the surrogate's**, journalled in `evaluations.jsonl` with `source = "surrogate"` under a key that includes the model's identity. A run without the surrogate, or with another model, never reuses them. The simulator's evaluations (`source = "simulator"`) are journalled under the plain run's keys, so within the run directory they are reused as a plain run's would be.
- **Controls outside the domain** stop the run at its last checkpoint (`outside = "stop"`), are evaluated by the simulator (`outside = "simulator"`), or, as an explicit choice to extrapolate, by the surrogate anyway (`outside = "surrogate"`): each batch is logged as a warning, the journal's rows are marked `extrapolated`, and the result's `surrogate.extrapolated_evaluations` counts them. An accepted step outside the domain is still checked (when a check is due), the check marked `extrapolated`. The reported optimum is still evaluated by the simulator.
- **No step checks by default:** with a surrogate, the run is validated at its end (below), not at every few steps. `check_every = k` adds checks of accepted steps (a refit needs them).
- **Checks:** every `check_every` accepted steps, the accepted controls are evaluated by the simulator at every realization and gated against the surrogate's values by relative errors, before the step's checkpoint. The history row records the check (`surrogate_check`), and `surrogate_state.json` keeps every check. A check that fails:
  - `stop` (default): the run stops at its last checkpoint. Set `on_check_failure = "simulator"` in the run's `config.json` and resume. A rebuilt model is another model: a run refuses to resume with it, so start a new optimization.
  - `simulator`: the optimization starts again from its start with the simulator for every evaluation, as the plain run with the same seed; the evaluations the simulator made already are reused from the journal. A resume keeps the switch.
- **The optimum is the simulator's:** the result's controls are evaluated by the simulator at every realization; `result.json`'s `objective` is the simulator's, `surrogate_objective` the surrogate's, and its `surrogate` section counts the evaluations of each source, the checks and whether the run switched. A multi-objective run's whole front is evaluated again, and `pareto.json` holds the simulator's objectives (and hypervolume) with the surrogate's beside them.
- **The final check** (`result.json`'s `surrogate.optimum_check`, logged and shown by `apex summary`) compares the surrogate with the simulator the configuration names (`simulator_name`), through the run's own simulator stack and executor. Values are reported first in the objective's own units and sign (`value`: objective × `obj_scaling`, an NPV objective's NPV), and as the minimised objective; external penalties (EPF) are not included.
  - **The optimum** (the mean control): each objective's value by the surrogate, evaluated by the active model itself (never by the run's schedule or its `outside = "simulator"` routing), and by the simulator; their difference and its relative size.
  - **The final ensemble** (`final_ensemble_check = true`, the default) is the ensemble around the final optimum:
    - EnOpt: if the last iteration failed, its ensemble, already drawn around the final optimum (only when its centre is the final iterate: under Nesterov momentum it was drawn elsewhere and a new one is drawn; a reused ensemble may carry a covariance shrunk by EnOpt's resampling). If the run ended on an accepted step, an ensemble drawn around the final optimum with EnOpt's current covariance, by EnOpt's own sampling (re-centred, clipped to the bounds), from a stream of its own spawned from the run's seed, drawn once at the end: the optimizer's results are untouched, and a resume draws the same.
    - Members are paired with the models as EnOpt pairs them: member i on model i // (ne / n_r), with ne a multiple of n_r. With one model, every member is on it; with as many members as models, member i is on model i. The record lists `member_realizations`.
    - SmcOpt: its particles, on its one model. A population optimizer: its final population on every realization. GenOpt, the line-search and trust-region optimizers, and ropt's backends have none (`ensemble.skipped` says so), as do vector objectives.
    - Both sides give `n`, `mean`, `std` (sample), `min`, `max`, `median`, `p10` and `p90` of the value (p10 is the 10th percentile of the NPV, not of the minimised quantity) and of the minimised objective. The paired differences (surrogate − simulator, in the value's units) give their mean, std and worst. Members outside the surrogate's domain are the surrogate's only with `outside = "surrogate"`; otherwise they are left out of the comparison and counted (`not_answered`, `members_compared`).
    - Members a simulated iteration already ran come from the journal; each other member costs one simulator run (`new_simulator_runs`), which the plan and `apex validate` count. `simulator_evaluations` counts them too.
  - **`optimum_tolerance`** (relative, none by default) judges the optimum's relative difference and the ensemble mean's: `passed` only if both are within it (the paired std and worst are reported, not judged). Beyond it: a warning and `passed = false`. The reported optimum stays the simulator's either way.
  - A failure of the surrogate's side at the end (its domain, `max_evaluations`) is recorded under `optimum_check.error`; `result.json` is always written.
  - `result.json`'s `final_ensemble` holds the simulator's ensemble record. A run that switched to the simulator records it by the simulator. A run without a surrogate records the same `final_ensemble` on request (`[optimization] final_ensemble = true`; off by default, since it costs up to one run per member, which the plan then counts), so plain and surrogate runs compare in `apex summary` (metric `final_ensemble`, label `value`). A failure while evaluating it is recorded (`final_ensemble.error`) and the result still written. A run started before this (its `config.json` without these options) resumes without them.
- **Resume** is bit-identical to an uninterrupted run, checks included.
- **Checking the model later:** `uv run apex surrogate check MODEL --against OPT.toml --runs N` draws `N` controls by a Latin hypercube within the box the build's design spanned, which the model's manifest records. With `extent = "hull"` or `"mahalanobis"` the domain is narrower than that box, the more so the more controls: runs outside it are simulated but not gated, the check warns, and its summary says how many; too few inside (`--min-inside`) fail the check, which makes the model unusable until rebuilt. Prefer the box extent for optimizations with many controls.
- **In a study's comparison**, `objective:final`, `front_size:final` and `hypervolume:final` are the simulator's; `objective:best` comes from the history, which holds the surrogate's values.

### Simulated iterations and refits

A model built once on a design over the whole box may be coarse where the optimizer goes. Two options keep it close to the simulator along the optimizer's path (EnOpt only: the optimizers whose only value carried from one iteration to the next is the iterate's objective):

- **`simulate_every = j`** (needs `outside = "simulator"`: a simulated step may leave the model's domain, and the iterate is then evaluated by the simulator): iterations 1, 1 + j, 1 + 2j, ... are evaluated wholly by the simulator (their perturbation ensemble, their trial points and the iterate's value they start from), the surrogate the others. Whenever the next iteration's source differs, the iterate's value is evaluated again by that source after the accepted step, so every comparison within an iteration is between values of one source. The simulator's rows of these iterations record `scheduled = true`; each history row records its `iteration_source`, and `iterate_reevaluated` when the iterate was evaluated again (`objective_before` the value it replaced; the row's `objective` is the new one). With an EPF loop, each loop's first iteration is the simulator's.
- **`refit = true`** (needs `1 <= check_every <= simulate_every - 1`, so that a check of a step the refit took gates it; the check at a simulated step tests the model the refit replaces): after each simulated iteration's accepted step (and its check), the model is fitted again through its own plugin and options, on the build's runs and every simulator row the run has used so far (`refit_rows = "all"`), or only on the rows since the last refit (`"latest"`, a local model). The rows' inputs are the controls the journal records (a journal without them is refused), never the surrogate's own rows. A refit has no held-out runs: the checks of accepted steps are its gate, so keep them frequent. It draws from a stream of its own, spawned from the optimization's seed and the refit's number, and is written to `surrogates/refit_<n>/` in the run directory (the model, its snapshot set and its rows' keys); its domain is the box (or hull) of its runs. The surrogate's evaluations after a refit are journalled under the refit's identity. The history row of the step records `surrogate_refit`, and `result.json`'s `surrogate` section `refits`, `active_identity` and `scheduled_simulator_evaluations`.
- **Resume** stays bit-identical: the checkpoint holds the refits made and the simulator rows used since the last, so a resumed run loads the same model and refits on the same rows (bit for bit when the plugin's fit is deterministic given its generator).
- **The plan** counts each simulated iteration at the optimizer's bound of one iteration's evaluations, plus the iterate's value, in the simulator runs that approval uses.
- Not offered for coarse-corrected surrogates. With `extent = "hull"` or `"mahalanobis"` and `refit_rows = "latest"`, a refit needs more rows than varying coordinates, or it stops the run: prefer the box extent there.
- **The history's `objective`** of a step that changed source is the next source's value at the iterate (`iterate_reevaluated.objective_before` the step's own), so `objective:best` in a study mixes the two sources.
- **Measuring the saving.** Run the optimization three ways on the same seed: without `[surrogate]`, with `simulate_every` and `refit`, and with the surrogate alone; compare `result.json`'s simulator `objective` and the simulator rows in `evaluations.jsonl` (`source = "simulator"`, or every row of the plain run).

### A coarse stack in an optimization

A coarse-corrected surrogate (a plugin that takes coarse responses) can serve an optimization when its build names a separate coarse deck:

```toml
[case]
config_file = "OPT.toml"
outputs = "responses"

[coarse]
options = { deck_template_file = "coarse/deck.mako" }   # merged over the optimization's simulator options
```

- **A separate coarse deck, or the fine deck coarsened.** A coarse deck must render the same control variables (and give valid well names and completions on its grid: nothing checks this). On Eclipse, `[coarse] options = { upscale = { method = "uniform", dim = [ny, nx], max_trunc = ... } }` instead coarsens the fine deck for every member with `COARSEN` (the table of a fidelity level's `upscale`; the deck needs the `% if coarse:` block that writes the records, and `haar` may follow a `[model]` array, never a control). OPM Flow has no `COARSEN` and refuses it. Fidelity `levels` (COARSEN by member id) are refused in any coarse stack, a history match's too: an optimization's member ids count its journal's evaluations, and a member outside every level would run the fine deck as the coarse one. `upscale` belongs in `[coarse] options` only, not the simulator's own. `[case] fields` stay refused for an optimization's build, and so do remote members.
- **The build and `apex surrogate check`** run every member on both decks, as for a history match. The plugin must take the controls with its options: one on coordinates of the state alone is refused before any run.
- **Each evaluation runs the coarse deck first**, on the optimization's own executor, journalled with `source = "coarse"` under a key of the plain run's and the coarse stack's (never the model's identity, so a resume, or a later run with the same coarse stack, reuses them). The domain is then checked with the coarse forecasts, and the surrogate corrects them. The model's keys must be among the objective's response keys (a build with `outputs = "responses"` has exactly those).
- **A coarse run that fails** (after the executor's retries) leaves nothing to correct: the simulator evaluates that column, its row records `stands_in_for = "coarse"`, and the failure is remembered, so a resume makes the same choice. A batch whose new coarse runs, of two or more distinct controls, all fail is a broken coarse deck, not bad luck: the run stops at its last checkpoint, naming the coarse stack and the members' failures, and those runs are marked `retry`, so a resume runs them again (it stops again while the cause is not fixed: the simulator's environment, a licence, an include; a changed deck is another stack, which the model refuses).
- **Counting:** the coarse runs are bounded, with the surrogate's evaluations, by `max_evaluations`. `apex validate` counts among the simulator runs (and so for approval) one coarse run per evaluation and per check at every realization, and the simulator standing in for every coarse run that may fail, the checks' included (unless `outside = "simulator"` counts those evaluations already).
- **Reported:** each accepted step's history row holds `coarse_objective` (several objectives: `coarse_objective:<name>` for each), the coarse deck's objective of the accepted controls, from the journal; `result.json`'s `surrogate` section counts `coarse_evaluations`, `coarse_failed` and `coarse_stand_ins`, and `apex summary` shows them.
- **Worth it** only when a fine run costs several times a coarse one (about 5–10× or more): each surrogate evaluation is now a real coarse run.

## Predictions with a surrogate

A prediction (`apex predict`) can forecast its ensembles with a surrogate whose keys reach the prediction's horizon: one built on series that run past the history (`[case] outputs = { vectors = [...], times = [...] }` in the build, on the prediction's own deck), or an early-start surrogate that continues each member's own run.

```toml
[surrogate]
model_file = "runs/to_2030/model/surrogate.json"
outside = "stop"     # members outside the model's domain: "stop" | "simulator"
# workers = 4        # process workers for the surrogate (default: serial)
```

- **The axis** is the model's: `[prediction.outputs] vectors` are matched against the model's datatypes, and `times = "report"` means the model's report times, in time order. A time that is not one of them (beyond its horizon) or a vector it does not answer is refused.
- **The deck** must be the build's: a prediction whose simulator stack differs from the one the model was built on (another deck, other controls, another forward model, other simulator options such as a timeout) is refused, naming what differs. Build the model on a case without `[geophysics]` or `[model_error]`.
- **Members:** each ensemble's members (and mean models) are predicted by the model on its own executor, and a member with non-finite values stops the prediction; an early-start model's members first run on the simulator up to its date, in `simulations/<ensemble>_early/`. A member outside the domain stops the prediction, or with `outside = "simulator"` runs whole by the simulator; a member whose early run fails is a failed member (a prediction stopped during the early runs makes them again on resume). The surrogate failing a member stops the prediction.
- **Every property the ensembles vary must have been varied in the build.** The surrogate's forecasts do not follow one it was not trained on: they would miss its effect, and their spread its uncertainty. `apex validate` and the prediction refuse it before any forecast, naming the property, whatever `outside` says.
  - *What is refused:* a variable of the run's state (after its `[[parameterizations]]`) that the model does not have among its inputs; and one that had a single value in every run of the build but varies in one of the ensembles forecast. A model built over controls with a single realization is of the second kind for every property the ensembles vary.
  - *What is accepted:* one value in every member too. If it is another value than the build's, a warning says that the forecasts are those of the build's value. Petro-elastic variables of `[geophysics]` are left out, and so is the true model, which the simulator forecasts.
  - *What to do:* build the surrogate again on runs that vary the property, or predict without `[surrogate]`.
  - *When it cannot be told:* `apex validate` leaves large stored ensembles (over 100 MB) to the prediction's start, and says so. An older model, or one built over controls, needs its build's `snapshots.npz` beside it, as [in history matching](#history-matching-with-a-surrogate); without it the prediction goes on with a warning. A study's predictions of runs that exist already are judged when the study is validated; the others when they start, after their history matches.
  - *A prediction finished before this check* stays readable. Starting it again with the same configuration and model works if every member has its forecast, since nothing is left to do; one with failed or missing members is refused.
- **The true model** of a synthetic case is always forecast by the simulator: it is what the scores measure the ensemble against.
- **The history check** compares the members the simulator ran exactly. The surrogate's members are checked within the model's gate (`sigma_ratio` of the run's observation errors), and an early-start model's early keys exactly; a failure fails the prediction.
- **Records:** `state.json` holds each member's source (`member_sources`), `provenance.json` the model and its identity (a rebuilt model is another prediction: delete the folder or give the prediction another name), and `apex summary` says how many members each source forecast.
- **Not supported:** coarse-corrected surrogates (their coarse stack would have to run to the horizon), and run directories of a model-error run.

### A control scenario

A prediction's control scenario (future BHP or rate targets every member is given; see [Predictions: a control scenario](predictions.md#a-control-scenario)) needs a surrogate built over the controls:

- **How the model is built:** over the controls, on an optimization-shaped case of the forecast: the prediction's deck template and simulator options; its `[[controls.variables]]` with bounds, and their parameterizations; the run's realizations as `[model] realizations_file` (for example its posterior); outputs `{ vectors, times }` over the history's report times and the forecast's.
- **What the prediction checks:** the design varies the controls jointly with the realizations. The prediction checks that the model's inputs are the run's state (after its parameterizations) and the scenario's controls (after theirs), by name and size, and that each control lies within the range the design spanned, entry by entry: a surrogate does not extrapolate the controls. The model's manifest records those inputs and ranges, so a copied model needs no build directory. A model built without controls is refused with a scenario, and a model built over controls without one. A plugin that does not take controls, with its options ([Capabilities](#capabilities)), is refused with a scenario too, by `apex validate` and before any forecast: use a surrogate that takes controls, or drop `[controls]`, or forecast with the simulator. The model has to take the controls as inputs over time to follow a change of schedule.

## Pitfalls

- Building without `uv run apex validate BUILD.toml` first: you may pay for far more runs than you expected.
- Treating a failed `--min-inside` as a bad model. It means the check's members lie outside the validated domain; widen the design or check against a run's posterior.
- Changing the case, design or seed in an existing build folder: it is refused. Use a new folder; only the plugin, its options and the gate may change in place.
- Rebuilding a model and resuming a run that used the old one: the rebuilt model is another model, and the resume refuses it.
- Using `outputs = "observations"` with `[[data_transforms]]` on field data: list scalar vectors instead.

## What to read next

- [Run summaries](summaries.md), to read a build's gate and cost.
- [Predictions: a control scenario](predictions.md#a-control-scenario), for forecasting with a model built over controls.
- [Writing and registering your own plugin](getting_started/writing_a_plugin.md), to add a surrogate model or design plan.
