---
audience: public
---

# MEC: model error characterization with physics-guided LSTMs

## Goal

A reservoir simulator is never the true system. Unmapped faults, wrong relative permeabilities or a coarse grid leave errors that a history match otherwise pushes into the estimated properties. Model error characterization (MEC) adds a data-driven model-error model `r(m, θ)` to the simulator and estimates its parameters `θ` together with the reservoir model `m`. By the end of this page you will be able to:

- history-match with the effective simulator `g(m) + r(m, θ)`;
- set up the PG-LSTM model-error model (`pg_lstm`) for a deck's wells;
- find the residuals `r` of every saved ensemble.

The method is X. Luo's physics-guided LSTM, published as "Dealing with Model Errors in Ensemble-Based History Matching Through a LSTM-Based Network" (SPE Europe Subsurface Conference, 2026, SPE-231898-MS, [doi:10.2118/231898-MS](https://doi.org/10.2118/231898-MS)).

## Prerequisites

- A configuration that already runs a history match on a deck simulator (`opm_flow` or `eclipse`): it has a `[method]` section, a `[state]` section with the reservoir variables, and a `[prior]` section for them. This page adds to that configuration; the rest of it stays as it is. MEC works with any method and localization.
- A deck that meets these conditions (`uv run apex validate CONFIG` checks most of them before anything is simulated):
  - **Restarts with densities at the report steps.** Put `RPTRST BASIC=2 DEN /` in the deck's SCHEDULE section. Eclipse 300's CO2STORE and GASWAT decks are refused on `eclipse`: their restarts name the densities `DENW` and `DENG`.
  - **The INIT file.** The static features (`DX`, `PERMX`, `PORO`, ...) are read from it, and the simulators write it only when the GRID section has `INIT`. `apex validate` refuses a deck whose GRID section certainly lacks it.
  - **`phases` that fit the deck.** `apex validate` refuses a phase the deck's RUNSPEC lacks, and a deck's oil left out of `phases`. A CO2STORE deck has the phases its RUNSPEC names (water and gas when it names none). A RUNSPEC with an include, Mako lines or template expressions (`${...}`), and a compositional deck (`COMPS`), are not checked.
  - **The bottom-hole pressure of every listed well in the summary.** Each network's inputs include the well's `WBHP` minus the pressure of its perforated blocks, so the SUMMARY section must request `WBHP` for every well in `producers` and `injectors`, whether or not `WBHP` is observed. `WBHP` followed by `/` on its own line requests it for every well.

## How it works

- **One network per well.** Each well gets its own PG-LSTM: an LSTM over the report times, followed at each report time by a fully connected layer, a sigmoid and a scale. Its residual lies in `(−u, u)`, with `u = 0.9999 ×` the largest observed value of that well and data type.
- **Inputs from Peaceman's well model.** At every report time and every block the well perforates, the network reads:
  - DX, DY, DZ, PERMX, PERMY, PERMZ and PORO from the member's INIT file;
  - OIL_DEN, WAT_DEN, SWAT, SOIL and WBHP − PRESSURE from its restart file.
- **θ is state.** The parameters of all the networks form one state variable (`nn_params` by default). The method updates it together with the reservoir properties. The deck never sees it.
- **The effective simulator.** Each member's run is the usual simulation plus the residuals read from that run's files, so the data mismatch the method minimises is that of `g + r`.

## Steps

### 1. Choose the report steps

`report_steps` lists, 1-based, the report steps of the observation times. The network has one output layer per report time. Each entry of a `TSTEP` record and each `DATES` record in the schedule is one report step. For example, a history schedule that reads

```
TSTEP
 31 28 31 30 /
```

has report steps 1 to 4 (ending 2020-02-01, 2020-03-01, 2020-04-01 and 2020-05-01 if it starts on 2020-01-01). If the data are observed at the end of steps 2 and 4, then `report_steps = [2, 4]`. List the matching dates in `report_dates`, in the same order, in ISO format.

### 2. Add the state variable, its prior and the model

The state variable's `size` is the number of parameters of all the networks. Do not compute it by hand: put any value, run `uv run apex validate CONFIG`, and copy the count from its message. (For `cell = "gru"` the table below gives the per-well formula.)

```toml
[[state.variables]]               # the networks' parameters
name = "nn_params"
size = 352920                     # replace with the count apex validate reports

[prior.variables.nn_params]       # N(0, 0.001^2), as in the reference implementation
name = "gaussian"
options = { mean = 0.0, std = 0.001 }

[model_error]
name = "pg_lstm"

[model_error.options]
schedule_file = "../model/include/Hist"   # the history schedule (COMPDAT, WCONHIST/WCONINJH, TSTEP or DATES)
report_steps = [2, 4]
report_dates = ["2020-03-01", "2020-05-01"]
producers = ["BR-P-1", "BR-P-2"]          # every well with data
injectors = ["BR-I-1"]
producer_data = ["WOPR", "WBHP", "WWCT"]
injector_data = ["WBHP"]
hidden_size = 20
shut_wells = "zero"               # or "ignore" (the published runs)
```

Each type in `producer_data` and `injector_data` must be observed. Leave the model-error variable out of the truth file of a synthetic case: it has no true value. RMSE, SSIM and model change score the reservoir properties only.

### 3. Decide about localization

A localization (here a *taper*) is a weight between 0 and 1 that limits which data may update which parameter. An adaptive localization (`adaptive_prior`, `adaptive_per_update`) can switch the network's parameters off: their single weights correlate weakly with the data, and the variable is large, so the threshold keeps almost none of them. In one test run the universal threshold kept 0.0025 % of the entries, and the parameters never moved; the default, `3/sqrt(N)`, kept 0.26 % in another, about what chance alone gives.

To update them without localization while the reservoir properties stay localized, name them in the localization's `unlocalized` option. A localization needs an explicit `[method.strategy]`. The example uses GIES's `rlmmac`; with another method, give it a strategy that accepts a localization (`uv run apex plugins` lists the plugins and their options).

```toml
[method.strategy]
name = "rlmmac"

[method.localization]
name = "adaptive_prior"

[method.localization.options]
unlocalized = ["nn_params"]
```

CHOP takes no `[method.localization]`, so it cannot leave the network's parameters out this way. To keep the network's parameters at their prior draw instead (never updated, a control of identifiability), name them in `adaptive_prior`'s `frozen` option.

### 4. Optionally restrict what the data can move (`causal_mask`)

Without a mask, sample correlations of a finite ensemble let data move output layers of other report times and other wells. `causal_mask = true` removes that: the mask lets each well's network act on its own outputs only. Its LSTM acts at every report time, and the output layer of report time `t` (each output's row and bias) acts at `t` only. The localization's taper of θ is multiplied by this mask. The mask needs `adaptive_prior` and `report_dates`. To apply the mask alone, list θ in `unlocalized`:

```toml
[[state.variables]]
name = "nn_params"
size = 352920                     # replace with the count apex validate reports

[prior.variables.nn_params]
name = "gaussian"
options = { mean = 0.0, std = 0.001 }

[method.strategy]
name = "rlmmac"

[method.localization]
name = "adaptive_prior"

[method.localization.options]
unlocalized = ["nn_params"]

[model_error]
name = "pg_lstm"

[model_error.options]
schedule_file = "../model/include/Hist"
report_steps = [2, 4]
report_dates = ["2020-03-01", "2020-05-01"]
producers = ["BR-P-1", "BR-P-2"]
injectors = ["BR-I-1"]
causal_mask = true
```

## Options

| Option | Default | Meaning |
|---|---|---|
| `schedule_file` | required | The schedule the wells' perforations and status are read from. Report steps are counted from TSTEP and DATES; COMPDAT adds connections, as in Eclipse (shut ones count); a well's status is its last WCONHIST, WCONPROD, WCONINJH, WCONINJE or well-level WELOPEN record. |
| `initial_schedule_file` | none | Schedule text read first: the deck's own SCHEDULE keywords before its included history (e.g. a first COMPDAT). |
| `phases` | `oil, water` | The deck's phases, one or more of `oil`, `water` and `gas`: with gas, GAS_DEN and SGAS are features too. Without oil (a gas-water or CO2 storage deck), OIL_DEN and SOIL stay in the inputs as 0. |
| `report_steps` | required | 1-based report steps of the network's report times. |
| `producers`, `injectors` | none | Well names; at least one well. |
| `producer_data`, `injector_data` | `WOPR, WBHP, WWCT`; `WBHP` | Their data types; each must be observed. |
| `hidden_size` | 20 (6 with `shared`) | The LSTM's hidden size. |
| `architecture` | `per_well` | `per_well`: one network per well, one output layer per report time (the method's). `shared`, `independent`, `constant`: see [Shared networks and latents](#shared-networks-and-latents). |
| `cell` | `lstm` | The recurrent layer: `lstm` (the PG-LSTM) or `gru`, a GRU of the same hidden size and output layers (`3H(I + H) + 6H + L(OH + O)` parameters per well, with H the hidden size, I the input width, L the report times and O the outputs), as a baseline. |
| `inputs` | `physics` | The networks' inputs: `physics` (the Peaceman features, raw); `standardized` (the same features, each slot `(x − mean) / std` by the prior's statistics, 0 where a block is not perforated or a slot is constant); controls `noise` (seeded Gaussian inputs of the same size and scale, the same for every member), `shuffled` (the physics inputs with the report times permuted), `time` (a ramp in every slot with the slot's physics mean and std) and `own` (the well's own simulated outputs, standardized and scaled to the physics inputs; a deck's run); with `architecture = "shared"`, `aggregate`, `aggregate_noise` or `aggregate_shuffled` (see [Shared networks and latents](#shared-networks-and-latents)). |
| `inputs_seed` | 0 | The seed of `noise`, `shuffled` and `aggregate_noise`. |
| `inputs_statistics_file` | none | For the aggregate inputs, the per-kind statistics of `write_aggregate_input_statistics` (see [Shared networks and latents](#shared-networks-and-latents)). For `standardized`, `noise`, `time` and `own`: the statistics of a run of the prior with `save_inputs`, written by `apex.services.model_error_inputs.write_input_statistics` (from a run with `inputs = "physics"`). |
| `state_variable` | `nn_params` | The state variable that holds θ: producers' networks first, then injectors', each in torch's parameter order. |
| `shut_wells` | `zero` | `zero`: no residual for a shut well's rates (WBHP is kept). `ignore`: residuals at every report time, as the published runs of the reference implementation (the method author's Python code), which never zeroes them. |
| `report_dates` | none | The ISO date of each report step, in order. Needed by `causal_mask` and `save_inputs`. `apex validate` checks them against the deck's text when it can read the schedule (OPM Flow's rules); a deck whose schedule the text cannot tell (template expressions, unread includes) is checked only when each case runs, which refuses a member reporting other dates. |
| `causal_mask` | `false` | See step 4. Needs `adaptive_prior`; list θ in its `unlocalized` option to apply the mask alone. |
| `save_inputs` | `false` | Also save the networks' inputs with the residuals, keys `MEC:X<j>:<well>` (feature `j` of the well's inputs) at each report date: a run of the prior then shows what the networks see. They add wells × report dates × inputs rows to every saved ensemble (each input is a feature of a perforated block, so Brugge's 30 wells at 20 report dates add 67,680 rows, about 56 MB per iterate of 103 members): use it for a run of the prior, not a full history match. The residual figures leave them out. |
| `correction` | `additive` | `additive`: `y = g + u (2s − 1)`. `control_aware`: bounded corrections by each producer's active control, read from its simulated BHP: on its liquid-rate target the water cut is shifted on the logit scale and the oil rate is the target times one minus it (the liquid rate stays the target), the BHP multiplicatively above the 1 atm floor; at the floor the BHP is the simulated one and the liquid rate's share of the target is shifted on the logit scale; a shut producer's rates are left as simulated. An injector's BHP is multiplicative above 0. The targets and the floor come from the schedule (`WCONHIST` under `WHISTCTL LRAT`; anything else that could change them is refused), on `opm_flow` and `eclipse`; the deck's SUMMARY must hold every producer's `WOPR`, `WWCT` and `WBHP`. The saved residual is `y − g`. A member cannot switch control, so model error in which control is active is not corrected. Not with pre-training. |
| `bound_scale_wopr`, `bound_scale_wwct`, `bound_scale_wbhp` | ln 2, ln 2, 0.05 | `control_aware`: the largest shift of each type, `r' = c (2s − 1)`: on the logit scale (odds at most doubled or halved) and the log scale of the BHP above its floor (about ±5 %). |
| `bound_scale_wbhp_injector` | none | `control_aware`: the injectors' BHP bound; unset, `bound_scale_wbhp` bounds both kinds, set, `bound_scale_wbhp` the producers' only. In (0, 20]; refused with the additive correction. |
| `time_origin`, `aggregate_donors` | none | The aggregate inputs' time origin and `aggregate_shuffled`'s donors: see [Shared networks and latents](#shared-networks-and-latents). |
| `floor_tolerance`, `target_tolerance` | 1e-3, 1e-3 | `control_aware`: a producer is at its floor within `floor_tolerance` of it, on its target within `target_tolerance` of it (relative); one in neither state has its rates left as simulated (its BHP is corrected), counted in the log. |
| `reach_sigmas` | 3 | `control_aware`: an observation outside its bounds (which no corrected value reaches) by more than this many standard deviations is refused when the run is built; nearer ones (noise) are counted in a warning. |

## Forecasting the physics alone

A run with `pg_lstm` cannot be predicted past its history with the network (one output layer per history report time). `[prediction] physics_only = true` forecasts its ensembles with the simulator alone, `g(m)`: what the estimated reservoir model predicts without the learnt correction. The history check compares with the run's stored forecasts less its stored residuals.

## What a run saves

Every saved ensemble (`checkpoints/iter_<k>.npz`) also holds:

- `auxiliary_predicted`: the residuals `r`, one row per datum, with keys `MEC:<type>:<well>`;
- `auxiliary_keys`: the names of those keys;
- with `save_inputs`, the networks' inputs too, keys `MEC:X<j>:<well>`.

`predicted` is the effective forecast `g + r`, so `g` itself is `predicted − auxiliary_predicted`.

## Pre-training the networks

By default θ starts near zero, N(0, 0.001²), so the history match begins with almost no correction. Pre-training instead fits one θ, before the history match, to what the prior's simulations miss: with the prior members `m_j`, their simulated data `g(m_j)` and the run's `C_d`, it minimises

`J(θ) = (1/N) Σ_j (d_o − g(m_j) − r(m_j, θ))ᵀ C_d⁻¹ (d_o − g(m_j) − r(m_j, θ))`

with Adam (step size 1e-3 by default, full batch over the members, one step per epoch). One θ is shared by every member: it is a fit, not an ensemble. Data the shut-well rule zeroes and data the run held out (`[validation]` cv and test) are left out. It needs PyTorch, the `torch` extra (`uv sync --inexact --all-packages --extra torch`); history matching does not.

1. Run the prior with `save_inputs = true` and `report_dates` set, both under `[model_error.options]`, for example:

   ```toml
   [model_error.options]
   schedule_file = "../model/include/Hist"
   report_steps = [2, 4]
   report_dates = ["2020-03-01", "2020-05-01"]
   producers = ["BR-P-1", "BR-P-2"]
   injectors = ["BR-I-1"]
   save_inputs = true
   ```

   then run only the prior (no update steps). `RUN_DIR` below is the run folder this command creates:

   ```bash
   uv run apex run CONFIG --max-steps 0
   ```

2. Pre-train on it:

   ```bash
   uv run apex model-error pretrain RUN_DIR --epochs 150 --seed 1 --out pretrained/theta.npz
   ```

   `theta.npz` holds θ* as one array named after the state variable, in `pg_lstm`'s layout; `theta.json` beside it records the seed, the epochs, the loss before and after, the loss of every epoch, θ*'s SHA-256, the wall clock, the host, its CPU, the threads and the torch and NumPy versions. `--initialization torch` (default) starts from torch's default initialization; `--initialization prior` from N(0, `--prior-std`²) drawn from the seed. A run with the same seed on the same software gives the same bits (one thread, deterministic algorithms, float32). `--weighting unit` drops the `C_d⁻¹` weights (an unweighted mean-square fit, as the method author's own code).

## Limits

- No predictions beyond the history with `pg_lstm`: the network has one output layer per history report time. A model-error model whose residuals apply at any report time declares `forecasts = True`; a prediction of its run then forecasts `g + r` for every member, with the model built against the prediction's simulator and deck. It cannot be combined with a surrogate, which would forecast `g` alone. Its limits:
  - **The truth is refused by default.** A model error means the observations came from another model (the real system, or a finer one), which a forecast of the true parameters by this simulator does not reproduce, so scores against it would use the wrong reference. `truth_is_simulator = true` in `[prediction]` allows it, when the observations came from this very simulator; the choice is recorded in the prediction's provenance.
  - **The forecast deck must write restarts** at every report step (e.g. `RPTRST BASIC=2 DEN` at the top of its `SCHEDULE`): the deck's text is checked before any member runs, and a deck that certainly writes none at a report step is refused, naming the dates (when its text cannot tell, e.g. template expressions or unread includes, it is logged and the run's files decide).
  - **A restart deck is refused** (a `RESTART` keyword): it would start the model's recurrence at its own first report step, not the history's, so its residuals would not be the run's.
  - **The residuals are saved** with each member's forecast (`residuals` in its `members/` file and in `forecast_<ensemble>.npz`, `(n_vectors, n_times, n)`), so `g` is the forecast less them; `MEC:` vectors cannot be requested. `apex summary` notes that the forecasts are `g + r`, the model, and whether its parameters were extrapolated.
  - **A model that extrapolates its parameters** past the history (it declares `extrapolates`, e.g. one block of parameters per history report step) has them fitted once from the run's prior and posterior. The prediction writes them, with its seed, to `forecast_state-<digest>.npz` in its folder (reused on a resume), and every member draws from its own key, so a resume, a rerun or a member run on another host draws the same. A prediction may set the model's own forecast options in `[model_error.options]` (those the model declares, e.g. how its parameters are extrapolated), so one run can be forecast several ways; any other option is refused. `seed` in `[prediction]` sets the seed; by default it comes from the run's seed and the prediction's name. Either way it is recorded in the prediction's provenance. A `seed` is refused when nothing in the prediction draws, and `truth` is refused with such a model: the truth has no stored parameters to extrapolate.
- No parameterizations, adjoint update, multilevel methods (fidelity levels) or ERT export yet. A multilevel run's coarse level would feed the networks coarse-grid inputs, so one θ would give different residuals per level.
- An output whose observations are never positive cannot be modelled: its scale u would not be positive.
- The θ ensemble can be large: 352,920 values for Brugge's 30 wells. An adaptive taper over the whole state is then about 6 GB. The shared networks have 892 (hidden size 6).
- `fit()` reads every observation, held-out (`[validation]` cv and test) data included, for the residual scales and, with `control_aware`, the reachability check (logged). With the additive correction the scale `u` multiplies every residual, so a held-out observation larger than any history one changes the forecasts and the update; with `control_aware` `u` is unused, and a test observation outside its bounds by more than `reach_sigmas` refuses the run. Held-out rows are never assimilated.

## Shared networks and latents

`architecture` changes how the residuals are formed; the corrections after them (`additive`, `control_aware`), the shut-well rule and the saved residuals are unchanged.

- **`shared`**: one network per kind of well, the producers' and the injectors', each shared by that kind's wells and by every report time, with one output layer (`fc`) instead of one per report time. Each well's recurrence runs over its own inputs from `h_0 = c_0 = 0`. θ holds the producers' network, then the injectors', each in torch's order (`weight_ih`, `weight_hh`, `bias_ih`, `bias_hh`, `fc.weight`, `fc.bias`): `G H (I + H) + 2 G H + O H + O` parameters per network (G = 4 for the LSTM, 3 for the GRU), 892 for Brugge's 20 producers and 10 injectors at H = 6. A kind without wells has no network. Its inputs, `I = 10` per well and report time:
  - slots 0–6, seven aggregates over the well's open blocks `B` (perforated, not padding): the mean water saturation, the `kh`-weighted water saturation (`kh = PERMX · DZ`), the mean `PRESS_DIFF`, the mean oil and water densities, `ln Σ kh` and the mean porosity, standardized per kind of well with the statistics file's `aggregate:<kind>:mean` and `:std` (a slot without spread is 0), and 0 where `B` is empty;
  - slots 7–8, the years `y` from `time_origin` to each report date and `ln y`, each standardized over all `report_dates`;
  - slot 9, 1 where the well is open and `B` is not empty.

  `inputs` is one of `aggregate` (as above), `aggregate_noise` (slots 0–6 seeded standard normal values, the same for every member; the static slots 5–6 one draw per well, the others one per well and report time; 0 where `B` is empty) and `aggregate_shuffled` (slots 0–6 the donor well's, from the same member: `aggregate_donors` names one donor per well, producers then injectors, of the same kind, never the well itself, each once). They need `time_origin`, `report_dates`, `inputs_statistics_file` and an oil-water deck. `save_inputs` saves the 10 standardized inputs. The causal mask: the producers' recurrent layer acts on every producer datum, its output row `k` on output `k` at every report time (with `control_aware`, the water cut's also on the oil rate), the injectors' network on the injectors' WBHP only.
- **`independent`**: no network; θ is one latent per corrected datum (wells in order, then report time, then output), `z = 2σ(θ) − 1`: 1,400 values for Brugge. Its state variable must be in `adaptive_prior`'s `frozen` list (refused otherwise when the run is built): updated, it would be a free bias per datum. Matched to a network's spread through its prior, it tests variance damping without learning.
- **`constant`**: no network; one latent per well and output, the same at every report time (70 for Brugge), updated.

Pre-training and calibrated priors are for the per-well networks only (refused with the other architectures). The latent architectures take no `inputs`, `inputs_statistics_file` or `save_inputs`; `hidden_size` and `cell` are ignored (logged). Their causal mask is exact: a latent acts on its own datum (or its well's output at every time), the water cut's also on the oil rate with `control_aware`.

The statistics file of the aggregate inputs comes from a run of the prior with `save_inputs = true` and `inputs = "physics"` (the raw per-block inputs):

```python
from pathlib import Path
from apex.services.model_error_inputs import write_aggregate_input_statistics

write_aggregate_input_statistics(
    Path("runs/prior"), Path("aggregate_statistics.npz"), until="2010-05-19"
)  # the last date pooled, optional
```

It pools each kind's wells, the report dates up to `until` and the members where `B` is not empty.

## Model error on a surrogate

A history-matching run may forecast with a surrogate (`[surrogate]`) and keep its model error. The effective model is then the surrogate's forecast plus the model error, `p(m) + r(m, θ)`: `r` is computed from the surrogate's own predicted states at the wells' blocks (pressures, saturations, densities, the wells' bottom-hole pressures), as it is from a deck run's files otherwise.

- **Both parts must be able to.** The surrogate's model must give a member's *block states* (an optional capability of a surrogate plugin, `predict_block_states`), and the model-error model must read them (`pg_lstm` does). Otherwise the run is refused, saying which part cannot.
- **One source per member.** A member the surrogate forecasts takes both its forecast and its model error from the surrogate. A member the deck runs takes both from the deck's run: a check, a member outside the surrogate's domain (`outside = "simulator"`), the posterior's forecast. A member never mixes the two.
- **The report dates come from the deck's text.** The model reads its report steps; a surrogate knows dates. They are read from the deck's schedule (`DATES` and `TSTEP`), as OPM Flow reads them. A schedule the text cannot tell (template expressions, conditional includes) is refused. Before the surrogate forecasts any member, one prior member runs on the deck to check its own dates against them (another if it fails, up to three, all counted in the plan), and the run stops if they differ. Report dates the surrogate was not validated at are refused.
- **What the model error absorbs.** On a surrogate, `r` corrects whatever the surrogate misses as well as the model's error, so the matched θ belongs to that surrogate: it does not carry over to a run on the deck, nor the reverse. The surrogate's checks compare the two effective models, so as θ takes up the surrogate's error they may fail for that reason alone, and members the deck runs carry a θ matched on the surrogate.
- **The surrogate stands for the deck alone.** Build it on the case with `[model_error]` (the build leaves the model error out; [Surrogate models](surrogates.md)) or on the same case without it.
- **Not with:** `on_check_failure = "refit"` (a refit would learn from the checks' runs, which include the model error), a model-error model that extrapolates its parameters, a surrogate that predicts from companion runs (coarse-corrected, early-start), or predictions with a surrogate.
- **What is saved.** The residuals (`MEC:` vectors) are saved where every member runs on the deck: the posterior's forecast by the deck (`full_<k>`), and the iterates after a switch to the simulator; the surrogate's iterates save none. `variance_in_errors` adds the surrogate's predictive variance of its forecast only, not of `r`.

## Models that read the member's state

A model-error model may compute its residuals from the member's own state variables (its property fields and scalar parameters, through physics coordinates of its choice) instead of from a simulation (`StateInputModel` in `apex.core.simulation`).

- **It wraps any simulator.** `g` comes from the simulator, whatever it is: a deck, a surrogate with or without block states, or an analytic model. `r` comes from the state. There are no restart files to write and no block states to predict.
- **Its inputs are scaled from the prior, once.** Before the first forecast, the run fits what the model fixes from the prior ensemble (`fit_prior`), for example each input's mean and spread. It writes the fit to the run's `model_error_prior_fit.npz`. Every other build of the model reads that file: the run's worker processes, a resume and a prediction of the run. A resume never refits, so it stays bit-identical.
- **Not with remote members** (an executor that runs whole members on other hosts): the fit is a file of this host's run.
- `pg_lstm` reads the simulation's grid blocks. It is not such a model and is unchanged.

## A kernel baseline: `kernel_rbf`

`kernel_rbf` is a second model-error model: a sum of anisotropic Gaussian kernels on fixed centres, after Luo (2019, PLOS ONE 14(7): e0219247) and Luo, Lorentzen and Bhakta (2021, J. Pet. Sci. Eng. 196, 107961). It needs no PyTorch.

r(x) = u Σ_i c_i exp{−(1/(2m)) Σ_ℓ β_{i,ℓ}² (x_ℓ − x_{i,ℓ}^cp)²}

- **Inputs.** By default (`inputs = "well_blocks"`) a datum's input is `pg_lstm`'s feature vector of its well at the datum's report time, read the same way, plus the normalized report time (`time_input`); `lags` adds earlier report times. `"well_block_means"` averages the features over the open blocks, weighted by k·h. `"state"` takes each datum's input row from the simulator (`ModelErrorInputs.datum_inputs`; the analytic `pointwise` simulator gives them). `observed = true` and `simulated = true` append the observed datum and the simulated value, the papers' form.
- **One model per well** (per data type with `"state"`), with a weight vector per output type and `pg_lstm`'s output scale u. Its parameters, the weights c and the scales β, are the state variable `kernel_params`; `parameter_mask` restricts each well's to its own data (`mask = true`, which needs `adaptive_prior`).
- **Initialized after the iteration-0 forecast.** The centres (a Latin hypercube over the standardized inputs' range, widened by 10 %), the standardization, β⁰ = e^ξ/σ and the weights c⁰ (a one-anchor Tikhonov fit per member) need that forecast's inputs and residuals. The run forecasts iteration 0 with c = 0, initializes the model from the run's `kernel` random stream (no simulator run), replaces the prior rows and re-evaluates iteration 0 in memory. The run's `model_error_initialization.npz` holds the result and a record of it; a resume reads it and never initializes again. Inputs that are constant, up to rounding, are dropped, and an input that differs between members but not over the data (a static property) is standardized by its spread over the members. (Before 2026-12-17 rounding could decide both, so a new run may start differently from an earlier one; a resumed run does not change.) When a well's kernel is not local (the median of max K / mean K below 2), every well falls back to the block means.
- **No forecasts past the history** (`forecasts = False`): the residual is tied to the history's report times (the time input, the dates). No data transforms, surrogates or remote members, and no `observed = true` with `[validation]` held-out data (they would be inputs of their own forecasts).
- **A well with no assimilated datum** (held out by `[validation]`, or shut at every assimilated time) keeps η = 0, no residual; `apex validate` lists it.
- **Control-aware correction** (`correction = "control_aware"`; default `"additive"`). The kernel sum `k` becomes a bounded shift `r' = c tanh(k)` of its data type, and the corrected data are `pg_lstm`'s control-aware correction of the simulated `g`, with the same options and defaults (`bound_scale_wopr`, `bound_scale_wwct`, `bound_scale_wbhp`, `bound_scale_wbhp_injector`, `floor_tolerance`, `target_tolerance`, `reach_sigmas`): water cuts stay in [0, 1], a producer's liquid rate on its history target, its BHP at or above its floor, an injector's BHP above 0. `shut_wells` does not apply: a shut producer's rates stay as simulated. It needs well inputs, `output_scale = "none"` (the bounds replace `u`) and `observed = false` (the kernel is evaluated at every report time, since the oil rate follows the water cut's shift), on `opm_flow` or `eclipse`. The start is fitted in the transformed space: for each member and datum, the shift with which the correction of the member's own `g` gives the observation, then `k = artanh(r'/c)` with `|r'/c|` clipped to `start_clip` (0.99); a datum no shift reaches, or where none acts (a shut producer's rates, the oil rate on its target, the BHP at the floor), is not an anchor. How many anchors the clip reached, per type, is logged and kept in the initialization record (`start_clip`). A producer never at its floor has no oil-rate start (its oil rate follows its water cut), so its `WOPR` weights start at 0, with a warning.

### The control-aware correction for other models

The correction is shared: `apex.algorithms.model_error.control_aware.ControlAwareTransform` holds it with no I/O. It takes the wells (`WellSchedule`), each producer's controls (`apex.domain.wells.ProducerControls`, from any source), the bounds and the tolerances, and gives the forward correction of a base forecast `g` by per-datum shifts (`residuals`), its inverse (`shifts_reproducing`: the shifts that reproduce given values, for a model's start or training targets), the reachability check of observations, and which outputs' shifts act on a datum (`drivers`, for a parameter mask). `bounded_shift` and `unbounded_value` map an unbounded value to a shift and back. On a deck simulator, `apex.workflows.control_aware.DeckControlAware` reads the controls from the deck's schedule and `g` from a member's summary; `pg_lstm` and `kernel_rbf` use both. A new model-error model computes its per-datum values, forwards the deck's hooks (`check_simulator`, `use_history_settings`, `summary_vectors`, `needs_case_summary`), reads `g` with its inputs when it initializes from iteration 0, and checks the observations' reachability when it is fitted, as those two do. A model with another base (a proxy, a coarse model) can use the transform the same way.

### Sizing `kernel_params`

The state variable's size is Σ_wells Ncp · (O_w + m_w), where, for each well:

- `Ncp` is the number of centres (`n_centres`);
- `O_w` is the number of output types of the well (the producer's default `WOPR`, `WBHP`, `WWCT` gives 3);
- `m_w` is the well's input width: 12 features per perforated block, plus 1 for the time input.

Example: one producer `P1` with two perforated blocks and `n_centres = 200`. Then `m_w = 2 × 12 + 1 = 25`, `O_w = 3`, and the size is `200 × (3 + 25) = 5600`:

```toml
[[state.variables]]
name = "kernel_params"
size = 5600

[model_error]
name = "kernel_rbf"

[model_error.options]
schedule_file = "include/HISTORY.INC"
report_steps = [1, 2, 3, 4]
report_dates = ["2020-01-01", "2020-02-01", "2020-03-01", "2020-04-01"]
producers = ["P1"]
n_centres = 200
```

The options and their defaults are in the plugin's docstring (`uv run apex plugins`).

## Worked example: Brugge

Brugge has 30 wells. Its `nn_params` has 352,920 values, and the schedule has 20 report times (`report_steps = [1, 2, 3, 4, 5, 6, 10, 20, 23, 24, 25, 26, 27, 35, 36, 60, 80, 100, 126, 127]` in the published setup). The steps are: add `[[state.variables]]`, its prior and `[model_error]` as in step 2; run `uv run apex validate CONFIG` and fix what it refuses (restarts, `INIT`, `WBHP` in SUMMARY, `phases`); decide on localization as in step 3; then run the history match.

## Pitfalls

- **Wrong `size`.** Copy the parameter count from the `apex validate` message rather than computing it.
- **`WBHP` missing in SUMMARY.** It is needed for every listed well, even when `WBHP` is not observed.
- **No restarts with densities.** Without `RPTRST BASIC=2 DEN /` the residuals cannot be computed.
- **Adaptive localization without `unlocalized`.** It can switch θ off, and the parameters never move.
- **`report_steps` and observations out of step.** There must be one report time per observation time.
- **Predicting with `pg_lstm`.** The network has no output layer beyond the history; use `[prediction] physics_only = true`.
- **Truth with a model error.** A truth file for the model-error variable does not exist.

## Parity with the reference implementation

**The Brugge comparison's first iterations differ.** APEX's MEC + AdaLoc run on OPM Flow reduced the data mismatch from 1.04e9 to 5.4e8 in its first iteration; the reference implementation's published run went to 9.7e8, and then decreased steadily for 20 iterations. Two known differences explain it, not the case set-up:

- At the same λ, APEX's RLM-MAC step is √(N−1) ≈ 10× the reference implementation's: APEX scales the data anomalies by 1/√(N−1) and the reference implementation's localised branch does not (see the GIES notes in the [PET migration page](migration/pet_parity.md)). Recomputed from the reference run's saved prior forecast, observations and taper, the reference implementation's formula reproduces its iteration-1 increment exactly, and APEX's gives 10.1× it. Matching only the first step size does not match the later ones: as λ falls and fewer directions are damped, APEX's step grows relative to the reference's, from 1× (iteration 1) to 2.5× (iteration 3) and √102 ≈ 10.1× (iterations 16–20). To reproduce the published run, switch the scaling off:

  ```toml
  [method.strategy]
  name = "rlmmac"

  [method.strategy.options]
  scale_data_anomalies = false
  ```

- The reference implementation tapered only the first 60,048 of the 352,920 `nn_params` rows (its 3-D `GRID` taper defect, also in the [migration page](migration/pet_parity.md)); APEX tapers all of them, so its `nn_params` moved less. To reproduce the reference, set `adaptive_prior`'s parity option `tapered_rows = { nn_params = 60048 }`: the first 60,048 rows are tapered as a block of their own and the others are left unlocalized.

  ```toml
  [method.localization]
  name = "adaptive_prior"

  [method.localization.options]
  tapered_rows = { nn_params = 60048 }
  ```

Ported from the method author's Python implementation of the Brugge example (the parity references record its file's SHA-256); upstream PET has no counterpart.

| Reference implementation | APEX | Status | Tolerance | Notes |
|---|---|---|---|---|
| `LSTMWellModel.forward`, `get_nn_params`/`assign_nn_params` | `algorithms/model_error/lstm.py` (`WellNetwork`, `well_residuals`) | parity | 1e-6 × u (prior scale θ ~ N(0, 0.001²); measured 1e-7), 1e-4 × u (saturated gates; measured 3.4e-5) | NumPy forward pass in float32, torch's parameter layout and gate order. Case `mec_lstm_forward` (a producer and an injector, 20 report times, hidden size 20). The tolerances are float32 rounding in different summation orders: against a float64 evaluation, torch is within 6e-6 u and APEX within 3e-5 u in the saturated regime. |
| `ModelErrorProd` (schedule reading, `get_props_at_wells`, input sequences, `set_obs_ranges`) and `add_me_residual` | `simulation/model_error.py` (`well_schedules`, `CaseFiles`, `well_features`, `ModelErrorSimulator`), `workflows/model_error.py` (`model_error_models["pg_lstm"]`) | parity (opt-in) | features 1e-6 relative (measured 5.9e-8); residuals 1e-5 × u (measured 2.4e-7) | Case `mec_brugge_features`: the reference implementation's input sequences and residuals of all 30 Brugge wells on its Eclipse reference run, against APEX reading the same schedule and run (`tests/parity/test_mec_brugge.py`, opt-in: it needs the reference run's files); the block union and order match exactly, and the 30 networks have 352,920 parameters, the reference implementation's count. Differences: a general schedule walk (TSTEP/DATES; COMPDAT adds connections and WELOPEN sets a well's status, as in Eclipse; on Brugge's schedule, which re-lists every connection, this is the reference implementation's `rpt_idx`-th block, and the well status matches the reference implementation's for all 30 wells); SOIL read when the restart has it (the reference implementation then fails with an undefined name). **Defect in the reference implementation:** `forward` zeroes a shut well's outputs with `if not well_open[ts]`, but `initialize_lstm_models` stores a list of per-output flags there, and a non-empty list is always true, so residuals are never zeroed, also for rates of shut wells (data 0 with variance 1e-6). APEX's `shut_wells = "zero"` (default) zeroes them, as Luo (2026) says; `"ignore"` reproduces the published runs. |

## What to read next

- [Surrogate models](surrogates.md): forecasting with a surrogate while keeping the model error.
- [PET migration page](migration/pet_parity.md): the GIES notes and the taper defect behind the parity differences.
