---
audience: public
generated: reference
---

# Configuring optimization: reference

Every one of these 11 items, with its options, as APEX's code defines them. Written from the code; the user guide teaches their use.

## `optimization:controls`

`[controls]`: the variables and the model realizations of robust optimization.

| option | type | default | description |
|---|---|---|---|
| `realizations` | integer | 1 | Model realizations (PET's num_models) the objective averages. |
| `variables` | array | required | |

**`ControlVariable`**: `[[controls.variables]]`: one named block of controls.

| option | type | default | description |
|---|---|---|---|
| `initial` | number or array | required | Initial value(s) of the block. |
| `lower` | number or null | | Lower bound of every value. |
| `name` | string | required | |
| `upper` | number or null | | Upper bound of every value. |
| `variance` | number or null | | Initial perturbation variance (needed by the ensemble optimizers). |

## `optimization:execution`

Where the simulations run (with [simulator]).

| option | type | default | description |
|---|---|---|---|
| `diagnostics` | object or null | | Per-plugin diagnostics switches (name = true/false, max_mb, every); they override [output] diagnostics for this plugin. |
| `name` | string | required | |
| `options` | object | | |

## `optimization:model`

`[model]`: what every simulation reads besides the controls.

| option | type | default | description |
|---|---|---|---|
| `realizations_file` | string or null | | An .npz of model arrays (n_values, n_realizations) by name, e.g. permx: column r goes into the simulations of realization r (robust optimization; sets [controls] realizations). |

## `optimization:objective`

The objective: one plugin (a scalar one, or one that returns several, such as the test problem zdt1). Give either this or [[objectives]].

| option | type | default | description |
|---|---|---|---|
| `diagnostics` | object or null | | Per-plugin diagnostics switches (name = true/false, max_mb, every); they override [output] diagnostics for this plugin. |
| `name` | string | required | |
| `options` | object | | |

## `optimization:objectives`

Several scalar objectives optimized together (e.g. by nsga2): each a plugin with options and an optional label. Response objectives share one simulation per member.


## `optimization:optimization`

`[optimization]`: identity and reproducibility.

| option | type | default | description |
|---|---|---|---|
| `final_ensemble` | boolean | false | On request (false by default: plain runs pay its runs only when asked; the user may change the default later), at the end, evaluate the objective over an ensemble around the final optimum and record its mean and std (result.json's final_ensemble): an ensemble optimizer's members (EnOpt: its last ensemble if the last iteration failed, else one drawn around the final iterate with its covariance (the failed iteration's only if its centre is the final iterate, so not under Nesterov momentum; it may carry a resampling-shrunk covariance); member i on model i // (ne / n_r), ne a multiple of n_r), SmcOpt's particles, a population optimizer's final population on every realization. With a simulator, up to one run per member (the plan counts them). A run with [surrogate] uses that section's final_ensemble_check instead. Optimizers without an ensemble record none. |
| `name` | string | required | |
| `output_dir` | string or null | | Run directory; default `runs/<name>` next to the config. |
| `seed` | integer | required | Root seed of the perturbations' random stream. |

## `optimization:optimizer`

A registry name plus keyword options for its factory.

`diagnostics`, for plugins that produce diagnostics (the method, its
strategy and localization), switches this plugin's items on or off and **overrides**
`[output] diagnostics` for it: `{ taper = true }` saves the taper even if
`[output]` does not list it, `{ taper = false }` suppresses it even if it does.
`max_mb` and `every` override `[output] diagnostics_max_mb` and
`diagnostics_every` for this plugin. The run logs the resulting plan and warns when
a plugin switch contradicts `[output]`.

| option | type | default | description |
|---|---|---|---|
| `diagnostics` | object or null | | Per-plugin diagnostics switches (name = true/false, max_mb, every); they override [output] diagnostics for this plugin. |
| `name` | string | required | |
| `options` | object | | |

## `optimization:output`

`[output]`: what an optimization keeps besides its history.

| option | type | default | description |
|---|---|---|---|
| `keep_simulations` | string | failed | Simulation folders kept in simulations/: all, the failed ones, or none. |

## `optimization:parameterizations`

Maps from the controls to what the simulator reads, applied in order (control_schedule, control_scaling, ...); none: the controls are passed as is.


## `optimization:simulator`

The simulator of a response objective such as npv.

| option | type | default | description |
|---|---|---|---|
| `diagnostics` | object or null | | Per-plugin diagnostics switches (name = true/false, max_mb, every); they override [output] diagnostics for this plugin. |
| `name` | string | required | |
| `options` | object | | |

## `optimization:surrogate`

Evaluations by a fitted surrogate, checked by the simulator.

| option | type | default | description |
|---|---|---|---|
| `check_every` | integer | 0 | Accepted steps whose controls are also evaluated by the simulator and gated (every check_every-th: steps k, 2k, ...); 0, the default: none, the optimum alone is evaluated by the simulator and compared with the surrogate's value (optimum_check). Needed by refit. |
| `final_ensemble_check` | boolean | true | At the end, also evaluate the ensemble around the final optimum by the surrogate and by the simulator ([optimization] final_ensemble's ensemble: member i on model i // (ne / n_r), ne a multiple of n_r), and report both sides' mean and std and their paired differences. Costs one simulator run per member not already in the journal (the plan counts them). Optimizers without an ensemble, and vector objectives, check the optimum only. |
| `max_evaluations` | integer | 50000 | The run's bound on surrogate evaluations (one per control vector and realization). |
| `model_file` | string | required | The surrogate's manifest (`.json`, its arrays beside it), e.g. `runs/<build>/model/surrogate.json`. |
| `on_check_failure` | string | stop | A check that fails: `stop` the optimization at its last checkpoint (resumable); or start it again with the `simulator` for every evaluation (the plain run with the same seed; the evaluations already simulated are reused). |
| `optimum_tolerance` | number or null | | The largest relative difference \|surrogate - simulator\| / \|simulator\| accepted, for the optimum's value and for the final ensemble's mean (both must pass; the paired std and worst are reported, not judged; result.json's surrogate.optimum_check); exceeded, a warning and passed = false (the reported optimum stays the simulator's). None: reported, not judged. |
| `outside` | string | stop | Controls outside the surrogate's validated domain: `stop` the optimization, evaluate them by the `simulator` (recorded as such), or evaluate them by the `surrogate` anyway (an explicit choice to extrapolate: logged at every batch, marked in the journal and counted in the result, as in history matching). |
| `refit` | boolean | false | Refit the surrogate after each simulated iteration's accepted step, through its plugin, from the simulator's rows of the run's journal (never the surrogate's own), as `refit_rows` says; the refit has no held-out runs, the checks of the steps it takes gate it: needs 1 <= `check_every` <= `simulate_every` - 1. |
| `refit_rows` | string | all | What a refit is fitted on: `all`, the model's own build runs and every simulator row of the run so far; `latest`, only the simulator rows since the previous refit (a local model around the iterate). |
| `relative` | object | | The checks' relative tolerances by kind of quantity (pressure, rate, plume, mass, other): may only tighten the model's own gate. |
| `simulate_every` | integer | 0 | Iterations evaluated wholly by the simulator: the first and every j-th after it (j = simulate_every: iterations 1, 1 + j, 1 + 2j, ...), their perturbation ensemble, trial points and the iterate's value; the surrogate answers in between. 0: the surrogate answers every iteration. Needs `outside = "simulator"`. Optimizers whose only objective value carried between iterations is the iterate's (EnOpt). |
| `workers` | integer or null | | Local worker processes for the surrogate's evaluations; none: in this process (serial). |
