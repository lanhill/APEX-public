---
audience: public
generated: reference
---

# Model error models: reference

Every one of these 2 items, with its options, as APEX's code defines them. Written from the code; the user guide teaches their use.

## `kernel_rbf`

Gaussian-RBF kernel residual models: one per well, or one per data type.

Select it with:

```toml
[model_error]
name = "kernel_rbf"
```

| option | type | default | description |
|---|---|---|---|
| `anchor` | string | member | `"member"` (default, paper 2's form: an anchor from member `j`'s own data, `alpha = anchor_b`) or `"random"` (paper 1's form: an anchor from any member, `alpha = max(exp(xi) K^T K, 1e-3)`). |
| `anchor_b` | number | 0.01 | `b` (paper 2's 0.01), positive. |
| `block_weights` | string | kh | `"kh"` (default): `sqrt(PERMX PERMY) DZ` per block, the connection factor's `k h` (its log term left out); `"equal"`. |
| `bound_scale_wbhp` | number | 0.05 | `"control_aware"`: each type's bound `c`, as `pg_lstm`'s, with its defaults. |
| `bound_scale_wbhp_injector` | number or null | | `"control_aware"`: each type's bound `c`, as `pg_lstm`'s, with its defaults. |
| `bound_scale_wopr` | number | 0.6931471805599453 | `"control_aware"`: each type's bound `c`, as `pg_lstm`'s, with its defaults. |
| `bound_scale_wwct` | number | 0.6931471805599453 | `"control_aware"`: each type's bound `c`, as `pg_lstm`'s, with its defaults. |
| `centre_rule` | string | knn | `"knn"` (default) or `"above_and_smallest"` (one base input: the `neighbours` nearest above and the `neighbours` smallest below, as an original implementation chose them). |
| `centres` | string | lhs | `"lhs"` (default) or `"linspace"` (evenly spaced, one base input; paper 1's), over the pooled standardized range widened by 10 %; or `centres_file`. |
| `centres_file` | string or null | | An `.npz` of each model's raw base coordinates (`(Ncp, n_base)`, keyed by the well's name or the data type), in place of a placement. |
| `correction` | string | additive | `"additive"` (default): `r = u k`. `"control_aware"`: the kernel sum `k` becomes the bounded shift `r' = c tanh(k)` of its type, and `y` is `pg_lstm`'s control-aware correction of the run's `g` (`ControlAwareTransform`: the deck's history controls, the producers' states, shut wells, the reachability check, the oil rate following the water cut in the mask). Well inputs only, with `output_scale = "none"` and without `observed`; on a deck simulator's runs. |
| `datatypes` | array | [] | The data types modelled with `inputs = "state"`. |
| `fallback` | boolean | true | When a well's median `max_i K / mean_i K` at the initialization is below the threshold (2), every well falls back to `"well_block_means"` (with `fallback`; the allocated parameters keep their size, the unused scale rows stay 0). |
| `fix_beta` | boolean | false | Keep the scales at one shared draw, out of the state (only `c` is estimated). |
| `floor_tolerance` | number | 0.001 | `"control_aware"`: as `pg_lstm`'s, with its defaults. |
| `init_layout` | string | interleaved | `"interleaved"` (default): the anchor's kernel pairs the scales with the centres as `interleaved` does, as an original implementation did; `"consistent"`: the pairing the forecast uses. |
| `initial` | string | anchor | `"anchor"` (default) fits `c0` by the anchors; `"prior"` keeps the configured prior's draw of `c` (the analytic test). |
| `initial_schedule_file` | string or null | | The wells, as `pg_lstm`'s (well modes). |
| `injector_data` | array | ["WBHP"] | The wells, as `pg_lstm`'s (well modes). |
| `injectors` | array | [] | The wells, as `pg_lstm`'s (well modes). |
| `input_size` | integer | 0 | The width of the simulator's input rows (`inputs = "state"`). |
| `inputs` | string | well_blocks | `"well_blocks"` (default): `pg_lstm`'s feature vector of the well at the datum's report time (every feature at every block the well perforates at any report time, 0 where not perforated then); `"well_block_means"` (also the locality fallback): the features averaged over the blocks open at that time, weighted by `block_weights`; `"state"`: the simulator's per-datum input rows (`ModelErrorInputs`; analytic simulators), one model per type of `datatypes`. |
| `lags` | integer | 0 | Append the features of the `lags` previous report times (0 before the first). |
| `locality_threshold` | number | 2.0 | When a well's median `max_i K / mean_i K` at the initialization is below the threshold (2), every well falls back to `"well_block_means"` (with `fallback`; the allocated parameters keep their size, the unused scale rows stay 0). |
| `mask` | boolean | true | Declare each model's data to the localization (`MaskingModel`): a well's parameters act on its own data, output `k`'s weights on output `k` only. |
| `n_centres` | integer | 200 | `Ncp` per model. |
| `neighbours` | integer | 10 | `K` of the data coordinates' kNN (paper 2's 10; paper 1's 20). |
| `observed` | boolean | false | Append the observed datum (the papers' form) and the simulated value as inputs (off by default). Their centre coordinates are the mean over the `neighbours` nearest ensemble-mean data (paper 2's kNN), per output. `observed` is refused when the run holds data out (`[validation]`): the held-out data would be inputs of their own forecasts. |
| `output_scale` | string | observed | `"observed"` (default): `u = 0.9999 max d_obs` per well and type (or type), `pg_lstm`'s; `"none"`: `u = 1` (the papers'). |
| `phases` | array | ["oil", "water"] | The wells, as `pg_lstm`'s (well modes). |
| `producer_data` | array | ["WOPR", "WBHP", "WWCT"] | The wells, as `pg_lstm`'s (well modes). |
| `producers` | array | [] | The wells, as `pg_lstm`'s (well modes). |
| `reach_sigmas` | number | 3.0 | `"control_aware"`: as `pg_lstm`'s, with its defaults. |
| `report_dates` | array | [] | The ISO date of each report step (well modes; required): data are placed at their report time by these, and every run's own dates are checked against them. |
| `report_steps` | array | [] | The wells, as `pg_lstm`'s (well modes). |
| `scales` | string | per_axis | `"per_axis"` (default, the papers') or `"per_centre"` (one per centre). |
| `schedule_file` | string or null | | The wells, as `pg_lstm`'s (well modes). |
| `shut_wells` | string | zero | `"zero"` (default) or `"ignore"`, as `pg_lstm`'s. |
| `simulated` | boolean | false | Append the observed datum (the papers' form) and the simulated value as inputs (off by default). Their centre coordinates are the mean over the `neighbours` nearest ensemble-mean data (paper 2's kNN), per output. `observed` is refused when the run holds data out (`[validation]`): the held-out data would be inputs of their own forecasts. |
| `standardize` | boolean | true | Standardize each input by the ensemble-mean inputs' mean and standard deviation. |
| `start_clip` | number | 0.99 | `"control_aware"`: `rho` in `(0, 1)`; the start fits each anchor's `k = artanh(r' / c)` with <code>&#124;r' / c&#124;</code> clipped to `rho` (0.99: <code>&#124;k&#124; &lt;= 2.65</code>), where `r'` reproduces the member's observation from its own `g`. |
| `state_variable` | string | kernel_params | The state variable holding `eta`. |
| `target_tolerance` | number | 0.001 | `"control_aware"`: as `pg_lstm`'s, with its defaults. |
| `time_input` | boolean | true | Append the normalized report index `(tau + 1) / n_steps` (well modes). |

## `pg_lstm`

Physics-guided LSTM well residual models, one per well.

Select it with:

```toml
[model_error]
name = "pg_lstm"
```

| option | type | default | description |
|---|---|---|---|
| `aggregate_donors` | array | [] | `"aggregate_shuffled"`: each well's donor, one name per well in `producers` then `injectors` order; a well of the same kind, never the well itself, each used once within its kind (a derangement). Needed by, and only taken with, that input. |
| `architecture` | string | per_well | `"per_well"` (default, the method's): one network per well with one output layer per report time. `"shared"` (revision 13): one network per kind of well (producers, injectors), shared over that kind's wells and over the report times, with one output layer per data type; it takes `inputs` `"aggregate"`, `"aggregate_noise"` or `"aggregate_shuffled"` only. `"independent"`: no network, `theta` one latent per corrected datum (wells in order, then report time, then output), `z = 2 sigma(theta) - 1`; its state variable must be in the localization's `frozen` list. `"constant"`: no network, one latent per well and output, the same at every report time, updated. The latent architectures take no inputs (no `inputs`, `inputs_statistics_file` or `save_inputs`; `hidden_size` and `cell` are ignored). |
| `bound_scale_wbhp` | number | 0.05 | `"control_aware"`: the bound `c` of each type's shift `r' = c (2 s - 1)`: on the logit scale of the liquid rate's share of its target (`WOPR` at the floor) and of the water cut (`ln 2` each, odds at most doubled or halved), on the log scale of the BHP above its floor (`0.05`, about +-5 %; an injector's above 0). |
| `bound_scale_wbhp_injector` | number or null | | `"control_aware"`: the injectors' WBHP bound (revision 13); unset (default), `bound_scale_wbhp` bounds both kinds, set, `bound_scale_wbhp` the producers' only. |
| `bound_scale_wopr` | number | 0.6931471805599453 | `"control_aware"`: the bound `c` of each type's shift `r' = c (2 s - 1)`: on the logit scale of the liquid rate's share of its target (`WOPR` at the floor) and of the water cut (`ln 2` each, odds at most doubled or halved), on the log scale of the BHP above its floor (`0.05`, about +-5 %; an injector's above 0). |
| `bound_scale_wwct` | number | 0.6931471805599453 | `"control_aware"`: the bound `c` of each type's shift `r' = c (2 s - 1)`: on the logit scale of the liquid rate's share of its target (`WOPR` at the floor) and of the water cut (`ln 2` each, odds at most doubled or halved), on the log scale of the BHP above its floor (`0.05`, about +-5 %; an injector's above 0). |
| `causal_mask` | boolean | false | Declare the network's structure to the run's localization (`MaskingModel`): a well's LSTM acts on its own outputs at every report time, report time `t`'s output layer (each output's row and bias) on that output at `t` only. Needs `adaptive_prior`; `nn_params` in its `unlocalized` list gives the mask alone. |
| `cell` | string | lstm | The recurrent layer: `"lstm"` (default, the PG-LSTM) or `"gru"` (a GRU of the same hidden size and the same output layers; `3H(I + H) + 6H + L(OH + O)` parameters per well), a baseline of the MEC revision (comment C6). |
| `correction` | string | additive | `"additive"` (default, the method's): `y = g + u (2 s - 1)`. `"control_aware"` (`bounded`): bounded corrections by each producer's active control, read from the simulated BHP against the floor; a history producer's liquid-rate target and BHP floor come from the schedule (`WCONHIST` under `WHISTCTL LRAT`, the default 1 atm limit), the deck's unit system and `WHISTCTL` from its template; the stored residual is `y - g`. A shut producer's rates are left as simulated whatever `shut_wells` says (its BHP, measured, is corrected). Needs `schedule_file`, a deck simulator (`opm_flow`, `eclipse`) whose summary holds every producer's `WOPR`, `WWCT` and `WBHP`, producers' data among those and injectors' `WBHP` only. A member cannot switch control: where `g` and the truth differ in their active control, that model error is not corrected. |
| `floor_tolerance` | number | 0.001 | `"control_aware"`: a producer is at its floor `F` when <code>&#124;g&#95;bhp - F&#124; &lt;= floor&#95;tolerance F</code> (default `1e-3`). |
| `hidden_size` | integer or null | | LSTM hidden size (default 20, or 6 with `architecture = "shared"`). |
| `initial_schedule_file` | string or null | | Schedule text read before `schedule_file`: the deck's own SCHEDULE keywords before its included history (e.g. a first COMPDAT), if any. |
| `injector_data` | array | ["WBHP"] | Their data types, e.g. `["WOPR", "WBHP", "WWCT"]` and `["WBHP"]`. |
| `injectors` | array | [] | Well names. |
| `inputs` | string | physics | The networks' inputs (the MEC revision's controls, comments C2 and C4): `"physics"` (default) the Peaceman features at the perforated blocks; `"standardized"` the same features standardized per slot, `(x - mean) / std` with the slot's mean and std from `inputs_statistics_file`, 0 where the well's layout leaves the block unperforated (or it is inactive) and in a slot constant over the prior (std within `CONSTANT_RTOL` of its mean), so the network's input layer sees values of order 1 rather than raw units; not with gas in `phases`; `"noise"` seeded Gaussian values of the physics inputs' size, identical for every member (so `r` depends on `theta` alone, with as many parameters), a static slot (`DX`... `PORO`) one value per well and slot, a dynamic slot one per report time, each slot's mean and std from `inputs_statistics_file`; `"shuffled"` the physics inputs with the report times in a fixed seeded permutation per well; `"time"` a ramp in every slot with that slot's physics mean and std over the report times (the physics inputs' size and scale, one effective input); `"own"` the well's own simulated outputs (its `producer_data` or `injector_data` from the summary; a deck's run only), standardized by the prior's and scaled to the well's median physics-slot std. `"standardized"`, `"noise"`, `"time"` and `"own"` read `inputs_statistics_file`; `"physics"` stays raw, as the method's. With `architecture = "shared"` (revision 13): `"aggregate"` the 7 well-level physics aggregates of `aggregate` standardized per kind of well (`inputs_statistics_file`'s `aggregate:<kind>:mean` and `:std`), 0 where the well has no open block, then the time features and the open flag; `"aggregate_noise"` the aggregates replaced by seeded standard normal values, identical for every member (the static slots 5 and 6 one draw per well, the others one per well and report time), 0 where the well has no open block; `"aggregate_shuffled"` each well's aggregates taken from its donor in `aggregate_donors` (the same member's). Oil-water decks only. |
| `inputs_seed` | integer | 0 | The seed of `"noise"`, `"shuffled"` and `"aggregate_noise"` (default 0). |
| `inputs_statistics_file` | string or null | | The statistics of a run of the prior with `save_inputs`, an `.npz` of `<well>:mean` and `<well>:std` (each the physics inputs' size) and, for `"own"`, `<well>:own_mean` and `<well>:own_std` (each the well's outputs'), as `apex.services.model_error_inputs.write_input_statistics` writes them; for the aggregate inputs `aggregate:<kind>:mean` and `aggregate:<kind>:std` (7 values each, `write_aggregate_input_statistics`). |
| `phases` | array | ["oil", "water"] | The deck's phases, one or more of oil, water and gas: they set the dynamic features, each phase's density and saturation (`feature_names`; without oil, its density and saturation are 0). |
| `producer_data` | array | ["WOPR", "WBHP", "WWCT"] | Their data types, e.g. `["WOPR", "WBHP", "WWCT"]` and `["WBHP"]`. |
| `producers` | array | [] | Well names. |
| `reach_sigmas` | number | 3.0 | `"control_aware"`: an observation outside its bounds (which no corrected value can reach) by more than this many of its standard deviations is refused; one within them (noise, e.g. a BHP a little below the floor) is counted in a warning (default 3). |
| `report_dates` | array | [] | The ISO date of each report step, in order. Needed by `causal_mask` and `save_inputs`, which must place a datum at its report step before any run; every case's own report dates are checked against them. |
| `report_steps` | array | [] | 1-based report steps of the network's report times (the observation times). |
| `save_inputs` | boolean | false | Also answer the inputs, `MEC:X<j>:<well>` at each report date (feature `j` of the well's inputs), saved with the residuals: a run of the prior gives a per-step prior's sequential pass its inputs. |
| `schedule_file` | string or null | | The history schedule: one COMPDAT, WCONHIST and WCONINJH block per report step. Left out on a simulator whose wells come from its own input (`WellLayout`: GEOS), which then needs `report_dates`. |
| `shut_wells` | string | zero | `"zero"` (Luo 2026): no residual while a well is shut (WBHP excepted); `"ignore"`: residuals at every report time, as the original implementation computed them. |
| `state_variable` | string | nn_params | The state variable holding the parameters of every well's network, producers then injectors, each in torch's layout. |
| `target_tolerance` | number | 0.001 | `"control_aware"`: a producer above its floor is on its target `T` when its simulated liquid rate is within `target_tolerance T` of it (default `1e-3`); one in neither state has its rates left as simulated (counted in the log). |
| `time_origin` | string or null | | The ISO date the aggregate inputs' time features count years from (the deck's `START`); needed by, and only taken with, the aggregate inputs. |
