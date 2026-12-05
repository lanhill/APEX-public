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
| `centre_rule` | string | knn | `"knn"` (default) or `"above_and_smallest"` (one base input: the `neighbours` nearest above and the `neighbours` smallest below, as an original implementation chose them). |
| `centres` | string | lhs | `"lhs"` (default) or `"linspace"` (evenly spaced, one base input; paper 1's), over the pooled standardized range widened by 10 %; or `centres_file`. |
| `centres_file` | string or null | | An `.npz` of each model's raw base coordinates (`(Ncp, n_base)`, keyed by the well's name or the data type), in place of a placement. |
| `datatypes` | array | [] | The data types modelled with `inputs = "state"`. |
| `fallback` | boolean | true | When a well's median `max_i K / mean_i K` at the initialization is below the threshold (2), every well falls back to `"well_block_means"` (with `fallback`; the allocated parameters keep their size, the unused scale rows stay 0). |
| `fix_beta` | boolean | false | Keep the scales at one shared draw, out of the state (only `c` is estimated). |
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
| `report_dates` | array | [] | The ISO date of each report step (well modes; required): data are placed at their report time by these, and every run's own dates are checked against them. |
| `report_steps` | array | [] | The wells, as `pg_lstm`'s (well modes). |
| `scales` | string | per_axis | `"per_axis"` (default, the papers') or `"per_centre"` (one per centre). |
| `schedule_file` | string or null | | The wells, as `pg_lstm`'s (well modes). |
| `shut_wells` | string | zero | `"zero"` (default) or `"ignore"`, as `pg_lstm`'s. |
| `simulated` | boolean | false | Append the observed datum (the papers' form) and the simulated value as inputs (off by default). Their centre coordinates are the mean over the `neighbours` nearest ensemble-mean data (paper 2's kNN), per output. `observed` is refused when the run holds data out (`[validation]`): the held-out data would be inputs of their own forecasts. |
| `standardize` | boolean | true | Standardize each input by the ensemble-mean inputs' mean and standard deviation. |
| `state_variable` | string | kernel_params | The state variable holding `eta`. |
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
| `causal_mask` | boolean | false | Declare the network's structure to the run's localization (`MaskingModel`): a well's LSTM acts on its own outputs at every report time, report time `t`'s output layer (each output's row and bias) on that output at `t` only. Needs `adaptive_prior`; `nn_params` in its `unlocalized` list gives the mask alone. |
| `cell` | string | lstm | The recurrent layer: `"lstm"` (default, the PG-LSTM) or `"gru"` (a GRU of the same hidden size and the same output layers; `3H(I + H) + 6H + L(OH + O)` parameters per well), a baseline of the MEC revision (comment C6). |
| `hidden_size` | integer | 20 | LSTM hidden size. |
| `initial_schedule_file` | string or null | | Schedule text read before `schedule_file`: the deck's own SCHEDULE keywords before its included history (e.g. a first COMPDAT), if any. |
| `injector_data` | array | ["WBHP"] | Their data types, e.g. `["WOPR", "WBHP", "WWCT"]` and `["WBHP"]`. |
| `injectors` | array | [] | Well names. |
| `inputs` | string | physics | The networks' inputs (the MEC revision's controls, comments C2 and C4): `"physics"` (default) the Peaceman features at the perforated blocks; `"noise"` seeded Gaussian values of the physics inputs' size, identical for every member (so `r` depends on `theta` alone, with as many parameters), a static slot (`DX`... `PORO`) one value per well and slot, a dynamic slot one per report time, each slot's mean and std from `inputs_statistics_file`; `"shuffled"` the physics inputs with the report times in a fixed seeded permutation per well; `"time"` a ramp in every slot with that slot's physics mean and std over the report times (the physics inputs' size and scale, one effective input); `"own"` the well's own simulated outputs (its `producer_data` or `injector_data` from the summary; a deck's run only), standardized by the prior's and scaled to the well's median physics-slot std. `"noise"`, `"time"` and `"own"` read `inputs_statistics_file`; the physics inputs stay raw, as the method's. |
| `inputs_seed` | integer | 0 | The seed of `"noise"` and `"shuffled"` (default 0). |
| `inputs_statistics_file` | string or null | | The statistics of a run of the prior with `save_inputs`, an `.npz` of `<well>:mean` and `<well>:std` (each the physics inputs' size) and, for `"own"`, `<well>:own_mean` and `<well>:own_std` (each the well's outputs'), as `apex.services.model_error_inputs.write_input_statistics` writes them. |
| `phases` | array | ["oil", "water"] | The deck's phases, one or more of oil, water and gas: they set the dynamic features, each phase's density and saturation (`feature_names`; without oil, its density and saturation are 0). |
| `producer_data` | array | ["WOPR", "WBHP", "WWCT"] | Their data types, e.g. `["WOPR", "WBHP", "WWCT"]` and `["WBHP"]`. |
| `producers` | array | [] | Well names. |
| `report_dates` | array | [] | The ISO date of each report step, in order. Needed by `causal_mask` and `save_inputs`, which must place a datum at its report step before any run; every case's own report dates are checked against them. |
| `report_steps` | array | [] | 1-based report steps of the network's report times (the observation times). |
| `save_inputs` | boolean | false | Also answer the inputs, `MEC:X<j>:<well>` at each report date (feature `j` of the well's inputs), saved with the residuals: a run of the prior gives a per-step prior's sequential pass its inputs. |
| `schedule_file` | string or null | | The history schedule: one COMPDAT, WCONHIST and WCONINJH block per report step. Left out on a simulator whose wells come from its own input (`WellLayout`: GEOS), which then needs `report_dates`. |
| `shut_wells` | string | zero | `"zero"` (Luo 2026): no residual while a well is shut (WBHP excepted); `"ignore"`: residuals at every report time, as the original implementation computed them. |
| `state_variable` | string | nn_params | The state variable holding the parameters of every well's network, producers then injectors, each in torch's layout. |
