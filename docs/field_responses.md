---
audience: public
---

# Logs and maps as data

## Goal

History matching usually compares well rates and pressures. Some data are instead a picture of the reservoir at one date: a saturation log along a monitoring well, or a map of a CO₂ plume. By the end of this page you can give APEX such data and have it computed from the fields the simulator writes, such as the gas saturation of every cell. The section that does this is `[[field_responses]]`.

## Prerequisites

- A working history match configuration with a simulator case.
- Observed values for the log or map, saved as a `.npy` file (step 1 shows how to write one).
- A way to say which cells make up each observed value (the groups file, step 2).
- For a forecast with a surrogate: a [surrogate](surrogates.md) plugin that predicts fields.

## Steps

### 1. Name the datatype twice

`[[observations.fields]]` holds the observed values, and `[[field_responses]]` says how to compute them from a run. Both use the same `datatype`:

```toml
[[observations.fields]]
time = "2030-01-01"
datatype = "plume_map"
file = "plume_map.npy"       # the observed values, one per group
variance = 0.0025

[[field_responses]]
datatype = "plume_map"
operator = "group_sum"
field = "SGAS"
options = { groups_file = "blocks.npz" }
```

The `.npy` file is a one-dimensional NumPy array with one observed value per group, in group order (group 0 first). Save your measurements like this:

```python
import numpy as np

observed = np.array([0.0, 0.1, 0.35, 0.6])  # replace with your measured values, one per group
np.save("plume_map.npy", observed)
```

### 2. The operator `group_sum`: describe the groups

The operator `group_sum` computes each observed value as a weighted sum of the field over a group of cells. The groups are in an `.npz` file with three arrays of equal length, one entry per cell of a group:

| Array | Meaning |
|---|---|
| `cell` | The cell, counted from 0. On a structured grid i varies fastest, then j, then k, and inactive cells are counted. |
| `group` | Which observed value it belongs to, from 0, with no number left out. |
| `weight` | The cell's weight in the sum. |

The weights decide what the value means:

| Data | Groups | Weight |
|---|---|---|
| Saturation log | one cell each | 1 |
| Mean over a block | the block's active cells | 1 / (number of them) |
| Column gas height | the column's active cells | the cell's thickness |

The weights are the same for every member. For a gas volume per area, which also needs the porosity, multiply the thickness by a fixed porosity; a porosity that varies between members cannot be used.

### 3. Make the simulator write the field

The simulator must write the field at each observed time. Configure it to write the field at exactly the observed times; a run that ends before an observed time fails as that member. `apex validate` checks the deck's dates before anything runs. Give it your configuration file:

```bash
uv run apex validate config.toml
```

Times in seconds work too, but are not checked against the deck.

## Worked example: a saturation log

This makes the groups file for a log along column (5, 5) of a 10 × 10 × 20 grid. Each layer is its own group with weight 1:

```python
import numpy as np

nx, ny, nz = 10, 10, 20
i, j = 5, 5  # counted from 0
cell = i + nx * (j + ny * np.arange(nz))
np.savez("log.npz", cell=cell, group=np.arange(nz), weight=np.ones(nz))
```

Point `groups_file = "log.npz"` at it in `[[field_responses]]`, and save the observed log as above with 20 values, one per layer, for each time:

```python
import numpy as np

np.save("log_2030.npy", np.linspace(0.0, 0.5, 20))  # replace with the measured log
```

## Inactive cells and failed members

Leave inactive cells out of the groups: they hold no value and would count as zero saturation, so a member whose group has one fails. Some decks switch cells off member by member, for example with `MINPV`. Then only the members concerned fail. Because `cell` counts inactive cells, removing them from the groups does not shift the other numbers.

With a surrogate this holds for the simulator's runs only. A surrogate also predicts a value in a cell that the simulator would have switched off, so such a member does not fail. Leave cells that may be switched off out of the groups.

A run that ends before an observed time fails as that member alone.

## What is refused

- **A map observed in part.** Every group must have an observed value at each time.
- **A datatype computed twice,** by the simulator or `[geophysics]` as well.
- **Fidelity levels and the adjoint update.** Coarse levels have other cells, and the data have no gradients.
- **With a surrogate, a name clash:** if the observations' file also holds a single-valued datatype with the same name as a map (say a well rate `plume_map` next to the map `plume_map`), the surrogate check, which matches data by name, cannot tell them apart. Rename one of them.
- **Export to ERT,** whose forward model would not compute the data.

## Forecasting with a surrogate

A surrogate can forecast such data too. It learns the field in every cell, and the same operator computes the data from its prediction.

Before a surrogate may be used in a history match, it must pass a *gate*: a comparison of the surrogate's output with the simulator's, in units of the observation errors. For logs and maps this comparison is made on each map, at each observed time. The field itself is measured and reported, but not required: the history match only sees the data computed from it. To require the field as well, list it among the case's fields.

To build the surrogate, follow [surrogates](surrogates.md). Afterwards, point the history match's `[surrogate]` section at the model, as described there.

What happens when you change the configuration afterwards:

| Situation | What APEX does | What you do |
|---|---|---|
| You change the groups and build again | No new simulator runs; the stored runs are gated on the new map. | Make sure no group reads a cell that was inactive in those runs; such groups are refused. Runs made by an earlier version of APEX did not record their inactive cells, so a warning asks you to check the groups yourself. |
| A history match uses a map the model was never compared on (its own build passed its gate) | Refused until the model has been compared on that map. | Build again as above, or run `apex surrogate check` (below). |
| The model failed its gate at build | Refused for every map. | Build again from the new case; the stored runs are reused. |
| The history match uses smaller observation errors than the model was gated with | Refused if the recorded error does not pass at the new, smaller error. | Run a check against the new configuration. |
| A case with no well data | Works with a surrogate that predicts only fields. | Nothing. |

### Checking a model on new maps

`apex surrogate check` compares the model with the simulator on the maps of a new configuration. It makes a few simulator runs. Run `uv run apex surrogate check --help` for the arguments. The flags that matter here:

- `--against`: the configuration to check the model against; its maps are the ones compared.
- `--runs`: how many simulator runs the check makes.
- `--seed`: the random seed of the draw of those runs.
- `--iteration`: which iteration's ensemble the check draws from.
- `--min-inside`: the share of the successful runs that must fall inside the surrogate's domain (the region of parameter values it was built over) for the check to count. The default is 0.8, that is 80 %.

How results are kept:

1. If the model fails on one map, it can still be used with other maps it has passed on.
2. A failure on a map stands until a newer check passes on that same map.
3. A check with too small a share of runs inside the domain can fail a map, but not clear it. While such a check is the model's newest, the model is refused for every map. Run it again with a lower `--min-inside`, or with another `--seed` if the draw was unlucky.
4. Repeat a check unchanged (same `--against`, `--runs`, `--seed`, `--iteration`) and its stored runs are judged again; only runs an interrupted check did not make are simulated. Change one of these and new runs are made.

A low `--min-inside` lets a check with few runs inside the domain clear a map, so the pass rests on those few runs: use it only when you accept that. If the prior often leaves the domain, build the surrogate over a wider design.

### Observation errors, with an example

The gate records how far off the model was on each map. Suppose the model was gated with an observation error of 0.05 and your history match uses 0.05 and 0.03 for two datatypes. The model is accepted only if its recorded error passes at the smallest, 0.03. If it does not, it is refused until a check against the new configuration passes. What passes is set by the `sigma_ratio` the model was gated or checked with; a tighter `sigma_ratio` in the history match's `[surrogate]` applies to the checks made during the run.

## Pitfalls

- Counting cells from 1 instead of 0, or forgetting that inactive cells are counted in `cell`.
- Leaving a group number out: groups must run from 0 with no gaps.
- Letting the porosity vary between members in a weight; use a fixed porosity.
- Observing a map at one time but not all of its groups.
- Reusing a datatype name for a map and a single-valued datum.
- Putting cells that may be switched off (for example by `MINPV`) in a group when a surrogate forecasts.
- Reading `--min-inside` as a number of runs: it is a share between 0 and 1.

## What to read next

- [Surrogates](surrogates.md): building, gating and checking a surrogate model.
