---
audience: public
generated: reference
---

# Surrogate designs: reference

Every one of these 6 items, with its options, as APEX's code defines them. Written from the code; the user guide teaches their use.

## `file`

Columns of a stored ensemble, of the state or of controls (`ensemble_file`).

Select it in a surrogate build's configuration (`apex surrogate build`) with:

```toml
[design]
plan = "file"
```


## `lhs`

A Latin hypercube over the state or an optimization's controls (`[design.box]`).

Select it in a surrogate build's configuration (`apex surrogate build`) with:

```toml
[design]
plan = "lhs"
```


## `prior`

Draws from the case's prior generators, so fields keep their geostatistics.

Select it in a surrogate build's configuration (`apex surrogate build`) with:

```toml
[design]
plan = "prior"
```


## `run`

The forecasts a history-matching run already holds (`run_dir`): no simulator runs.

Select it in a surrogate build's configuration (`apex surrogate build`) with:

```toml
[design]
plan = "run"
```


## `snapshots`

Runs chosen by id from a build's `snapshots.npz` (`snapshots_file`): no runs.

Select it in a surrogate build's configuration (`apex surrogate build`) with:

```toml
[design]
plan = "snapshots"
```


## `store`

The runs a run store holds of the case's stack (`store_dir`): no runs.

Select it in a surrogate build's configuration (`apex surrogate build`) with:

```toml
[design]
plan = "store"
```
