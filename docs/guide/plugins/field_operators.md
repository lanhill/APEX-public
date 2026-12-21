---
audience: public
items:
  - plugin:field_operators:group_sum
---

# Field operators

A field operator turns a state field (for example gas saturation) into a small set of numbers by combining the values of many grid cells. APEX has one field operator today, `group_sum`.

## Goal

By the end of this page you will be able to:

- explain what `group_sum` computes,
- build the groups file it needs,
- set its two options, `field` and `groups_file`.

`group_sum` computes weighted sums of a field over groups of cells. Which groups and weights you define decides what you get:

- **A log:** each group is the set of cells along a well path, with weight 1 per cell.
- **A section map:** each group is a block of cells, with weight 1 / (the block's active cells). The weighted sum is then the block's mean.
- **A column map:** each group is a column of cells, with the cells' thickness as the weight. The sum is then the column's equivalent thickness.

## Prerequisites

- A run that produces the state field you want to reduce, such as `SGAS`.
- Knowledge of your grid's cell numbering: cells are numbered from 0, and on a structured grid the i index runs fastest.
- Python with NumPy, or any other tool that can write an `.npz` file.

## Where it fits in a configuration

`field_operators` is a plugin registry, not a configuration section. Do not write a `[field_operators]` section. You choose the plugin with `name = "group_sum"` in the section of the role that uses a field operator. The plugin then takes these options:

| Option | Type | Meaning |
| --- | --- | --- |
| `field` | string | The state field, for example `SGAS`. Required. |
| `groups_file` | path (string) | An `.npz` file that defines the groups and weights. Required. |

No other options are accepted, and neither option has a default, so you must set both. A misspelled or extra option is rejected.

## Steps

1. **Decide what each group is.** A well path, a block of the grid, or a column of cells.
2. **Choose the weights.**
   - Log: weight 1.
   - Mean over a block: 1 / (the block's active cells).
   - Column's equivalent thickness: the thickness of each cell.
3. **Write the groups file.** It is an `.npz` with three arrays, with one entry per cell of a group:
   - `cell`: the 0-based cell index (i fastest on a structured grid),
   - `group`: the index of the value this cell contributes to, counted from 0,
   - `weight`: the weight of this cell in that group.
4. **Set the options** in the section of the role that uses the operator: `name = "group_sum"`, `field` to the state field, and `groups_file` to the path of your `.npz`.

## Worked example: layer means of `SGAS`

Take a small structured grid of 4 × 3 × 2 cells (`nx`, `ny`, `nz`), all active. We want one value per layer: the mean `SGAS` of that layer. That gives two groups, with 12 cells each, so each weight is 1 / 12.

The cell index is `i + nx * (j + ny * k)`, because i runs fastest. Here that is simply cells 0–11 for the first layer and 12–23 for the second.

```python
import numpy as np

nx, ny, nz = 4, 3, 2
per_layer = nx * ny

cell = np.arange(nx * ny * nz)  # 0-based, i fastest
group = cell // per_layer  # 0 for the first layer, 1 for the second
weight = np.full(cell.shape, 1.0 / per_layer)  # 1 / active cells in the block

np.savez("groups.npz", cell=cell, group=group, weight=weight)
```

Then set the plugin's options as follows:

- `name = "group_sum"`
- `field = "SGAS"`
- `groups_file = "groups.npz"`

The operator returns two values, in group order: the mean `SGAS` of layer 0, then of layer 1.

To get a log instead, list only the cells the well path crosses, give each the weight 1, and use one group per log value. To get a column map, use one group per column and put each cell's thickness in `weight`.

## Pitfalls

- **Writing a `[field_operators]` section.** It is a registry, not a section. Choose the plugin with `name = "group_sum"` in its role's section.
- **Counting cells from 1.** `cell` is 0-based.
- **Getting the order wrong.** On a structured grid, i changes fastest, then j, then k.
- **Skipping a group index.** `group` is the index of the value, counted from 0, and every index must be used. With values 0 and 2 but no 1, the file is invalid.
- **Using the wrong weights.** A mean needs 1 / (the block's active cells). If inactive cells are in the block, count only the active ones. Weight 1 gives a plain sum, which is correct only for a log.
- **Forgetting that both options are required.** Neither `field` nor `groups_file` has a default.

## What to read next

Read the guide pages for the plugin registries that use field operators, and the configuration reference for the section where you set `name = "group_sum"`.
