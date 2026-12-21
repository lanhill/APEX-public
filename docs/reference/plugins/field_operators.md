---
audience: public
generated: reference
---

# Field operators: reference

This item, with its options, as APEX's code defines it. Written from the code; the user guide teaches their use.

## `group_sum`

Weighted sums of a field over groups of cells: logs, section maps and column maps.

| option | type | default | description |
|---|---|---|---|
| `field` | string | required | The state field, e.g. `SGAS`. |
| `groups_file` | string | required | An `.npz` with `cell` (0-based; i fastest on a structured grid), `group` (the value's index, from 0, every one used) and `weight`, one entry per cell of a group: weight 1 for a log, 1 / (the block's active cells) for a mean, the cells' thickness for a column's equivalent thickness. |
