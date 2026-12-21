---
audience: public
generated: reference
---

# Localizations: reference

Every one of these 6 items, with its options, as APEX's code defines them. Written from the code; the user guide teaches their use.

## `adaptive`

Adaptive localization with the taper built once from the prior (PET `ini_only`).

Select it with:

```toml
[method.localization]
name = "adaptive"
```

| option | type | default | description |
|---|---|---|---|
| `block_rows` | integer | 4096 | State rows per block when the taper is built and the gain is formed and tapered (default 4096: about 0.3 GB per temporary against 8,736 data); 0 forms each whole, as the original did. Any value works with any storage. The original computation is `taper_storage = "dense"` with `block_rows = 0` (runs started before these options resume with it: snapshot version 7). |
| `cutoff` | number or null | | The fixed threshold on <code>&#124;correlation&#124;</code>, in `(0, 1)`; by default `3/sqrt(N)` for `N` members (0.3 at 100; at least 10 members to start, and the universal one if failed members leave fewer), three standard deviations of a sample correlation where there is none. Only with `threshold = "fixed"`. |
| `frozen` | array | [] | State variables never updated (their taper rows are 0), e.g. a model-error network's `nn_params`: they keep their prior draw while the others are updated, so its residual `r(m, theta_prior)` stays in every forecast (the MEC revision's identifiability control, comment C1). Not with `unlocalized` or `tapered_rows` for the same variable, nor for every variable. The update leaves them alone; a prior draw outside the variable's `[state]` bounds would still be clipped once (sampled priors are clipped when drawn, `file` priors are not). Default none. |
| `noise_rows` | string | varying | Which rows an estimated threshold counts: `"varying"` (default) leaves out rows constant over the ensemble, such as a grid's inactive cells; `"all"` counts them too, which lowers the threshold and lets noise through (the rule until 2026-12-16; runs started before resume with it). Unused by a fixed threshold. |
| `taper` | string | hard | How correlations are kept: `"hard"` (default) keeps those above the threshold and drops the rest, `"soft"` scales them down smoothly with Gaspari-Cohn, and `"sigmoid"` uses a steep logistic step. |
| `taper_storage` | string | auto | How the taper is kept between updates (memory and time differ; the results agree with `"dense"` up to rounding, about 1e-15 relative, since BLAS may round the products of a block of rows differently; a resume in the same mode is exact): - `"dense"`: the whole `(n_state, n_data)` doubles, built at once (the original; the build needs about three such arrays); - `"packed"`: `pack_taper`'s exact encoding, built a block of rows at a time: one bit per entry for a `hard` taper, doubles otherwise (so no saving for `soft` and `sigmoid`); - `"recompute"`: the prior's normalised state and data and each variable's threshold, the taper's rows rebuilt for each block at every update (one more product of the size of the gain per update); - `"auto"` (default): `"packed"` for a `hard` taper, `"recompute"` otherwise. |
| `tapered_rows` | object or null | | A parity option, for a study that replicates the method author's Brugge MEC runs (default none): per state variable, the number `n` of its first rows the taper covers; its other rows are not localized (their taper rows are 1). The reference implementation built AdaLoc's taper of a variable declared with the field's 3-D `GRID` over `nx * ny * nz` rows only (`docs/migration/pet_parity.md`), so on Brugge the network parameters `nn_params` were tapered on their first 60,048 of 352,920 rows: `tapered_rows = { nn_params = 60048 }`. The first `n` rows form a block of their own, so their threshold and noise level are those of `n` rows, as the reference's (`cov_regularization.py` `auto_ada_loc`, `tapering_function`). Not for a variable in `unlocalized`. The reference's window is a variable's *first* rows only when every earlier variable is sized as its `ACTIVE` count and the localization has no `actnum` (as on Brugge, where the 83 % untapered share of the network fits 60,048 rows at its start); otherwise give the reference's own count and check the offset. |
| `threshold` | string or null | | `"fixed"` (default since 2026-12-16, unless `threshold_scale` is given): `cutoff` for every datum and cell, whatever the variable's size; `"universal"`: a threshold per state variable and datum, estimated from correlations with a shuffled ensemble and growing with the variable's size: with many cells and few members it can keep almost nothing. |
| `threshold_scale` | number or null | | Multiplier of the universal threshold (positive, default 1); larger keeps fewer correlations. Giving it selects `threshold = "universal"`; not with `"fixed"`. |
| `unlocalized` | array | [] | State variables updated without localization (their taper rows are 1), e.g. a model-error network's parameters `nn_params`, whose single weights correlate too weakly with the data for the threshold and are all switched off otherwise (5Spots, 2026-11-07: 0.0025% kept). Default none. |

## `adaptive_per_update`

Automatic and adaptive localization, recomputed at every update (PET `autoadaloc`).

Select it with:

```toml
[method.localization]
name = "adaptive_per_update"
```

| option | type | default | description |
|---|---|---|---|
| `cutoff` | number or null | | The fixed threshold, in `(0, 1)`; by default `3/sqrt(N)` for `N` members, three standard deviations of a sample correlation where there is none (Vossepoel, Evensen & van Leeuwen 2025, eq. 6; 0.3 at 100), which needs at least 10 members to start (if failed members leave fewer, the universal one is used). Only with `threshold = "fixed"`, which also takes no `threshold_scale`. The `hard` taper keeps exactly <code>&#124;rho&#124; &gt; cutoff</code>; `soft` (Gaspari-Cohn of <code>(1 - &#124;rho&#124;) / (1 - cutoff)</code>) reaches 0 only at <code>&#124;rho&#124; = 2 cutoff - 1</code>, so below 0.5 it keeps a little of every correlation. |
| `noise_rows` | string | varying | Which rows an estimated threshold counts: `"varying"` (default) leaves out rows constant over the ensemble, such as a grid's inactive cells; `"all"` counts them too, which lowers the threshold and lets noise through (the rule until 2026-12-16; runs started before resume with it). Unused by a fixed threshold. |
| `taper` | string | hard | `"hard"` (default), `"soft"` or `"sigmoid"` (PET `type`). |
| `threshold` | string or null | | `"fixed"` (default since 2026-12-16, unless `threshold_scale` is given): `cutoff` for every datum and cell; `"universal"`: `threshold_scale * sqrt(2 ln n_block) * sigma` from the shuffled correlations, over the `n_block` rows of the variable that `noise_rows` counts. The universal threshold grows with the block's size, so with many cells and few members it can keep almost nothing (0.45 for 18,000 cells and 100 members); a fixed one does not. |
| `threshold_scale` | number or null | | Multiplier of the universal threshold (PET `autoadaloc` value, `nstd`), default 1. Giving it selects `threshold = "universal"`. |
| `unlocalized` | array | [] | State variables updated without localization (their taper rows are 1), e.g. a model-error network's parameters `nn_params`, whose single weights correlate too weakly with the data for the threshold and are all switched off otherwise (5Spots, 2026-11-07: 0.0025% kept). Default none. |

## `adaptive_prior`

An alias of 'adaptive'. Adaptive localization with the taper built once from the prior (PET `ini_only`).

Select it with:

```toml
[method.localization]
name = "adaptive_prior"
```

| option | type | default | description |
|---|---|---|---|
| `block_rows` | integer | 4096 | State rows per block when the taper is built and the gain is formed and tapered (default 4096: about 0.3 GB per temporary against 8,736 data); 0 forms each whole, as the original did. Any value works with any storage. The original computation is `taper_storage = "dense"` with `block_rows = 0` (runs started before these options resume with it: snapshot version 7). |
| `cutoff` | number or null | | The fixed threshold on <code>&#124;correlation&#124;</code>, in `(0, 1)`; by default `3/sqrt(N)` for `N` members (0.3 at 100; at least 10 members to start, and the universal one if failed members leave fewer), three standard deviations of a sample correlation where there is none. Only with `threshold = "fixed"`. |
| `frozen` | array | [] | State variables never updated (their taper rows are 0), e.g. a model-error network's `nn_params`: they keep their prior draw while the others are updated, so its residual `r(m, theta_prior)` stays in every forecast (the MEC revision's identifiability control, comment C1). Not with `unlocalized` or `tapered_rows` for the same variable, nor for every variable. The update leaves them alone; a prior draw outside the variable's `[state]` bounds would still be clipped once (sampled priors are clipped when drawn, `file` priors are not). Default none. |
| `noise_rows` | string | varying | Which rows an estimated threshold counts: `"varying"` (default) leaves out rows constant over the ensemble, such as a grid's inactive cells; `"all"` counts them too, which lowers the threshold and lets noise through (the rule until 2026-12-16; runs started before resume with it). Unused by a fixed threshold. |
| `taper` | string | hard | How correlations are kept: `"hard"` (default) keeps those above the threshold and drops the rest, `"soft"` scales them down smoothly with Gaspari-Cohn, and `"sigmoid"` uses a steep logistic step. |
| `taper_storage` | string | auto | How the taper is kept between updates (memory and time differ; the results agree with `"dense"` up to rounding, about 1e-15 relative, since BLAS may round the products of a block of rows differently; a resume in the same mode is exact): - `"dense"`: the whole `(n_state, n_data)` doubles, built at once (the original; the build needs about three such arrays); - `"packed"`: `pack_taper`'s exact encoding, built a block of rows at a time: one bit per entry for a `hard` taper, doubles otherwise (so no saving for `soft` and `sigmoid`); - `"recompute"`: the prior's normalised state and data and each variable's threshold, the taper's rows rebuilt for each block at every update (one more product of the size of the gain per update); - `"auto"` (default): `"packed"` for a `hard` taper, `"recompute"` otherwise. |
| `tapered_rows` | object or null | | A parity option, for a study that replicates the method author's Brugge MEC runs (default none): per state variable, the number `n` of its first rows the taper covers; its other rows are not localized (their taper rows are 1). The reference implementation built AdaLoc's taper of a variable declared with the field's 3-D `GRID` over `nx * ny * nz` rows only (`docs/migration/pet_parity.md`), so on Brugge the network parameters `nn_params` were tapered on their first 60,048 of 352,920 rows: `tapered_rows = { nn_params = 60048 }`. The first `n` rows form a block of their own, so their threshold and noise level are those of `n` rows, as the reference's (`cov_regularization.py` `auto_ada_loc`, `tapering_function`). Not for a variable in `unlocalized`. The reference's window is a variable's *first* rows only when every earlier variable is sized as its `ACTIVE` count and the localization has no `actnum` (as on Brugge, where the 83 % untapered share of the network fits 60,048 rows at its start); otherwise give the reference's own count and check the offset. |
| `threshold` | string or null | | `"fixed"` (default since 2026-12-16, unless `threshold_scale` is given): `cutoff` for every datum and cell, whatever the variable's size; `"universal"`: a threshold per state variable and datum, estimated from correlations with a shuffled ensemble and growing with the variable's size: with many cells and few members it can keep almost nothing. |
| `threshold_scale` | number or null | | Multiplier of the universal threshold (positive, default 1); larger keeps fewer correlations. Giving it selects `threshold = "universal"`; not with `"fixed"`. |
| `unlocalized` | array | [] | State variables updated without localization (their taper rows are 1), e.g. a model-error network's parameters `nn_params`, whose single weights correlate too weakly with the data for the threshold and are all switched off otherwise (5Spots, 2026-11-07: 0.0025% kept). Default none. |

## `adaptive_projected`

Upstream PET's adaptive localization (`autoadaloc`) in the projected-data space.

Select it with:

```toml
[method.localization]
name = "adaptive_projected"
```

| option | type | default | description |
|---|---|---|---|
| `cutoff` | number or null | | The threshold itself (`"fixed"`, in `(0, 1)`), by default `3/sqrt(N)` for `N` members (at least 10 to start; the universal one if failed members leave fewer); or the multiplier of `sigma` (`"adaptive"`; PET `cutoff`, also `nstd`), default 0.3, which `cutoff` without `threshold` is. Unused by `"universal"`. |
| `noise_rows` | string | varying | Which rows an estimated threshold counts: `"varying"` (default) leaves out rows constant over the ensemble, such as a grid's inactive cells; `"all"` counts them too, which lowers the threshold and lets noise through (the rule until 2026-12-16; runs started before resume with it). Unused by a fixed threshold. |
| `taper` | string | hard | `"hard"` (default), `"soft"` or `"sigmoid"` (PET `type`: `hard`, `soft`, `sigm`). |
| `threshold` | string or null | | `"fixed"` (default since 2026-12-16, unless `cutoff` alone is given): `cutoff`; `"adaptive"` (PET's default): `cutoff * sigma`; `"universal"`: `sqrt(2 ln n_block) * sigma` (PET `threshold`). |

## `distance`

Distance-based localization around well locations (PET `dist_loc`).

Select it with:

```toml
[method.localization]
name = "distance"
```

| option | type | default | description |
|---|---|---|---|
| `anisotropy` | | [1.0, 0.0] | `[ratio, angle in degrees]`; `[1, 0]` is isotropic. |
| `grid` | array | required | `[nx, ny, nz]`; each state variable is one grid property in Eclipse order (`i` fastest), so every block size must equal `nx * ny * nz`. |
| `positions` | object | required | Well name to completion cells `[[i, j, k], ...]`, 1-based as in Eclipse decks. |
| `radius` | number | required | Localization length `c` in cells (the taper vanishes beyond `2c` for Gaspari-Cohn, beyond `c` for Furrer-Bengtsson). |
| `taper` | string | gaspari_cohn | `"gaspari_cohn"` (PET `gc`) or `"furrer_bengtsson"` (PET `fb`: spherical correlation `rho` turned into `N rho^2 / ((N + 1) rho^2 + 1)`). |
| `unlisted` | string | error | What to do with data of wells missing from `positions`: `"error"` (default) refuses the run, so a misspelt well cannot silently drop its data; `"zero"` leaves the state untouched by them. |

## `distance_entries`

Upstream PET's distance localization (`distance_loc`), one entry per data and variable.

Select it with:

```toml
[method.localization]
name = "distance_entries"
```

| option | type | default | description |
|---|---|---|---|
| `actnum_file` | string or null | | Optional `.npy`/`.npz` of active cells (one boolean per grid cell, Eclipse order); the tapers are then taken over the active cells (PET `actnum`). |
| `entries` | array | required | The entries, in order: a later entry replaces an earlier one for the (data, time, variable) it names, as in PET. |
| `grid` | array | required | `[nx, ny, nz]`; each state variable named by an entry is a grid property in Eclipse order (`i` fastest) over all cells, or over the active cells of `actnum_file`. |

**`Entry`**: One localization entry (PET: one row of its entries CSV, or one dict of `entries`).

| option | type | default | description |
|---|---|---|---|
| `anisotropy` | array | | `[ratio, angle in degrees]`: the rotated offset's first (`j`) component is divided by the ratio, so a ratio of 2 doubles the reach along `j` (PET's docstring says it halves it; its code divides, as here). |
| `data` | string | | The data type it localizes (`"*"`: all, the default). |
| `parameter` | string | | The state variable it localizes (`"*"`: all, the default). |
| `position` | array | | The centre cell `[i, j, k]`, 1-based as in Eclipse decks. |
| `radius` | number | | The kernel's length, in cells. |
| `taper` | string | | The kernel: `gaspari_cohn`, `furrer_bengtsson`, `region`, or `import` (read from `taper_file`). |
| `taper_file` | string | | The `import` kernel's taper (`.npy`/`.npz`: one value per grid cell, flat in Eclipse order or shaped `(nx, ny, nz)`), relative to the configuration's folder. |
| `time` | string | | The data time it localizes (`"*"`: all, the default). |
| `z_range` | string or integer | | `"all"` (PET `":"`, the default) puts the kernel in every layer; an integer `r` in layers `k - r .. k + r`. |
