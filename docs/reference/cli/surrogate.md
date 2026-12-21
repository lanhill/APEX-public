---
audience: public
generated: reference
---

# The apex surrogate commands: reference

Every one of these 5 items, with its options, as APEX's code defines them. Written from the code; the user guide teaches their use.

## `apex surrogate build`

Build a surrogate: full runs of a design, then the fit, its domain and its gate.

```bash
uv run apex surrogate build CONFIG
```

| option | default | description |
|---|---|---|
| `--resume` | | Continue the build in this directory. |
| `--max-runs` | | Run at most this many full runs now (resume continues). |
| `--runs-only` | false | Make the design's runs, write snapshots.npz and stop: fit and gate nothing. |
| `--progress` (on) / `--no-progress` (off) | true | Show progress on standard error (bars, or timestamped lines). |

## `apex surrogate check`

Gate an existing surrogate on new full runs; the model file never changes.

```bash
uv run apex surrogate check MODEL
```

| option | default | description |
|---|---|---|
| `--against` | | A history-matching configuration (draws from its prior) or run directory (members of its posterior). |
| `--runs` | 10 | How many new full runs. |
| `--seed` | 0 | Seed of the members drawn or chosen. |
| `--iteration` | | A run's iterate instead of its posterior. |
| `--min-success-fraction` | 0.9 | Fail unless this share of the runs succeeds. |
| `--min-inside` | 0.8 | Fail unless this share of the successful runs is inside the model's domain. |
| `--max-runs` | | Run at most this many full runs now (resume continues). |
| `--progress` (on) / `--no-progress` (off) | true | Show progress on standard error (bars, or timestamped lines). |

## `apex surrogate register`

Register a build as a model's first version.

```bash
uv run apex surrogate register BUILD_DIR NAME
```

| option | default | description |
|---|---|---|
| `--root` | | The model registry's folder (its models' versions). |

## `apex surrogate update`

Build a model's next version from the run store; promote it if it passes.

```bash
uv run apex surrogate update NAME
```

| option | default | description |
|---|---|---|
| `--root` | | The model registry's folder (its models' versions). |
| `--store` | | The run store holding new runs. |
| `--min-new-runs` | 20 | Build a new version only with this many new runs. |
| `--force` (on) / `--no-force` (off) | false | Build it whatever the number of new runs. |

## `apex surrogate versions`

List a model's versions, the current one marked.

```bash
uv run apex surrogate versions NAME
```

| option | default | description |
|---|---|---|
| `--root` | | The model registry's folder (its models' versions). |
