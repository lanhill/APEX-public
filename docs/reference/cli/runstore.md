---
audience: public
generated: reference
---

# The apex runstore commands: reference

Every one of these 2 items, with its options, as APEX's code defines them. Written from the code; the user guide teaches their use.

## `apex runstore import`

Store the finished member runs a run kept; failed and unfinished ones are left out.

```bash
uv run apex runstore import RUN_DIR
```

| option | default | description |
|---|---|---|
| `--store` | | The run store's folder. |
| `--iteration` | 0 | The iterate whose kept member folders are imported. |
| `--ensemble` | | The members' states: one (size, n) array per state variable, columns by member id (default: the iterate's checkpoint, else the run's prior drawn again). |
| `--source` | | The runs' source (default: prior, or iterate). |

## `apex runstore mirror`

Make two copies of a run store hold the same runs (copied each way, never removed).

```bash
uv run apex runstore mirror SOURCE TARGET
```
