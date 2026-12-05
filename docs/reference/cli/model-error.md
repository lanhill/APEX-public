---
audience: public
generated: reference
---

# The apex model-error commands: reference

This item, with its options, as APEX's code defines it. Written from the code; the user guide teaches their use.

## `apex model-error pretrain`

Fit one theta for pg_lstm's networks to what the run's prior forecasts miss.

```bash
uv run apex model-error pretrain RUN_DIR
```

| option | default | description |
|---|---|---|
| `--epochs` | | Full-batch Adam steps (e.g. 75, 150, 1000). |
| `--seed` | | The seed of the initialization. |
| `--out` | | theta* as .npz (one array named after the state variable); the record is written beside it as .json. |
| `--iteration` | 0 | The run's iterate (0: the prior). |
| `--learning-rate` | 0.001 | Adam's step size. |
| `--initialization` | torch | 'torch': torch's default initialization (default); 'prior': N(0, prior-std^2) from the seed. |
| `--prior-std` | 0.001 | The 'prior' initialization's std. |
| `--threads` | 1 | Torch's threads (1: bit-identical). |
| `--weighting` | inverse_variance | 'inverse_variance': each datum weighed by 1/sigma^2, the run's C_d (default); 'unit': unweighted, as the method author's code. |
