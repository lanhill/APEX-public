---
audience: public
---

# Observations of a synthetic case

In a synthetic case (`[case] kind = "synthetic"`) the observations come from a true model run on the simulator. The methods treat each datum's `variance` as the error the datum carries: the data are taken to be the true response plus noise of that variance. Observations with the right variances but **no noise** break that assumption:

- the normalized data mismatch of the true model is about 0, instead of about 1;
- cross-validation and the run monitor's overfitting rule assume a noise level the data do not have, so a fit below the true noise level looks like progress;
- the ensemble's spread at the end is too narrow for the errors the variances describe.

So add one draw of the data errors to the true response, once, when the case's observations are made, and keep the draw fixed for every run. The methods' own perturbations of the observations (one per member) come on top of it, as in any twin experiment.

## Where APEX adds the noise

- **The case-converter** (`apex agent convert create` and `observe`) runs the truth once and adds a seeded Gaussian draw of each datum's error.
- **A case's own preparation script** that writes the true response as observations can add the draw with `add_observation_noise`:

```python
from pathlib import Path

from apex.services.synthetic import add_observation_noise

record = add_observation_noise(
    Path("observations_true.csv"),  # the true response, with the variances to use
    Path("observations.csv"),  # written: one N(0, variance) draw per datum
    seed=2061,
)
```

The function writes a new file (it never changes the source), keeps every datum's variance, and records the seed and the source file's SHA-256 in `observations.noise.json`, so the draw can be checked and repeated. A datum of exactly 0, such as a rate before a well opens, stays 0 unless `keep_zero=False`, as a meter reads it and so that no rate turns negative; the other data's noise does not depend on which data are zero. Such a datum keeps its variance, so it is a little cleaner than its variance says. The case-converter differs here: it adds noise to zeros too, with its well's floor as the error.

## Noise-free data on purpose

Some studies use noise-free data knowingly, for example to reproduce published runs that used them. Say so in the configuration:

```toml
[observations]
file = "observations.csv"
noise_free = true
```

`apex validate` then lists the consequences above among the plan's warnings. The setting states a fact about the data, so it does not change a run's identity: a run with it is the same run as one without.
