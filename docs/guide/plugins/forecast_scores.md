---
audience: public
items:
  - plugin:forecast_scores:coverage_p10_p90
  - plugin:forecast_scores:crps
  - plugin:forecast_scores:mean_error
  - plugin:forecast_scores:spread
---

# Forecast scores

**Goal:** learn what APEX's four forecast scores, `coverage_p10_p90`, `crps`, `mean_error` and `spread`, measure, and how to read them together.

## Prerequisites

You need to know these terms:

- **Ensemble:** a set of forecasts of the same quantity. Each forecast is a **member**.
- **Truth:** the values the forecast is judged against, at the same times as the forecast.
- **Ensemble mean:** the average of the members at one time.
- **p10 and p90:** the 10th and 90th percentiles of the members at one time. The band between them holds the central 80 % of the ensemble.

## The four scores

None of these scores has any options.

| Score | What it measures | Units | How to read it |
|---|---|---|---|
| `coverage_p10_p90` | Fraction of times at which the truth lies in the ensemble's [p10, p90] band | Fraction from 0 to 1 | About 0.8 is what a well-calibrated ensemble gives |
| `crps` | Continuous ranked probability score, averaged over time | Same as the forecast quantity | Lower is better |
| `mean_error` | Root-mean-square error (RMSE) over time of the ensemble mean against the truth | Same as the forecast quantity | Lower is better |
| `spread` | Ensemble standard deviation, averaged over time | Same as the forecast quantity | How much the members disagree |

### `coverage_p10_p90`

At each time, the truth is either inside the band or outside it. The score is the fraction of times it is inside.

A value well below 0.8 suggests that the band is too narrow (overconfident) or in the wrong place. A value well above 0.8 suggests that the band is wider than it needs to be.

### `crps`

CRPS compares the whole ensemble distribution with the true value, not only the ensemble mean. It rewards members that are close to the truth and concentrated around it. For a forecast with a single value, CRPS is the absolute error.

Use it to compare forecasts of the same quantity over the same times. A CRPS value on its own does not tell you whether a forecast is good enough.

### `mean_error`

Despite its name, this is not a signed average error, so it does not tell you whether the forecast is too high or too low. At each time, take the ensemble mean minus the truth. Square these errors, average them over time and take the square root.

### `spread`

The standard deviation is taken across the members at each time and then averaged over time. It does not use the truth, so a small spread does not mean that the forecast is accurate.

## Steps: reading the scores

1. Check `mean_error` to see how far the ensemble mean is from the truth.
2. Compare `spread` with `mean_error`. A spread much smaller than the error is a sign of overconfidence. A spread much larger than the error suggests that the ensemble is wider than needed. This is a rough guide, because the two are averaged differently.
3. Check `coverage_p10_p90` against 0.8.
4. Use `crps` to rank forecasts of the same quantity.

## Worked example

These numbers are made up to show the arithmetic. They are for one quantity at three times.

| Time | Ensemble mean | p10 | p90 | Standard deviation | Truth | Mean minus truth | Truth in band? |
|---|---|---|---|---|---|---|---|
| 1 | 103 | 100 | 106 | 2 | 100 | 3 | yes |
| 2 | 106 | 102 | 110 | 3 | 110 | -4 | yes |
| 3 | 120 | 115 | 125 | 4 | 120 | 0 | yes |

- `mean_error`: the square root of (9 + 16 + 0) / 3, which is about 2.89. The signed average of the errors is only about -0.33, because positive and negative errors cancel.
- `spread`: (2 + 3 + 4) / 3 = 3.0, which is close to the error of 2.89.
- `coverage_p10_p90`: the truth is in the band at all three times, including on its edges at times 1 and 2, so the fraction is 1.0 in this hand calculation. Three times are far too few to say that the band is too wide.

## Pitfalls

- **Treating high coverage as good.** A very wide band can reach a coverage of 1.0 and still be of little use. Look at `spread` too.
- **Reading `mean_error` as bias.** It gives the size of the error, not its direction.
- **Comparing different quantities.** `crps`, `mean_error` and `spread` carry the units of the forecast quantity, so their values for, say, a pressure and a rate are not comparable.
- **Trusting a short series.** With few times, or times that are strongly related to each other, coverage can be far from 0.8 by chance.
- **Relying on one score.** Averages over time can hide a period where the forecast is poor. Plot the ensemble against the truth as well.

## What to read next

When you have scores for your own forecast, go through [Steps: reading the scores](#steps-reading-the-scores) and check the [Pitfalls](#pitfalls) before drawing a conclusion.
