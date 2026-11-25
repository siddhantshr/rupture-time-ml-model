# Results

Every important result goes here, with the date it was produced. Per-row predictions
(`results/*.npy`) stay out of git; the summaries below are what the report uses.
Protocol: [docs/protocol.md](docs/protocol.md). Data and holdout: [data/CLEANING.md](data/CLEANING.md).

## Status

| Model | Status | Grouped CV RMSE (log₁₀ h) | Within ×2 |
| --- | --- | --- | --- |
| M0 Larson–Miller, fitted C | Done 2026-11-20 | 0.473 ± 0.008 | 57.2% |
| M1 Composition-shifted LMP | Not run | | |
| M2 Ridge, plain features | Not run | | |
| M3 Random forest | Not run | | |
| M4 Monotone gradient boosting | Not run | | |
| M5 M1 + boosted residuals | Not run | | |

Primary contrasts (95% bootstrap interval of the RMSE difference over alloys):

| Contrast | Question | Result |
| --- | --- | --- |
| M1 vs M0 | Does composition help? | Not run |
| M5 vs M1 | Does ML add anything beyond physics? | Not run |

Locked holdout (scored once, 1 Dec): not scored.

## Data

`data/clean.csv`, from `creeplife_superalloy.xlsx` (details in data/CLEANING.md).

| Quantity | All | Development | Locked holdout |
| --- | --- | --- | --- |
| Tests | 263 | 208 | 55 |
| Alloys | 104 | 83 | 21 |
| Alloys by Re (0 / ~3 / ≥ 4 wt%) | 15 / 70 / 19 | 12 / 56 / 15 | 3 / 14 / 4 |

Development set: temperature 760–1200 °C, stress 70–759 MPa, life 30–6910 h,
1–9 tests per alloy (median 2).

## M0: Larson–Miller with fitted C

Run 2026-11-20 on the development set. Model: OLS of log₁₀ t_r on 1/T, s/T, s²/T
(s = log₁₀ σ/MPa, T in K); intercept = −C.

**Grouped 5-fold CV by alloy, 10 repeats** (mean ± sd across repeats)

| Metric | Value |
| --- | --- |
| RMSE (log₁₀ h) | 0.473 ± 0.008 |
| Within ×2 | 57.2% ± 1.2% |
| MAE (log₁₀ h) | 0.345 ± 0.003 |
| R² | 0.40 ± 0.02 |

**Full development fit**

T (C + log₁₀ t_r) = a₀ + a₁ s + a₂ s²

| Parameter | Value |
| --- | --- |
| C | 13.83 |
| a₀ | 33262 |
| a₁ | −4747 |
| a₂ | −305.9 |

The a's are strongly correlated with each other; quote C and the curve, not the individual a's.

**Collinearity of M0's features** (development set, 2026-11-20)

| Feature (coefficient) | VIF |
| --- | --- |
| 1/T (a₀) | 88 |
| s/T (a₁) | 1168 |
| s²/T (a₂) | 680 |

Pairwise correlations between the three features are 0.97–0.997. Raw temperature and
log stress correlate at −0.95, because hot tests are run at low stress. VIF above 10
means a coefficient cannot be pinned down on its own: the fitted curve and predictions
are stable, but a₀–a₂ (and C) individually are not.

**Sanity checks** (full development fit)

| Check | Result |
| --- | --- |
| Predicted life rises with T (tests affected) | 0 of 208 |
| Predicted life rises with stress (tests affected) | 0 of 208 |
| Master curve turns over inside 70–759 MPa | No |
| Predictions below 3 min or above 10⁶ h | 0 |
| Alloy in both train and test of any fold | Never (asserted in code) |

**Reading:** M0 sees only temperature and stress, so all composition differences
between the 83 alloys end up in its error. That is the room M1 has to improve.

<details><summary>Per-repeat CV metrics</summary>

| Repeat | RMSE | Within ×2 | MAE | R² |
| --- | --- | --- | --- | --- |
| 1 | 0.475 | 58.2% | 0.341 | 0.390 |
| 2 | 0.481 | 55.8% | 0.350 | 0.376 |
| 3 | 0.471 | 55.3% | 0.346 | 0.402 |
| 4 | 0.478 | 55.8% | 0.349 | 0.383 |
| 5 | 0.462 | 57.7% | 0.343 | 0.424 |
| 6 | 0.477 | 59.1% | 0.346 | 0.387 |
| 7 | 0.461 | 57.2% | 0.344 | 0.427 |
| 8 | 0.482 | 57.7% | 0.348 | 0.374 |
| 9 | 0.478 | 57.7% | 0.346 | 0.383 |
| 10 | 0.463 | 57.7% | 0.341 | 0.421 |

</details>

Reproduce: `uv run python scripts/run_m0.py` (seed 20261121).
