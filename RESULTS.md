# Results

Every important result goes here, with the date it was produced. Per-row predictions
(`results/*.npy`) stay out of git; the summaries below are what the report uses.
Protocol: [docs/protocol.md](docs/protocol.md). Data and holdout: [data/CLEANING.md](data/CLEANING.md).

## Status

| Model | Status | Grouped CV RMSE (log₁₀ h) | Within ×2 |
| --- | --- | --- | --- |
| M0 Larson–Miller, fitted C | Done 2026-11-20 | 0.473 ± 0.008 | 57.2% |
| M1 Composition-shifted LMP | Done 2026-11-25 | 0.347 ± 0.041 | 78.2% |
| M2 Ridge, plain features | Not run | | |
| M3 Random forest | Not run | | |
| M4 Monotone gradient boosting | Not run | | |
| M5 M1 + boosted residuals | Not run | | |

Primary contrasts (95% bootstrap interval of the RMSE difference over alloys):

| Contrast | Question | Result |
| --- | --- | --- |
| M1 vs M0 | Does composition help? | −0.125 [−0.226, +0.009]: interval includes 0, so **not significant** by the protocol's rule (narrowly) |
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

## M1: composition-shifted Larson–Miller

Run 2026-11-25 on the development set, same 10 × 5 grouped splits as M0. Model:
log₁₀ t_r = (a₀ + a₁s + a₂s²)/T + Σ βᵢ cᵢ/T − C, 13 elements, ridge on the composition
terms only (protocol section 5 clarification), α from {0.01, 0.1, 1, 10, 100} by inner grouped 3-fold CV.

**Grouped CV, 10 repeats** (mean ± sd across repeats)

| Metric | M0 | M1 |
| --- | --- | --- |
| RMSE (log₁₀ h) | 0.473 ± 0.008 | 0.347 ± 0.041 |
| Within ×2 | 57.2% | 78.2% ± 2.0% |
| MAE (log₁₀ h) | 0.345 | 0.229 ± 0.014 |
| R² | 0.40 | 0.67 ± 0.08 |

**Primary contrast M1 vs M0** (RMSE difference averaged over repeats; 2,000 alloy-bootstrap draws):
−0.125, 95% CI [−0.226, +0.009]. The upper end is just above 0, so under the protocol M1 is
"same or worse", not "better". The point estimate is a large improvement; the interval is wide
because M1's error varies a lot between repeats (RMSE 0.30–0.41 per repeat).

α chosen in the 50 outer folds: 0.01 ×3, 0.1 ×2, 1 ×7, 10 ×15, 100 ×23. Full fit: α = 100,
the largest value in the grid.

**Full development fit:** C = 14.79 (95% CI 12.08 to 18.56).

| Element | β (LMP per wt%) | 95% CI | CI sign | Expected (protocol §7) | Life factor per wt% at 1000 °C |
| --- | --- | --- | --- | --- | --- |
| Re | 78.1 | 46.4 to 96.7 | positive | + (largest) | ×1.15 |
| W | 34.9 | 16.5 to 47.4 | positive | + | ×1.07 |
| Ta | 30.8 | 4.0 to 66.8 | positive | + | ×1.06 |
| Al | 48.2 | −52.4 to 121.7 | includes 0 | + | ×1.09 |
| Mo | −35.7 | −108.6 to 22.0 | includes 0 | + (< W) | ×0.94 |
| Ti | −68.0 | −142.1 to −1.1 | negative | small | ×0.88 |
| Cr | −64.2 | −78.8 to −40.2 | negative | small or − | ×0.89 |
| Co | 2.9 | −13.4 to 17.9 | includes 0 | small or − | ×1.01 |
| C | −2488 | −4328 to −820 | negative | not specified | — |
| B | −4123 | −5861 to −2093 | negative | not specified | — |
| Y | 442 | −1958 to 3916 | includes 0 | not specified | — |
| Nb | 31.6 | −68.6 to 119.2 | includes 0 | not specified | — |
| Hf | 23.9 | −613 to 184 | includes 0 | not specified | — |

Sign check against the protocol table: both high-confidence rows agree (Re, W positive; Re
largest per wt%). Medium: Ta agrees; Al and Mo are not resolved (CI includes 0). Low: Cr
negative and Co ≈ 0 agree; Ti is negative where "small" was expected. C and B (trace
elements, ≤ 0.1 wt%) get very large per-wt% coefficients; per wt% is not a meaningful unit for
them, and they likely stand in for alloy family or source. The sign table was committed
before this result; the guide's sign-off on it is still pending.

**Collinearity** (VIF on the development set): physics terms 117 / 1303 / 746; composition
terms 1.2–8.2 (highest Cr 8.2, Re 6.5, Al 5.5). Re–W correlation across alloys: −0.45
(negative, not positive as the protocol anticipated).

**Sanity checks** (full fit): life never rises with T or stress (0 of 208 tests each); no
implausible predictions.

### Grouped-element robustness check (pre-declared, protocol §4)

Features Al+Ti+Ta, Re+W+Mo, Re, Cr, Co (trace elements left out).

| Metric | Value |
| --- | --- |
| RMSE (log₁₀ h) | 0.287 ± 0.008 |
| Within ×2 | 83.9% ± 1.1% |
| MAE | 0.199 ± 0.005 |
| R² | 0.78 ± 0.01 |
| vs M0 | −0.186, 95% CI [−0.256, −0.094]: better |

α chosen in outer folds: 0.01 ×15, 1 ×7, 10 ×28; full fit α = 10, C = 14.90 (11.59 to 18.89).

| Group | β (LMP per wt%) | 95% CI | Expected |
| --- | --- | --- | --- |
| Al+Ti+Ta | 46.8 | 4.0 to 86.2 | + |
| Re+W+Mo | 116.5 | 70.0 to 161.2 | + |
| Re (extra, beyond Re+W+Mo) | 68.4 | 25.6 to 111.1 | + |
| Cr | −71.2 | −108.4 to −31.8 | small or − |
| Co | −5.0 | −24.6 to 15.2 | small or − |

All five groups agree with the expected signs and every positive group's CI excludes 0.
This is a robustness check, not a primary result: the primary M1 vs M0 contrast stays as above.

### Exploratory (after seeing M1 results)

- M1's repeat-to-repeat spread comes mostly from one alloy, **G044** (4 tests, Re-free). M0
  predicts it well (mean error 0.03–0.17), but M1 misses it by up to 2.3 log units in some repeats.
- G044 lists **Hf = 5.6 wt%**; the next highest is 2.0 (G001) and typical values are ≤ 0.3. When
  G044 is a test alloy, the Hf coefficient (fitted on alloys with Hf ≤ 2.0, mostly ≤ 0.3) is
  extrapolated far beyond the data it was learned from. In the source spreadsheet the screened sheet (筛选) has a maximum Hf of 2.0 against
  5.6 in the macro sheet, which suggests the value was corrected there. The spreadsheet is no
  longer in Downloads, so this could not be checked row by row.
- If 5.6 is an entry error, fixing it is allowed by the data rules (section 3, entry errors),
  but because it was found after seeing results, any rerun must be reported beside, not
  instead of, the numbers above.

Reproduce: `uv run python scripts/run_m1.py` (seed 20261121, under a minute).
