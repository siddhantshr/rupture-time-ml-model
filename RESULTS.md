# Results

Every important result goes here, with the date it was produced. Per-row predictions
(`results/*.npy`) stay out of git; the summaries below are what the report uses.
Protocol: [docs/protocol.md](docs/protocol.md). Data and holdout: [data/CLEANING.md](data/CLEANING.md).

## Status

| Model | Status | Grouped CV RMSE (log₁₀ h) | Within ×2 |
| --- | --- | --- | --- |
| M0 Larson–Miller, fitted C | Done 2026-11-20 | 0.473 ± 0.008 | 57.2% |
| M1 Composition-shifted LMP (original data) | Done 2026-11-25 | 0.347 ± 0.041 | 78.2% |
| M1 after G044 Hf correction | Done 2026-11-25 | 0.341 ± 0.048 | 80.0% |
| M2 Ridge, plain features | Done 2026-11-25 (corrected data) | 0.418 ± 0.064 | 68.6% |
| M3 Random forest | Cut 2026-11-30 (protocol §10 cut order: time) | | |
| M4 Monotone gradient boosting | Done 2026-11-30 (without G001) | 0.308 ± 0.021 | 76.1% |
| M5 M1 + boosted residuals | Done 2026-11-27 (corrected data) | 0.371 ± 0.036 | 78.7% |
| M0 without G001 | Done 2026-11-29 | 0.485 ± 0.015 | 55.6% |
| M1 without G001 | Done 2026-11-29 | 0.292 ± 0.022 | 80.4% |
| M2 without G001 | Done 2026-11-29 | 0.376 ± 0.020 | 69.9% |
| M5 without G001 | Done 2026-11-29 | 0.333 ± 0.025 | 79.9% |

Primary contrasts (95% bootstrap interval of the RMSE difference over alloys):

| Contrast | Question | Result |
| --- | --- | --- |
| M1 vs M0, original data | Does composition help? | −0.125 [−0.226, +0.009]: interval includes 0, so **not significant** by the protocol's rule (narrowly) |
| M1 vs M0, after G044 correction | Does composition help? | −0.131 [−0.236, −0.001]: interval just excludes 0, so **better** by the protocol's rule, on the edge |
| M5 vs M1 | Does ML add anything beyond physics? | +0.029 [−0.010, +0.073]: interval includes 0, so **same or worse**: ML adds nothing |
| M1 vs M0, without G001 | Does composition help? | −0.194 [−0.275, −0.088]: **better**, with margin |
| M5 vs M1, without G001 | Does ML add anything beyond physics? | +0.042 [+0.009, +0.084]: M5 is **worse** (interval excludes 0) |

**Outcome-table row (protocol §9), corrected data:** M1 vs M0 "better" and M5 vs M1 "same or worse" →
*"Composition matters; a physics-informed linear model is enough at this data size."* M1 vs M0 is
better only at the edge (upper end −0.001); on the original data it was "same", which would put the
project in the last row instead. Both facts belong on the poster.

**Without G001 (excluded 2026-11-29 under the single-crystal rule):** same row, now clearly: M1 vs
M0 is better with margin, and M5 is significantly worse than M1. Because the exclusion was
prompted by G001's errors, both the with- and without-G001 results are reported.

Secondary contrasts (pre-declared before each run, same method):

| Contrast | Question | Result |
| --- | --- | --- |
| M2 vs M1 | Does the physics form beat a generic linear fit? | +0.077 [+0.043, +0.118]: M2 is **worse**, so yes |
| M2 vs M0 | Does a generic linear fit with composition beat physics alone? | −0.054 [−0.151, +0.065]: not significant |
| M5 vs M0 | Does physics + ML beat physics alone? | −0.102 [−0.205, +0.021]: not significant |
| M4 vs M1, without G001 | Does physically constrained ML beat composition-aware physics? | +0.016 [−0.063, +0.107]: not significant |
| M4 vs M0, without G001 | Does constrained ML with composition beat physics alone? | −0.177 [−0.317, −0.019]: **better** |

Exploratory, added 2026-11-29 after the results above: the same models scored with ordinary
random splits look much better (M1 R² 0.68 → 0.88, within ×2 80% → 86%). See
[Random vs grouped splits](#random-vs-grouped-splits-exploratory).

Locked holdout: **scored once on 2026-11-30** (M1 RMSE 0.288, within ×2 78.2%, best of all models); see
[Locked holdout](#locked-holdout-scored-once).

Data note: one entry error (alloy G044, Hf 5.6 → 0 wt%) was found while diagnosing M1 and
corrected on 2026-11-25; both runs are reported. Alloy G001 (very likely the directionally
solidified MAR-M200 + Hf, not a single crystal) was excluded on 2026-11-29; both runs are
reported. Details in data/CLEANING.md.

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

## M1: composition-shifted Larson–Miller (original data)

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
  extrapolated far beyond the data it was learned from.
- Checked 2026-11-25 against the source spreadsheet (`data/raw/creeplife_superalloy.xlsx`): the
  macro, multi-scale and backup sheets give G044 Hf = 5.6, but the screened sheet (筛选) gives
  **Hf = 0.0** for all 4 of its rows (source_row 126, 150, 174, 186). These are the only rows whose
  Hf differs between the macro and screened sheets; every other checked column matches. G044's
  Al is also 5.6, so 5.6 in the Hf column looks like a value copied from the Al column. Two
  independent signs of an entry error, though not yet confirmed against the original paper.
- If 5.6 is an entry error, fixing it is allowed by the data rules (section 3, entry errors),
  but because it was found after seeing results, any rerun must be reported beside, not
  instead of, the numbers above.

## M1 after the G044 data correction

Run 2026-11-25, after setting G044's Hf from 5.6 to 0 wt% (evidence in data/CLEANING.md).
Same code, seed, splits, groups and holdout; only 4 Hf cells changed. Run outputs from before
the correction are kept locally in `results/before_G044_fix/`.

**M0 is unchanged** (it does not use composition): RMSE 0.473 ± 0.008, C = 13.83, identical to
the first run. **The grouped-element check is also unchanged** (it does not use Hf): RMSE
0.287 ± 0.008, contrast vs M0 −0.186 [−0.256, −0.094].

**Grouped CV, 10 repeats**

| Metric | M0 | M1 original | M1 after correction |
| --- | --- | --- | --- |
| RMSE (log₁₀ h) | 0.473 ± 0.008 | 0.347 ± 0.041 | 0.341 ± 0.048 |
| Within ×2 | 57.2% | 78.2% ± 2.0% | 80.0% ± 1.0% |
| MAE (log₁₀ h) | 0.345 | 0.229 ± 0.014 | 0.221 ± 0.014 |
| R² | 0.40 | 0.67 ± 0.08 | 0.68 ± 0.10 |

**Primary contrast M1 vs M0:** −0.131, 95% CI [−0.236, −0.001]. The interval now excludes 0,
but only just: the result is "better" by the protocol's rule with no margin. Per-repeat RMSE
0.30–0.47 (repeat 1 is the outlier at 0.466).

α chosen in the 50 outer folds: 0.01 ×11, 0.1 ×3, 1 ×6, 10 ×21, 100 ×9. Full fit: α = 1.

**Full development fit:** C = 14.56 (95% CI 12.59 to 17.32).

| Element | β (LMP per wt%) | 95% CI | CI sign | Expected (protocol §7) | Life factor per wt% at 1000 °C |
| --- | --- | --- | --- | --- | --- |
| Re | 152.3 | 79.0 to 209.3 | positive | + (largest) | ×1.32 |
| W | 108.0 | 50.9 to 154.1 | positive | + | ×1.22 |
| Ta | 66.2 | 0.3 to 130.2 | positive | + | ×1.13 |
| Al | 223.8 | −94.6 to 371.3 | includes 0 | + | ×1.50 |
| Mo | 80.7 | −65.8 to 177.2 | includes 0 | + (< W) | ×1.16 |
| Ti | 24.6 | −171.9 to 148.2 | includes 0 | small | ×1.05 |
| Cr | −60.0 | −122.2 to 6.6 | includes 0 | small or − | ×0.90 |
| Co | −5.7 | −36.5 to 17.4 | includes 0 | small or − | ×0.99 |
| C | −6428 | −10060 to −2007 | negative | not specified | — |
| B | −7362 | −10662 to −2595 | negative | not specified | — |
| Y | −3562 | −7984 to 1726 | includes 0 | not specified | — |
| Nb | 189.3 | −112.0 to 389.7 | includes 0 | not specified | — |
| Hf | 327.5 | −1189 to 1170 | includes 0 | not specified | — |

Sign check: high-confidence rows agree (Re, W positive; Re largest of the two). Ta agrees.
Al, Mo, Ti, Cr and Co are not resolved. All point estimates now point the expected way
(Ti, expected small, is +25 with a wide interval); Mo has turned positive and Mo < W as expected. The smaller α (1
instead of 100) gives larger, less shrunk coefficients and wider intervals. The trace elements
C, B and Y again take very large per-wt% values.

VIF: composition terms 1.8–8.1 (Hf/T now 2.5); physics terms unchanged. Sanity checks pass
(0 of 208 tests with life rising in T or stress; no implausible predictions).

### Exploratory (after the corrected run)

- The repeat-to-repeat spread is still large (± 0.048). The largest errors now come from
  **G001** (4 tests): M1 misses it by up to 3.1 log units in one repeat, while M0's mean error on
  it is 0.36. G001 is at the edge of the composition space: highest W (12), highest C (0.10) and,
  after the correction, the only alloy with Hf = 2.0 (next is 0.5). When G001 is a test alloy,
  the C and Hf coefficients are extrapolated.
- G001's composition (Cr 9, Co 10, W 12, Al 5, Ti 2, Hf 2, C 0.10, B 0.015) resembles MAR-M200 + Hf,
  a directionally solidified, grain-boundary-strengthened alloy rather than a single crystal.
  This is a question for the data rules (single crystals only), not evidence of an error, and
  **no change has been made**. Worth checking against the source paper.
- Reading for the poster: composition clearly carries information (the grouped model is
  stable and significant; M1's point estimate is a 28% cut in RMSE), but 13 free per-element
  coefficients on 83 alloys are fragile, mainly because of trace elements and edge alloys.
  This supports M5 keeping a simple physics backbone.

Reproduce: `uv run python scripts/run_m1.py` (seed 20261121, under a minute).

## M2: ridge on plain features

Run 2026-11-25 on the corrected development set (M2 is new, so there is no "before G044"
run), same 10 × 5 grouped splits as M0 and M1. Model: log₁₀ t_r = b₀ + Σ bᵢcᵢ + b_T/T + b_σ log₁₀σ,
13 elements in wt%, standard ridge with every feature penalised (protocol clarification of
25 Nov), α from {0.01, 0.1, 1, 10, 100} by inner grouped 3-fold CV. Code commit `46a23d3`.

**Grouped CV, 10 repeats** (same splits)

| Metric | M0 | M1 | M2 |
| --- | --- | --- | --- |
| RMSE (log₁₀ h) | 0.473 ± 0.008 | 0.341 ± 0.048 | 0.418 ± 0.064 |
| Within ×2 | 57.2% | 80.0% | 68.6% ± 5.6% |
| MAE (log₁₀ h) | 0.345 | 0.221 | 0.283 ± 0.038 |
| R² | 0.40 | 0.68 | 0.52 ± 0.15 |

Per-repeat M2 RMSE 0.30–0.52. α chosen in the 50 outer folds: 0.01 ×30, 0.1 ×5, 1 ×5, 10 ×2,
100 ×8. Full fit: α = 0.01 (bottom of the grid), intercept −5.063.

**Secondary contrasts:** M2 − M1 = +0.077, 95% CI [+0.043, +0.118]: the Larson–Miller form with
composition/T beats a generic linear fit on the same inputs. M2 − M0 = −0.054, 95% CI
[−0.151, +0.065]: adding composition without the physics form does not reliably beat physics alone.

**Full development fit** (bᵢ = change in log₁₀ life per wt%, the same at every temperature;
95% bootstrap CI over alloys at α = 0.01)

| Feature | Coefficient | 95% CI | CI sign | Expected | Life factor per wt% |
| --- | --- | --- | --- | --- | --- |
| Re | 0.113 | 0.029 to 0.167 | positive | + (largest) | ×1.30 |
| W | 0.096 | 0.038 to 0.147 | positive | + | ×1.25 |
| Ta | 0.070 | −0.004 to 0.129 | includes 0 | + | ×1.18 |
| Al | 0.194 | −0.109 to 0.332 | includes 0 | + | ×1.56 |
| Mo | 0.071 | −0.088 to 0.156 | includes 0 | + (< W) | ×1.18 |
| Ti | −0.003 | −0.229 to 0.102 | includes 0 | small | ×0.99 |
| Cr | −0.043 | −0.107 to 0.016 | includes 0 | small or − | ×0.91 |
| Co | 0.002 | −0.023 to 0.022 | includes 0 | small or − | ×1.00 |
| C | −4.49 | −9.11 to −0.96 | negative | not specified | — |
| B | −6.25 | −10.51 to −2.38 | negative | not specified | — |
| Y | −5.43 | −11.06 to −0.77 | negative | not specified | — |
| Nb | 0.144 | −0.143 to 0.311 | includes 0 | not specified | — |
| Hf | 0.248 | −0.302 to 2.185 | includes 0 | not specified | — |
| 1/T (K) | 19434 | 13489 to 25550 | positive | + (life falls as T rises) | — |
| log₁₀ σ | −4.31 | −5.55 to −2.99 | negative | − (life falls as σ rises) | — |

Agreement with M1: Re and W are again the only major elements with intervals clear of zero,
Re the larger per wt%; every major-element point estimate points the expected way. The
stress exponent (−4.3) is in the usual range for power-law creep. The trace elements C, B and
Y again take very large per-wt% values. Because M2's form fits worse than M1's, its
coefficient intervals are less trustworthy (a synthetic dry run with a Larson–Miller truth
produced spurious "significant" coefficients for M2); M1's coefficients remain the ones to
interpret.

**Sanity checks** (full fit): b_T > 0 and b_σ < 0 in the fit and in 100% of bootstrap refits,
so life falls with T and σ everywhere; 0 of 208 tests violate monotonicity; no implausible
predictions.

### Exploratory (after seeing M2 results)

- As for M1, the largest errors come from **G001**: M2 misses it by up to 2.96 log units
  (mean 1.04) while M0's mean error is 0.36; G001 alone gives 18% of M2's squared error. Next:
  G017, G097, G096, G083. G001's status (single crystal or a DS alloy like MAR-M200 + Hf) is
  still unchecked; nothing has been changed.
- The inner-CV RMSE of the full fit is not monotone in α (0.363 at 0.01, 0.615 at 10,
  0.467 at 100), another sign that a few edge alloys dominate the error.

Reproduce: `uv run python scripts/run_m2.py` (seed 20261121, under a minute).

## M5: M1 + boosted residuals

Run 2026-11-27 on the corrected development set, same 10 × 5 grouped splits. Model: M1 backbone
plus scikit-learn gradient boosting (depth 2, learning rate 0.05, subsample 0.8) on the plain
features, trained on M1's out-of-fold residuals within each training set (grouped 5-fold);
trees (100 or 300) chosen by inner grouped 3-fold CV (protocol clarification of 27 Nov). Code
commit `dc8d430`.

**Grouped CV, 10 repeats** (same splits)

| Metric | M0 | M1 | M5 |
| --- | --- | --- | --- |
| RMSE (log₁₀ h) | 0.473 ± 0.008 | 0.341 ± 0.048 | 0.371 ± 0.036 |
| Within ×2 | 57.2% | 80.0% | 78.7% ± 2.2% |
| MAE (log₁₀ h) | 0.345 | 0.221 | 0.233 ± 0.013 |
| R² | 0.40 | 0.68 | 0.63 ± 0.08 |

Per-repeat M5 RMSE 0.33–0.45. Trees chosen in the 50 outer folds: 100 ×38, 300 ×12; full fit 100.

**Primary contrast M5 vs M1:** +0.029, 95% CI [−0.010, +0.073]. The interval includes 0, and the
point estimate is slightly worse: the boosted correction does not improve on composition-aware
physics at this data size. **M5 vs M0** (secondary): −0.102 [−0.205, +0.021], not significant.

**Size of the correction** on unseen alloys (|M5 − M1|, out-of-fold): mean 0.091, 95th percentile
0.293, max 1.044 log₁₀ h.

**Sanity checks** (full fit): 0 of 208 tests with life rising in T or σ, although monotonicity is
not enforced; no implausible predictions.

### Exploratory (after seeing M5 results)

- The booster mostly learns alloy-specific offsets, not a general pattern. In the full fit its
  largest corrections are whole-alloy shifts: **G001** +2.46 log units on average (its mean M1
  out-of-fold residual is +2.55), G017 −0.70, G005 −0.62, G035 −0.56.
- Its top features (Ta 0.24, C 0.20, Hf 0.15, Cr 0.14) are the ones that single out G001 (Ta 0,
  C 0.10, the only Hf 2.0) and a few other edge alloys; T and σ get almost none (0.02 each).
  Importances are exploratory and describe what the booster used, not physics.
- On unseen alloys this helps G001 a little (RMSE 1.27 → 1.10) but hurts elsewhere: scoring
  every alloy except G001, M1 = 0.298 and M5 = 0.343. With one test per alloy for many alloys,
  alloy offsets learned in training do not carry over to new alloys.

Reproduce: `uv run python scripts/run_m5.py` (seed 20261121, about 30 s).

## Random vs grouped splits (exploratory)

Run 2026-11-29 on the corrected development set, **after** the M0–M5 results above, so this is
an exploratory extension: the protocol (section 8) pre-declares the random-vs-grouped comparison
for M4 only. Nothing here changes a primary or secondary result. Script `scripts/run_split_compare.py`.

Method: the usual repeated grouped 5-fold CV by alloy (same seed, so the grouped rows reproduce
the numbers above exactly), and ordinary random 5-fold CV over tests (10 repeats), where other
tests of the same alloy can be in training. Each model's inner tuning is unchanged.

| Model | Split | RMSE (log₁₀ h) | Within ×2 | Within ×3 | R² |
| --- | --- | --- | --- | --- | --- |
| M0 Larson–Miller | grouped | 0.473 ± 0.008 | 57.2% | 75.6% | 0.40 |
| | random | 0.437 ± 0.005 | 58.7% | 76.3% | 0.48 |
| M1 composition LMP | grouped | 0.341 ± 0.048 | 80.0% | 88.0% | 0.68 |
| | random | 0.215 ± 0.006 | 86.2% | 95.1% | 0.88 |
| M2 plain ridge | grouped | 0.418 ± 0.064 | 68.6% | 82.9% | 0.52 |
| | random | 0.308 ± 0.034 | 75.7% | 88.7% | 0.74 |
| M5 M1 + boosted residuals | grouped | 0.371 ± 0.036 | 78.7% | 86.4% | 0.63 |
| | random | 0.254 ± 0.035 | 87.3% | 93.9% | 0.82 |

**Known-alloy reference.** Larson–Miller curve plus one LMP offset per alloy, scored by exact
leave-one-out on the 170 tests from the 45 development alloys with ≥ 2 tests (predicting a new
condition for an alloy already seen): RMSE 0.150, within ×2 93.5%, within ×3 100%, MAE 0.120,
about R² 0.94 against the development-set spread (SD of log₁₀ life 0.609).

**Reading:**

- Random splits flatter every model that uses composition: RMSE falls by 0.11–0.13 log units
  and R² rises by 0.20–0.23. M0, which cannot tell alloys apart, gains least (0.473 → 0.437).
  The gain is the model recognising alloys it has already seen, not predicting new ones.
- Predicting new conditions for a known alloy is easy (93.5% within ×2); predicting a new
  alloy is the hard part. Published R² values around 0.92 on this dataset (Liu et al. 2020,
  abstract; split method not yet checked in the full text) are in the range random splits give here.
- The ranking can change with the split: under random splits M5 has the highest within-×2
  (87.3% vs M1's 86.2%), while under grouped splits M1 beats it on every metric. A random
  split would have suggested the ML correction helps.
- R² is low here partly by design: lives span only 30–6910 h (SD 0.61 decades), so the same
  error gives a lower R² than in a wide-range dataset. RMSE and within ×2 are the metrics to lead with.

Reproduce: `uv run python scripts/run_split_compare.py` (seed 20261121, about 1 min).

The table above is on the data **with** G001. The same comparison without G001 is in the next section.

## After excluding G001

Run 2026-11-29. Four rows of G001 removed under the single-crystal rule (evidence in
data/CLEANING.md); development set now 204 tests, 82 alloys. Same code, seed and holdout. Fold
assignments differ from the earlier runs because the alloy list changed, so compare
models within this section, not row by row with earlier sections. Outputs from before the
exclusion are kept locally in `results/before_G001_exclusion/`.

**Grouped CV, 10 repeats** (mean ± sd across repeats)

| Metric | M0 | M1 | M2 | M5 |
| --- | --- | --- | --- | --- |
| RMSE (log₁₀ h) | 0.485 ± 0.015 | 0.292 ± 0.022 | 0.376 ± 0.020 | 0.333 ± 0.025 |
| Within ×2 | 55.6% | 80.4% | 69.9% | 79.9% |
| MAE (log₁₀ h) | 0.354 | 0.201 | 0.261 | 0.216 |
| R² | 0.36 | 0.77 | 0.62 | 0.70 |

**Contrasts** (2,000 alloy-bootstrap draws)

| Contrast | Result | Reading |
| --- | --- | --- |
| M1 vs M0 (primary) | −0.194 [−0.275, −0.088] | better, with margin |
| M5 vs M1 (primary) | +0.042 [+0.009, +0.084] | worse |
| M2 vs M1 | +0.084 [+0.039, +0.122] | physics form beats generic linear |
| M2 vs M0 | −0.110 [−0.167, −0.031] | now better (was not significant) |
| M5 vs M0 | −0.152 [−0.248, −0.028] | now better (was not significant) |
| M1 grouped-element check vs M0 | −0.194 [−0.265, −0.095] | better (RMSE 0.291, within ×2 83.1%) |

Outcome row unchanged: *composition matters; a physics-informed linear model is enough.* M1's
repeat-to-repeat spread halves (± 0.048 → ± 0.022), confirming G001 drove most of it.

**M1 full fit:** α = 0.01, C = 14.91 (13.04 to 17.24).

| Element | β (LMP per wt%) | 95% CI | CI sign | Expected |
| --- | --- | --- | --- | --- |
| Re | 165.9 | 75.0 to 234.1 | positive | + (largest) |
| W | 115.5 | 54.6 to 170.2 | positive | + |
| Ta | 74.1 | −1.2 to 146.8 | includes 0 (just) | + |
| Al | 242.7 | −109.2 to 409.8 | includes 0 | + |
| Mo | 100.3 | −53.6 to 197.8 | includes 0 | + (< W) |
| Ti | 34.1 | −151.0 to 176.2 | includes 0 | small |
| Cr | −52.0 | −122.6 to 22.9 | includes 0 | small or − |
| Co | −3.3 | −37.3 to 16.8 | includes 0 | small or − |
| C, B | −5772, −6775 | both negative | negative | not specified |
| Y, Nb, Hf | −3366, 211, −184 | all include 0 | — | not specified |

Re and W remain the only major elements with intervals clear of zero, Re the larger; every
major-element point estimate points the expected way. Ta's interval now just touches 0.
Sanity checks pass for M0, M1, M2 and M5 (0 of 204 tests with life rising in T or σ; no
implausible predictions). M5 trees: 100 ×38, 300 ×12.

**Random vs grouped splits without G001** (exploratory, as above)

| Model | Grouped: RMSE / ×2 / R² | Random: RMSE / ×2 / R² |
| --- | --- | --- |
| M0 | 0.485 / 55.6% / 0.36 | 0.438 / 58.3% / 0.48 |
| M1 | 0.292 / 80.4% / 0.77 | 0.215 / 87.0% / 0.88 |
| M2 | 0.376 / 69.9% / 0.62 | 0.284 / 77.6% / 0.78 |
| M5 | 0.333 / 79.9% / 0.70 | 0.215 / 88.3% / 0.88 |

Known-alloy reference: RMSE 0.149, within ×2 94.6% (166 tests, 44 alloys). Under random
splits M5 ties M1 on RMSE and beats it on within ×2, while under grouped splits M5 is
significantly worse: the random split would have reversed the main ML conclusion.

Reproduce: `uv run python scripts/run_m0.py` (and m1, m2, m5, split_compare).

## M4: monotone gradient boosting

Run 2026-11-30 on the development set without G001 (204 tests, 82 alloys), same 10 × 5 grouped
splits as the "After excluding G001" section, so M0 and M1 here match those numbers exactly.
Model: scikit-learn HistGradientBoosting on the plain features, life monotone in 1/T (rising) and
log₁₀ σ (falling), learning rate 0.05, leaf size 1, no row subsampling (protocol clarification of
30 Nov: XGBoost replaced because it needs OpenMP); depth × trees from {2, 3} × {200, 500} by inner
grouped 3-fold CV. Code commit `75c568b`.

**Grouped CV, 10 repeats** (same splits)

| Metric | M0 | M1 | M4 |
| --- | --- | --- | --- |
| RMSE (log₁₀ h) | 0.485 ± 0.015 | 0.292 ± 0.022 | 0.308 ± 0.021 |
| Within ×2 | 55.6% | 80.4% | 76.1% ± 3.1% |
| MAE (log₁₀ h) | 0.354 | 0.201 | 0.220 ± 0.015 |
| R² | 0.36 | 0.77 | 0.74 ± 0.03 |

Chosen in the 50 outer folds: depth 2 / 500 trees ×36, depth 3 / 500 ×11, depth 3 / 200 ×2,
depth 2 / 200 ×1. Full fit: depth 2, 500 trees (inner RMSE 0.342; depth 3 is worse, 0.416–0.421).

**Secondary contrasts:** M4 − M1 = +0.016, 95% CI [−0.063, +0.107]: not significant, point estimate
slightly worse. M4 − M0 = −0.177 [−0.317, −0.019]: better. Physically constrained ML beats physics
alone but does not beat composition-aware physics; with M5, this is the second ML model that adds
nothing beyond M1.

**Grouped-element check** (Al+Ti+Ta, Re+W+Mo, Re, Cr, Co + 1/T, log₁₀ σ): RMSE 0.322 ± 0.021, within ×2
74.0%, R² 0.72; vs M0 −0.163 [−0.305, +0.007] (not significant, just), vs M1 +0.030 [−0.057, +0.137].
Same conclusion, slightly weaker.

**Shuffled-target control** (lives permuted across tests): R² −0.254 ± 0.051, RMSE 0.681. Passes
(threshold R² ≤ 0.05): no sign of leakage.

**Random vs grouped splits** (pre-declared for M4): random 5-fold RMSE 0.188 ± 0.017, within ×2 89.6%,
R² 0.90, against grouped 0.308 / 76.1% / 0.74. M4 gains the most from random splits of any model
(RMSE −0.120, R² +0.16) and under random splits would be the best model here, beating M1 (0.215 /
87.0% / 0.88); grouped by alloy, it is not better than M1. Flexible models learn alloy identity.

**SHAP on the full fit** (TreeExplainer; additivity error 5e−15). Mean |SHAP| in log₁₀ h:

| Rank | Feature | Mean \|SHAP\| |
| --- | --- | --- |
| 1 | 1/T | 0.212 |
| 2 | log₁₀ σ | 0.180 |
| 3 | Mo | 0.162 |
| 4 | Ta | 0.133 |
| 5 | Cr | 0.089 |
| 6 | W | 0.070 |
| 7 | C | 0.050 |
| 8 | Re | 0.049 |
| 9 | B | 0.044 |
| 10–15 | Al, Nb, Hf, Co, Ti, Y | ≤ 0.014 |

Mean Re SHAP by Re content: 0 wt% −0.044 (30 tests), 0–2.5 −0.028 (31), ~3 −0.027 (89),
~4 +0.035 (18), > 4.5 +0.129 (36).

**Agreement check (section 7):** temperature and stress rank first, as expected. Re and W do
**not** come next: Mo and Ta rank above both, and Re is 8th. This disagrees with M1 (Re and W the
only major elements with intervals clear of zero) and with metallurgy. Likely reason: Re, W, Mo and
Ta move together across alloy generations in this dataset, and trees split on whichever correlated
element separates the training alloys first, so credit is shared arbitrarily among them; SHAP
describes the model, not the physics. Re's effect does not level off: it rises steeply above
4 wt% (no sign of the brittle-phase penalty in this data). Both go on the poster as stated.

**Sanity checks** (full fit): 0 of 204 tests with life rising in T or σ (enforced); no implausible
predictions.

Reproduce: `uv run python scripts/run_m4.py` (seed 20261121, about 70 s; the script pins OpenMP to
one thread, which is ~17× faster on data this small and does not change results).

## Secondary analyses (protocol section 8)

Run 2026-11-30 on the development set without G001 (204 tests, 82 alloys), same 10 × 5 grouped
splits as the M4 section. Pre-declared in the protocol; script committed before running
(`7da1ffa`). Mean ± sd over CV repeats.

**Error by temperature third** (RMSE, log₁₀ h; within ×2 in brackets)

| Model | 760–950 °C (72 tests) | 951–1040 °C (77) | 1041–1200 °C (55) |
| --- | --- | --- | --- |
| M0 | 0.618 (53%) | 0.368 (71%) | 0.427 (38%) |
| M1 | 0.347 (78%) | 0.296 (77%) | **0.190 (88%)** |
| M2 | 0.488 (59%) | 0.310 (75%) | 0.277 (78%) |
| M4 | 0.376 (69%) | **0.292 (78%)** | 0.214 (83%) |
| M5 | 0.401 (79%) | 0.338 (76%) | 0.203 (88%) |

The low-temperature third is hardest for every model; M1 is best or within 0.01 of best in every
third. At 760–950 °C composition matters most (M0 → M1 cuts RMSE by 0.27).

**Error by alloy generation** (RMSE; within ×2 in brackets)

| Model | Re 0 (11 alloys, 30 tests) | Re > 0 and < 4 (120 tests) | Re ≥ 4 (54 tests) |
| --- | --- | --- | --- |
| M0 | 0.863 (31%) | 0.271 (70%) | 0.559 (38%) |
| M1 | 0.609 (28%) | **0.176 (92%)** | 0.215 (85%) |
| M2 | 0.724 (33%) | 0.252 (80%) | 0.314 (68%) |
| M4 | **0.513 (43%)** | 0.270 (81%) | **0.214 (84%)** |
| M5 | 0.728 (29%) | 0.184 (91%) | 0.221 (83%) |

**Re-free alloys are the main weakness:** every model misses them badly (M1 within ×2 only 28%).
They are few (11 development alloys) and varied (Ta 3.4–12, Ti 0–3.5, W 4–18.6 wt%); their W reaches
twice the highest W in any Re-bearing alloy (9.35), so predicting them means extrapolating the W
effect learned mostly from Re-bearing alloys. M4 does best on them (0.51), the one place where the nonlinear model helps; on
Re-bearing alloys M1 is as good or better. For second-generation alloys (~3% Re, the bulk of the
data) M1 is within ×2 for 92% of tests.

**Learning curve** (train on n random development alloys, test on the rest; 20 draws; RMSE)

| Training alloys | 5 | 15 | 30 | 45 | 60 | 75 |
| --- | --- | --- | --- | --- | --- | --- |
| M0 | 0.59 | 0.51 | 0.49 | 0.46 | 0.44 | 0.34 |
| M1 | 0.54 | 0.34 | 0.31 | 0.30 | 0.27 | 0.21 |
| M4 | 0.67 | 0.47 | 0.39 | 0.36 | 0.31 | 0.28 |

M1 leads at every size. M4 starts worst and improves fastest: the M4 − M1 gap shrinks from 0.13 at
15 alloys to about 0.04–0.07 at 60–75, so more data would likely narrow it further; nothing here
shows M4 overtaking M1. Above 60 training alloys the test set is only 7–22 alloys and the spread
between draws is 0.07–0.12, so the last points are noisy.

Reproduce: `uv run python scripts/run_secondary.py` (seed 20261121, about 2 min).

## Locked holdout (scored once)

Scored 2026-11-30 (a day early, by the author's decision; protocol clarification of 30 Nov), with
script `scripts/score_holdout.py` committed beforehand (`be34d52`). Each model refit on all 82
development alloys (G001 excluded) with its usual inner tuning, then scored once on the 21 holdout
alloys (55 tests). Single-crystal screen (Hf ≥ 0.75 or C ≥ 0.12 wt%): **no alloy flagged**, so
all 21 are scored and there is no "screened" variant.

| Metric | M0 | M1 | M2 | M4 | M5 |
| --- | --- | --- | --- | --- | --- |
| RMSE (log₁₀ h) | 0.370 | **0.288** | 0.310 | 0.297 | 0.486 |
| Within ×2 | 58.2% | **78.2%** | **78.2%** | 74.5% | 74.5% |
| Within ×3 | 80.0% | **89.1%** | 85.5% | 83.6% | 83.6% |
| MAE (log₁₀ h) | 0.300 | **0.218** | 0.231 | 0.221 | 0.292 |
| R² | 0.46 | **0.67** | 0.62 | 0.66 | 0.07 |

**Contrasts on the holdout** (95% interval from 2,000 bootstrap draws over the 21 holdout alloys)

| Contrast | Result | Reading |
| --- | --- | --- |
| M1 − M0 | −0.082 [−0.267, +0.091] | not significant (interval includes 0) |
| M5 − M1 | +0.198 [−0.037, +0.376] | not significant; point estimate much worse |
| M4 − M1 | +0.008 [−0.060, +0.127] | not significant |

**By generation** (RMSE; within ×2)

| Generation | Alloys / tests | M0 | M1 | M4 | M5 |
| --- | --- | --- | --- | --- | --- |
| Re 0 | 3 / 11 | 0.302; 55% | 0.505; 36% | 0.405; 55% | 1.020; 27% |
| Re > 0 and < 4 | 14 / 30 | 0.323; 63% | 0.213; 87% | 0.287; 80% | 0.198; 83% |
| Re ≥ 4 | 4 / 14 | 0.493; 50% | 0.172; 93% | 0.202; 79% | 0.167; 93% |

Sanity checks pass for all five models on the holdout (no life rising with T or σ; no implausible
predictions).

**Reading:**

- **M1 holds up on alloys never used for anything.** Holdout RMSE 0.288 vs grouped CV 0.292,
  within ×2 78% vs 80%: the cross-validation estimate was honest. M1 is the best model on every metric.
- **The ranking is the same as in CV:** M1 best, the ML models no better. With only 21 alloys
  the intervals are wide and none of the contrasts is significant on the holdout alone; the CV
  contrasts (82 alloys, 10 repeats) remain the primary evidence.
- **M0 does better on this holdout than in CV** (0.370 vs 0.485), so the M1 − M0 gap is smaller
  here. Most holdout alloys are mid-range ~3% Re alloys, close to M0's average alloy.
- **Re-free alloys are again the weak spot.** Same pattern as the CV secondary analysis.

**Exploratory (after scoring):** one Re-free alloy, **G037** (8 tests, 15% of the holdout; Ti 3.7,
Cr 10.6, Al 4.15, Ta 4.4, Hf 0.2: a legitimate single crystal, not flagged and not removed), drives
most of the error. M1 under-predicts its life by 0.52 log units on average (×3.3), M5 by 1.16 (×14);
M0 is nearly right (+0.05). Its Ti (3.7) is near the top of the development range, where the
booster's alloy-specific corrections extrapolate badly. Without G037 (for interpretation only):
M0 0.385, M1 0.205, M4 0.257, M5 0.185. The headline stays the all-alloy result.

Reproduce: the script refuses to run twice; predictions are in `results/holdout_predictions.csv`.
