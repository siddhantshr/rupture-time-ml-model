# Round 2 results: best achievable accuracy (exploratory)

Run 2026-12-03, once, after the plan and code were committed (`dc91169`, [PLAN.md](PLAN.md)).
Development set only (204 tests, 82 alloys, G001 excluded); same 10 × 5 grouped splits as M0–M6
(the recomputed M1 and M4 match the recorded runs exactly). Holdout not loaded. Reproduce:
`uv run python exploratory/r2/run_r2.py` (about 2.5 min on 7 cores), then `multiplicity.py` and
`inspect_huber.py` (both added after the run, as analyses of its saved outputs).

## In one paragraph

For alloys never seen in training, **the best reliable result is M1 fitted with a robust (Huber)
loss: RMSE 0.280 vs 0.292 for M1, within ×2 81% vs 80%**, a small gain that survives a correction for
having tried 14 models. Nothing more flexible does better: the pre-declared ensemble of all 14 reaches
0.286 (not significant), Gaussian-process and random-forest corrections make things worse, and
inner cross-validation on ~65 alloys cannot tell the models apart reliably. The limit is the data:
half of M1's squared error comes from two Re-free alloys, and two near-identical alloys in the data
differ in life by a factor of ~17. **If one creep test of the alloy is already known, the error on its
other conditions falls from 0.30 to 0.19 (within ×2: 80% → 91%); with two known tests, 0.17 (93%).**

## Part A: new alloys

Grouped CV, mean over 10 repeats. Contrast = RMSE difference vs M1 with 95% alloy-bootstrap interval,
and a Bonferroni interval for 13 looks (20,000 draws; `multiplicity.csv`).

| Model | RMSE | Within ×2 | vs M1, 95% CI | Bonferroni CI | Status |
| --- | --- | --- | --- | --- | --- |
| **Ensemble (pre-declared headline)** | 0.286 ± 0.016 | 79.7% | −0.006 [−0.032, +0.021] | [−0.044, +0.035] | honest; not significant |
| Select best (per fold) | 0.322 ± 0.026 | 77.2% | +0.030 [−0.000, +0.068] | — | honest; worse |
| **M1 Huber** | **0.280 ± 0.016** | **81.2%** | **−0.012 [−0.018, −0.004]** | **[−0.021, −0.002]** | **better, after correction** |
| M1 cubic | 0.286 ± 0.015 | 80.8% | −0.005 [−0.010, −0.001] | [−0.012, +0.001] | not after correction |
| M1 sign (β ≥ 0: Re, W, Ta, Mo, Al) | 0.288 ± 0.020 | 80.8% | −0.004 [−0.006, −0.001] | [−0.007, −0.001] | better, but tiny |
| M1 GLS | 0.289 ± 0.019 | 82.1% | −0.003 | n.s. | |
| M1 grouped | 0.291 ± 0.007 | 83.1% | −0.001 | n.s. | |
| M1 | 0.292 ± 0.022 | 80.4% | — | — | baseline |
| M4 desc | 0.301 ± 0.016 | 76.4% | +0.009 | n.s. | |
| M1 + RF comp | 0.304 ± 0.023 | 80.0% | +0.012 | n.s. | |
| M1 sqrt cubic GLS | 0.305 ± 0.019 | 79.4% | +0.014 | n.s. | |
| M4 | 0.308 ± 0.021 | 76.1% | +0.016 | n.s. | |
| M1 sqrt | 0.313 ± 0.017 | 79.1% | +0.021 [+0.001, +0.042] | n.s. | worse at 95% |
| M1 + GP comp+cond | 0.337 ± 0.026 | 78.1% | +0.046 | [+0.009, +0.097] | worse |
| M1 + GP comp | 0.355 ± 0.024 | 76.5% | +0.063 | [+0.019, +0.127] | worse |
| M0 | 0.485 ± 0.015 | 55.6% | +0.194 | [+0.046, +0.313] | worse |

**By subset** (RMSE, within ×2):

| Subset | Tests | M1 | M1 Huber | Ensemble | M4 |
| --- | --- | --- | --- | --- | --- |
| Re 0 | 30 | 0.609 (28%) | 0.584 (30%) | 0.587 (29%) | 0.513 (43%) |
| Re > 0 and < 4 | 120 | 0.176 (92%) | 0.168 (92%) | 0.196 (87%) | 0.270 (81%) |
| Re ≥ 4 | 54 | 0.215 (85%) | 0.210 (86%) | 0.173 (91%) | 0.214 (84%) |
| 760–950 °C | 72 | 0.347 (78%) | 0.331 (80%) | 0.355 (72%) | 0.376 (69%) |
| 951–1040 °C | 77 | 0.296 (77%) | 0.285 (77%) | 0.273 (81%) | 0.292 (78%) |
| 1041–1200 °C | 55 | 0.190 (88%) | 0.184 (89%) | 0.181 (88%) | 0.214 (83%) |
| All but G017 and G035 | 189 | 0.216 (86%) | 0.210 (87%) | 0.222 (85%) | 0.283 (80%) |

M1 Huber is as good as or better than M1 in every subset; the ensemble trades better Re ≥ 4 and mid-temperature
predictions for worse ~3% Re ones (it gives M4-type models ~40% of the weight).

**Why the robust fit helps** (`inspect_huber.py`, full development fit): it down-weights 49 of 204 tests,
mostly single tests of alloys far from the trend. The most down-weighted is G083, the alloy suspected
of a Ta entry error (it matches PWA 1480 except Ta 4 vs 12), then G103, G084, G085, G094, and the
René N4 family G017. With them down-weighted, the Re and W effects come out larger (Re 166 → 182,
W 116 → 127 LMP per wt%), the other major elements barely move, and the physics checks pass (0 of 204
tests with life rising in T or stress; no implausible lives).

**Why nothing bigger works:**

- **The data cannot choose between models.** Inner CV on ~65 alloys picked "M4 desc" in 17 of 50 folds and
  M1 grouped in 12, but those are not the best models outside; "select best" ends up worse than M1, and the
  ensemble weights change from fold to fold. Differences of ~0.01 between models are below what 82
  alloys can resolve.
- **Corrections learned from alloy-level residuals do not transfer to new alloys** (GP and RF corrections
  both worse; M5 showed the same). Alloy-level errors are not smooth in composition.
- **The error is concentrated where no composition model can reach** (`diagnose.py`): Re-free alloys are
  64% of M1's squared error; G017 (René N4 family, 9 tests) alone is 34% and G035 15%. G054, nearly the
  same composition as G017, lives ~17× longer than G017 relative to M1's prediction.
- **Ruled out before running:** heat-treatment schedules and a US-units provenance flag carry no usable
  signal; the spreadsheet's CALPHAD descriptors are unreliable (see `../m6_plan.md`).

## Part B: known alloys, calibrated with known tests

Same out-of-fold predictions (the model never trained on the alloy); k known tests shift that alloy's
other predictions by s × (mean error on the known tests), s = τ²/(τ² + σ²/k) estimated without that alloy.
Each target test counts once per repeat.

| Base | Known tests | Alloys / target tests | Shrinkage s | No calibration | Calibrated (s) | Full shift (s = 1) |
| --- | --- | --- | --- | --- | --- | --- |
| M1 | 1 | 44 / 166 | 0.69 | 0.302 (80%) | **0.188 (91%)** | 0.197 (88%) |
| M1 | 2 | 34 / 146 | 0.82 | 0.303 (82%) | **0.167 (93%)** | 0.169 (93%) |
| Ensemble | 1 | 44 / 166 | 0.69 | 0.297 (78%) | 0.186 (91%) | 0.195 (89%) |
| Ensemble | 2 | 34 / 146 | 0.81 | 0.300 (78%) | 0.165 (93%) | 0.168 (93%) |

One known test removes ~38% of the error (a typical factor of 2.0 → 1.5); two remove ~45%, close to the
known-alloy reference (0.149, all other tests of the alloy used) and to the repeat-test scatter (0.125).
The base model hardly matters here: the alloy's own test carries the information.

## For the poster (if used)

- New alloys: "a robust fit of composition-aware Larson–Miller is the best we can do reliably at 82
  alloys (×1.9 typical error); flexible ML and ensembles do not beat it." Consistent with the headline.
- Practical: "one creep test of a new alloy cuts the error on its other conditions by ~40% (91% of
  predictions within ×2)."
- Both are exploratory (after the holdout; protocol §2).

## Not done

- The holdout was not loaded. Scoring a frozen model (M1 Huber, and the ensemble) on it once is the
  only independent check left; deciding to do so after seeing these CV results must be labelled so.
- Combining Huber with the cubic curve and sign constraints was not run: it would be chosen after these
  results and needs data not used here to be judged.
