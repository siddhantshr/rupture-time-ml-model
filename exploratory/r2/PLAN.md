# Round 2: best achievable accuracy, from scratch (exploratory)

Requested by the author on 2026-12-03, after M6. Everything here is exploratory (protocol §2), lives
in `exploratory/r2/`, and changes nothing in `src/`, `scripts/`, RESULTS.md or the report.
Development set only (82 alloys, 204 tests, G001 excluded); the holdout is never loaded.

## 1. What the diagnostics say (`diagnose.py`, `check_rows.py`, dev only)

- **Re-free alloys carry 64% of M1's squared error** (30 of 204 tests). Two alloys dominate:
  **G017** (René N4 family, 9 tests, over-predicted ×5.8) is 34% of all squared error and
  **G035** (Co-free, 6 tests, over-predicted ×4.3) another 15%.
- **This is partly unrecoverable scatter between alloys:** G054, almost the same composition as G017
  (W 6.5, Ta 4.4, Ti 3.2, Cr 10.1, Re 0), is *under*-predicted ×3. No composition model can put
  two near-identical alloys a factor ~17 apart.
- **No entry errors found** in the four worst alloys across the five raw sheets. Suspected but
  unconfirmed: G083 matches PWA 1480 (= G005) except Ta 4 vs 12, with PWA 1480's heat treatment.
  The data are left unchanged so every number stays comparable with M0–M6.
- **Ruled out as features:** heat-treatment schedules (shared schedules have near-zero mean M1 residual,
  so no usable source signal); a US-units "provenance" flag (errors are larger in patent-style data, 0.33
  vs 0.16, but the offset between groups is only 0.08); the spreadsheet's CALPHAD descriptors (broken,
  see `../m6_plan.md`).
- **Implication:** realistic gains come from (a) fits that are not dragged around by a few
  extreme alloys, (b) less linear extrapolation in composition, (c) combining models that fail
  differently. Expect a modest improvement, not a large one.

## 2. Part A: new alloys (the main question)

**Scoreboard:** the same 10 × 5 grouped CV splits as M0–M6 (seed 20261121), RMSE of log₁₀ life,
paired alloy bootstrap (2,000 draws) for contrasts with M1.

**Candidate library** (fixed now; every member keeps the Larson–Miller backbone or monotone T/σ):

| Name | What it is | Why |
| --- | --- | --- |
| M0 | Larson–Miller, fitted C | Composition-free anchor; fails differently |
| M1 | As before | Baseline |
| M1 cubic | Master curve cubic in log σ | Small, significant gain in the extra baselines |
| M1 sqrt | √cᵢ/T instead of cᵢ/T | Solid-solution strengthening scales roughly with √c: less extrapolation at high W |
| M1 GLS | Random alloy intercept, λ ∈ {1, 3, 10} | Heavily tested alloys (G017: 9 tests) stop dominating |
| M1 Huber | Huber loss (k = 1.345, IRLS) | Extreme alloys pull the coefficients less |
| M1 sign | β ≥ 0 for Re, W, Ta, Mo, Al (expected-sign table) | Physics prior, lower variance |
| M1 grouped | Composition as 5 element groups | Fewer coefficients |
| M1 sqrt cubic GLS | The three fixes above together | Combination |
| M4 | As before (monotone boosting) | Best on Re-free alloys; does not extrapolate linearly |
| M4 desc | M4 + refractory sum, γ′-former sum, Re-free flag | Compact axes for trees |
| M1 + GP comp | M1 plus a Gaussian process on M1's out-of-fold residuals, inputs = 8 major elements | Alloy-level correction that shrinks to 0 away from data |
| M1 + GP comp+cond | Same, inputs also 1/T and log σ | Condition-dependent correction |
| M1 + RF comp | M1 plus a heavily regularised random forest (leaf ≥ 8) on residuals, composition only | Bagged alternative to M5's boosting |

Every linear member tunes α (and λ) by grouped 3-fold CV inside its training data, as M1 does.

**Headline model (fixed now): greedy ensemble selection** (Caruana et al., 2004) over the library:
inside each outer training set, grouped 5-fold CV gives out-of-fold predictions of every member; members
are added one at a time, with replacement, 30 times, each time the one that most lowers RMSE of the
running average. The final weights are the pick frequencies. So selection is part of the procedure,
and the outer CV score of the ensemble is an honest estimate for new alloys.

**Also reported:** "select best" (the single member with the lowest inner RMSE, chosen per fold) and
every member's own outer CV score. The best member's score is selection-biased (14 looks) and is
labelled so; only the ensemble and select-best numbers are honest.

**Breakdowns:** Re generation, temperature thirds. **Checks:** monotonicity in T and σ and plausible lives
for the ensemble fitted on all development data.

## 3. Part B: known alloys (a different, practical question)

If one creep test of an alloy is already available, how well are its other conditions predicted?
Uses Part A's out-of-fold predictions, so the model never trained on that alloy: reveal k tests of
the alloy (k = 1 for alloys with ≥ 2 tests, k = 2 for alloys with ≥ 3), shift the alloy's predictions by
s × (mean error on the revealed tests), score the remaining tests. s = τ² / (τ² + σ²/k) is the
standard shrinkage (random-effect BLUP), with τ² (between-alloy) and σ² (within-alloy) variance of the
out-of-fold residuals estimated leaving that alloy out. Reported against no calibration on the
same tests, and for s = 1 (full shift).

## 4. Rules

- Code, tests and this plan are committed before the run ("Add round 2 before running it").
- One run. Everything produced is reported, including members that lose.
- Holdout: not loaded here. If the author later decides to score the frozen ensemble once, that
  decision comes after these CV results and is labelled post-hoc.
