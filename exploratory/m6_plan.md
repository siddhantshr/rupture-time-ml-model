# M6 plan (draft, not yet committed or run)

Drafted 2026-12-03, after every M0–M5 result and the locked holdout were seen. Under protocol §2
everything here is **exploratory**: it can sit beside the headline, never replace it.

## 1. Ground rules

- **Scoreboard:** the same 10 × 5 grouped CV on the 82 development alloys (seed 20261121, same splits
  as the M4 section), and the paired alloy bootstrap (2,000 draws) for every contrast with M1.
- **One round.** Candidates, grids and the headline model are fixed in this file and committed with
  the code before anything runs ("Add M6 before running it"). Anything tried after seeing M6 numbers is
  labelled as a further exploratory round.
- **Holdout:** not used to design, tune or choose anything, and **not scored** in this round
  (decided 2026-12-03, before M6 runs). Scoring it later would be a decision made after seeing M6's
  CV results and must be labelled so.
- **Location:** everything for M6 lives in `exploratory/` (plan, code, tests, results write-up);
  outputs go to `exploratory/results/` (git-ignored). Nothing in `src/`, `scripts/`, RESULTS.md or the
  report changes, so it can be left off the poster entirely.
- **Design inputs used:** development-set results only: RESULTS.md, today's extra baselines
  (`scripts/run_extra_baselines.py`) and the checks in section 2. Nothing about any holdout alloy.

## 2. Evidence behind the design (development set only)

**Where M1's error sits.** M1 grouped CV RMSE 0.292 (MSE 0.085). Repeat tests (same alloy,
temperature and stress) scatter by 0.125, and the known-alloy reference is 0.149, so about 0.063 of
the 0.085 is alloy-level: composition effects M1 does not capture. That is what M6 has to attack.

**Composition effects differ between test conditions.** At the four common conditions, a composition-only
regression fitted on just the alloys tested there (extra baselines, E) gets close to or beats the global M1:

| Condition | Tests / alloys | Per-condition RMSE | M1 RMSE | M1 bias | M1 after removing its bias |
| --- | --- | --- | --- | --- | --- |
| 871 °C / 552 MPa | 25 / 25 | 0.191 | 0.235 | +0.070 | 0.224 |
| 982 °C / 276 MPa | 27 / 27 | 0.156 | 0.174 | −0.023 | 0.172 |
| 1040 °C / 137 MPa | 28 / 25 | 0.123 | 0.217 | +0.034 | 0.214 |
| 1093 °C / 138 MPa | 17 / 17 | 0.216 | 0.206 | −0.051 | 0.198 |

M1's bias at each condition is small, and removing it barely helps. So the per-condition gain comes
from composition coefficients that differ by condition, not from a wrong master curve. Caveat: alloys
tested at the same standard condition often come from the same study, so "condition" and "alloy
family / source" are partly confounded. A model that exploits this is still predicting unseen alloys
honestly, but the physics reading must say so.

**Already ruled out (extra baselines, 2026-12-03):** composition also shifting C (composition effect
linear in 1/T): +0.002 [−0.008, +0.015]; at% instead of wt%: −0.001; cubic master curve: −0.005
(significant but tiny). So a smooth parametric version of "effects vary with condition" does not
help, which points to a local, non-parametric one.

**Re-free alloys** are the other weak spot (M1 0.609, within ×2 28%; M4 is best there at 0.513):
their W reaches 18.6 wt% against ≤ 9.35 in Re-bearing alloys, so M1 extrapolates its W effect.

**Not used, and why:**

| Idea | Reason |
| --- | --- |
| Spreadsheet's CALPHAD descriptors (τ, DL, G, L, Ni3Al_fraction, sheet 多尺度数据集) | One constant per alloy (no temperature dependence); DL is impossible for 9 of 82 development alloys (one at 10⁻³, eight at ~10⁻²⁵ m²/s against ~10⁻²⁰); DL *rises* with Re (ρ = +0.57) although Re slows diffusion; G044's values were computed with the wrong Hf (5.6); units and conditions undocumented. To be noted in data/CLEANING.md |
| Heat treatment (6 columns) | Constant within every alloy, only 15 distinct schedules: it mostly tags the source study, so any gain could not be read as physics |
| Physics indices linear in composition (creep merit index Σxᵢ/Dᵢ, Md) | M1 is already linear in every element, so a linear index adds no information; only a non-linear use would, and that needs thresholds not available here |
| Composition-dependent stress slope (cᵢ·s/T) | Parametric variation already failed (above); with T and log σ correlated at −0.95, this is nearly the same axis |

## 3. Candidates

| ID | Model | Idea | Tuning (inner grouped 3-fold CV) |
| --- | --- | --- | --- |
| M1 | As before | Baseline and fallback | α as before |
| **M6L** | **Locally weighted M1** | Fit M1 globally, then for each test fit a local correction to it from the training tests near that test: a local intercept plus deviations of all 16 M1 coefficients (standardised scale), all ridge-penalised toward 0, i.e. toward the global M1. Weights w = exp(−d_c²/2h_c²) · exp(−d_x²/2h_x²), not renormalised, so a test with no close neighbours gets almost no correction. d_c: Euclidean distance in (1/T, log₁₀ σ); d_x: Euclidean distance in the 8 major elements (Re, W, Ta, Mo, Al, Ti, Cr, Co); both standardised on the training set | h_c ∈ {0.3, 1, ∞} × h_x ∈ {1.5, 3, ∞} × local penalty α_L ∈ {1, 10, 100}, jointly; the global M1 tunes its own α as before. (∞, ∞) is M1 up to a negligible correction |
| **M6M** | **M1 as a mixed model** | Alloy random intercept, fitted by GLS: tests of one alloy share an alloy effect, so an alloy with 9 tests stops counting 9× in the composition coefficients. Predicting a new alloy sets its effect to 0 | λ = σ²_alloy / σ²_test ∈ {0, 1, 3} jointly with α. λ = 0 is M1 |
| M4 | As before | Best on Re-free alloys | As before |
| **M6** | **Convex stack of M1, M6L, M6M, M4** | Weights ≥ 0 summing to 1, on a 0.1 grid (286 combinations), chosen to minimise RMSE of inner out-of-fold predictions; each base model is tuned inside each inner fold | Weights per outer training set |

**M6 (the stack) is the headline**, decided now. M6L, M6M and the selection frequencies are reported
to explain it; their individual contrasts are secondary (four looks, so read them with that in mind).

What each targets: M6L with small h_c reproduces the per-condition regressions where many alloys share a
condition and falls back to M1 elsewhere; small h_x lets a Re-free alloy learn mostly from Re-free
alloys instead of extrapolating W. M6M is a pure estimation fix. The stack lets M4 cover Re-free
alloys without hurting the rest.

## 4. What gets reported

- Grouped CV metrics (RMSE, within ×2, MAE, R²) for M6 and each component; M6 − M1 with 95% interval
  ("better" if it excludes 0); M6L − M1, M6M − M1 as secondary.
- By Re generation and temperature third, and at the four common conditions, to show whether the
  targeted weak spots moved.
- Explanation: chosen (h_c, h_x) and λ across the 50 outer folds; stack weights across folds.
- Sanity checks as for M1: plausible lives, and monotonicity in T and σ for every development alloy.
  Local fits can break monotonicity, so violations are counted and reported, as for M5; if more than
  5% of tests show one, M6L and M6 are flagged as physically inconsistent on the poster.

## 5. Realistic expectation

Even at the four common conditions M6L can only approach the per-condition numbers. If it does there
and matches M1 elsewhere, overall RMSE lands around 0.26–0.27 against 0.292; the noise floor is
~0.13–0.15. With 82 alloys, a 0.02–0.03 gain may still have an interval touching 0, and it is then
reported as "not significant".

## 6. Steps

1. `exploratory/m6.py` (M6L, M6M, stack; imports M1 and M4 from `creep` unchanged),
   `exploratory/test_m6.py` (synthetic data: M6L at h = ∞ matches M1; M6M at λ = 0 equals M1; GLS
   down-weights a duplicated alloy; stack weights on the simplex), `exploratory/run_m6.py`.
   Commit "Add M6 (exploratory) before running it" with this file.
2. Run once: `uv run python exploratory/run_m6.py`. Write `exploratory/RESULTS_M6.md`; commit.
3. Only if the poster uses it: one exploratory panel; headline unchanged.

The per-condition numbers in section 2 come from `scripts/run_extra_baselines.py`
(`results/extra/`), which is not yet committed.
