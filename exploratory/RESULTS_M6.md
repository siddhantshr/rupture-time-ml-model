# M6 results (exploratory, after the holdout)

Run 2026-12-03, once, on the development set (204 tests, 82 alloys, G001 excluded), same 10 × 5
grouped splits as M1 and M4 (seed 20261121). Code and plan committed before the run (`890c1d3`,
[m6_plan.md](m6_plan.md)). The recomputed M1 and M4 out-of-fold predictions match the recorded runs
exactly. Holdout not loaded or scored. Reproduce: `uv run python exploratory/run_m6.py` (about 2.5 min).

## Headline

**M6 (stack) − M1 = −0.006, 95% CI [−0.020, +0.013]: not significant.** M6 is marginally better
on RMSE and more stable across repeats, but does not improve on M1 in a way this data can confirm.
The plan's expectation (0.26–0.27) was not met.

| Metric | M1 | M4 | M6L | M6M | **M6** |
| --- | --- | --- | --- | --- | --- |
| RMSE (log₁₀ h) | 0.292 ± 0.022 | 0.308 ± 0.021 | 0.297 ± 0.017 | 0.288 ± 0.023 | **0.286 ± 0.015** |
| Within ×2 | 80.4% | 76.1% | 81.0% | 81.7% | 80.0% |
| MAE (log₁₀ h) | 0.201 | 0.220 | 0.196 | 0.197 | 0.196 |
| R² | 0.77 | 0.74 | 0.76 | 0.77 | 0.78 |

| Contrast | RMSE difference [95% CI] | Reading |
| --- | --- | --- |
| **M6 − M1 (headline)** | −0.006 [−0.020, +0.013] | not significant |
| M6L − M1 | +0.006 [−0.008, +0.019] | not significant; point estimate worse |
| M6M − M1 | −0.003 [−0.012, +0.005] | not significant |
| M6 − M4 | −0.022 [−0.095, +0.045] | not significant |

## Where it moved

RMSE (within ×2):

| Subset | Tests | M1 | M4 | M6L | M6M | M6 |
| --- | --- | --- | --- | --- | --- | --- |
| Re 0 | 30 | 0.609 (28%) | **0.513 (43%)** | 0.633 (29%) | 0.603 (32%) | 0.598 (29%) |
| Re > 0 and < 4 | 120 | 0.176 (92%) | 0.270 (81%) | 0.177 (91%) | **0.167 (93%)** | 0.183 (89%) |
| Re ≥ 4 | 54 | 0.215 (85%) | 0.214 (84%) | 0.202 (87%) | 0.223 (83%) | **0.185 (90%)** |
| 760–950 °C | 72 | 0.347 (78%) | 0.376 (69%) | 0.355 (78%) | 0.342 (80%) | 0.343 (74%) |
| 951–1040 °C | 77 | 0.296 (77%) | 0.292 (78%) | 0.301 (78%) | 0.289 (78%) | **0.284 (80%)** |
| 1041–1200 °C | 55 | 0.190 (88%) | 0.214 (83%) | 0.190 (89%) | 0.195 (88%) | 0.189 (88%) |
| 871 °C / 552 MPa | 25 | 0.234 | 0.214 | 0.241 | 0.222 | **0.206** |
| 982 °C / 276 MPa | 27 | 0.173 | 0.186 | 0.172 | 0.171 | **0.155** |
| 1040 °C / 137 MPa | 28 | 0.217 | 0.188 | 0.202 | 0.205 | **0.180** |
| 1093 °C / 138 MPa | 17 | 0.205 | 0.234 | 0.211 | 0.206 | 0.215 |

## Reading

- **The local idea (M6L) did not deliver.** Inner CV mostly chose a narrow condition window
  (h_c = 0.3 in 25 of 50 folds), but the gain at the common conditions is small (1040 °C: 0.217 → 0.202)
  and it loses slightly elsewhere. The per-condition regressions' advantage (0.123 at 1040 °C) does not
  carry over once the composition fit must also work for every other alloy, so it was probably
  partly a within-study effect (alloys tested at one standard condition tend to come from one source).
- **Composition-local weighting did not fix Re-free alloys** (M6L 0.633 vs M1 0.609). Only M4 helps
  there, and the stack gives it too little weight on Re-free tests to matter (0.598).
- **The stack's gains come from mixing M4 in**, at the common conditions and for Re ≥ 4 alloys, where
  M1 and M4 make different errors. Mean weights across folds: M6L 0.40, M4 0.34, M6M 0.18, M1 0.08;
  the weights vary a lot between folds (31 distinct combinations in 50 folds), a sign that no
  combination is clearly better.
- **M6M (count alloys, not tests)** helps second-generation alloys a little (0.176 → 0.167) and is the
  most consistent single change, but not significantly.
- **Stability:** M6's repeat-to-repeat spread is the lowest of any model (± 0.015 vs ± 0.022 for M1).
- **Physics checks pass:** for the full development fits of M6L, M6M and M6, 0 of 204 tests show
  life rising with T or stress, and no implausible predictions.

**Conclusion, consistent with the main result:** at 82 alloys, composition-aware Larson–Miller (M1)
is not meaningfully beaten by local fitting, mixed-model weighting or ensembling with ML. The remaining
error is mostly alloy-level and is not recoverable from composition with this much data; the one
clear weak spot (Re-free alloys, high W) needs more Re-free alloys, not a more flexible model.

Per the plan, there is no second round on this data.

## Full development fit

M6L chose h_c = 0.3, h_comp = ∞, α_L = 10; M6M chose λ = 1, α = 0.01; stack weights M6L 0.2,
M6M 0.6, M4 0.2, M1 0 (inner RMSE 0.287 vs 0.304 for M1 alone).
