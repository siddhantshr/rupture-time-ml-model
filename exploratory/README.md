# exploratory/

Work done after the locked holdout was scored (2026-11-30). Under protocol §2 it is exploratory: it
may sit beside the headline result, never replace it, and it may be left off the poster entirely.
Nothing here changes `src/`, `scripts/`, RESULTS.md or the report.

| File | Contents |
| --- | --- |
| `m6_plan.md` | M6 plan, committed before M6 was run |
| `m6.py` | M6L (locally weighted M1), M6M (M1 as a mixed model), M6 (convex stack with M1 and M4) |
| `test_m6.py` | Synthetic-data tests: `uv run pytest exploratory/` |
| `run_m6.py` | Grouped CV, contrasts, breakdowns, sanity checks: `uv run python exploratory/run_m6.py` |
| `RESULTS_M6.md` | Results (run 2026-12-03): M6 − M1 = −0.006, not significant |
| `lc_m5.py`, `RESULTS_LC_M5.md`, `plot_lc_m5.py` → `figures/fig_lc_m5.pdf` | M5 learning curve (left out of the secondary analysis for time), same draws as M0/M1/M4, paired vs M1: M1 is better at every size; the gap shrinks from +0.11 (10 alloys) to ~+0.02–0.04 (50–75) |
| `r2/` | Round 2, "best achievable, from scratch": `PLAN.md` (committed before running), `diagnose.py` and `check_rows.py` (where the error lives), `lib.py` (14-model library, ensemble selection, calibration), `test_r2.py`, `run_r2.py` (`uv run python exploratory/r2/run_r2.py`), `multiplicity.py` and `inspect_huber.py` (post-run analyses), `RESULTS.md`: best reliable new-alloy model is M1 with a Huber loss (0.280 vs 0.292, survives multiplicity correction); one known test of the alloy brings 0.30 → 0.19 |

Outputs go to `exploratory/results/` and `exploratory/r2/results/` (both git-ignored). The holdout is never loaded.
