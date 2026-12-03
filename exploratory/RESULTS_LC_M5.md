# M5 learning curve, compared with M1 (exploratory)

Run 2026-12-03, once, after the script was committed (`b893b71`, paired comparison added in
`214d673`; a first run crashed at n = 5 before producing any result, fixed in the next commit).
Development set only; holdout not loaded. Exploratory because it comes after the holdout was scored
(protocol §2). Reproduce: `uv run python exploratory/lc_m5.py` (about 1 min).

Same procedure and draws as the recorded learning curve (`scripts/run_secondary.py`): train on n
random development alloys, test on all the others, 20 draws per n, seed 20261121. The rerun M1 matches
`results/secondary_learning_curve.csv` exactly, so M5 saw the same alloy subsets as M0, M1 and M4.

## Result

RMSE on unseen alloys (mean over 20 draws). M5 − M1 is paired (same draws); "M5 wins" is the share
of draws where M5 has the lower RMSE.

| Training alloys | M0 | M1 | M4 | M5 | M5 − M1 (sd) | M5 wins |
| --- | --- | --- | --- | --- | --- | --- |
| 5 | 0.59 | 0.54 | 0.67 | not fittable | — | — |
| 10 | 0.53 | 0.42 | 0.56 | 0.53 | +0.110 (0.107) | 10% |
| 15 | 0.51 | 0.34 | 0.47 | 0.43 | +0.083 (0.106) | 25% |
| 20 | 0.52 | 0.36 | 0.49 | 0.42 | +0.060 (0.070) | 15% |
| 25 | 0.50 | 0.32 | 0.41 | 0.38 | +0.061 (0.092) | 25% |
| 30 | 0.49 | 0.31 | 0.39 | 0.37 | +0.057 (0.061) | 20% |
| 35 | 0.50 | 0.31 | 0.38 | 0.35 | +0.035 (0.066) | 30% |
| 40 | 0.48 | 0.30 | 0.37 | 0.34 | +0.038 (0.055) | 30% |
| 45 | 0.46 | 0.30 | 0.36 | 0.34 | +0.036 (0.033) | 10% |
| 50 | 0.51 | 0.33 | 0.36 | 0.35 | +0.022 (0.054) | 25% |
| 55 | 0.45 | 0.28 | 0.31 | 0.30 | +0.015 (0.048) | 35% |
| 60 | 0.44 | 0.27 | 0.31 | 0.29 | +0.024 (0.049) | 35% |
| 65 | 0.46 | 0.29 | 0.33 | 0.32 | +0.032 (0.056) | 20% |
| 70 | 0.38 | 0.23 | 0.29 | 0.30 | +0.066 (0.051) | 0% |
| 75 | 0.34 | 0.21 | 0.28 | 0.25 | +0.039 (0.081) | 30% |

- **M1 beats M5 at every training size**, and M5 is better in at most about a third of the draws at
  any size. Adding a booster on M1's residuals costs accuracy rather than adding it.
- **The gap narrows with data**: from +0.11 at 10 alloys to about +0.02–0.03 at 50–65. Above 60
  training alloys the test set is only 7–22 alloys, so those points are noisy (the bump at 70 is
  likely noise); nothing shows M5 catching M1 within 75 alloys.
- **M5 beats M4 up to about 50 alloys** (it starts from M1, so it is never as poor as a
  from-scratch booster), and the two are similar from 55 alloys up.
- **At 5 alloys M5 cannot be fitted**: its inner tuning split leaves about 3 alloys, too few for
  its 5-fold residual step. All 20 draws were fittable from 10 alloys up.

Consistent with the main results: M5 did not beat M1 in grouped CV or on the holdout.
