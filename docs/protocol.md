# Creep Poster: ML Game Plan

Nov 19, 2026 · @Siddhant

A nested ladder of physics-informed models, judged by a protocol fixed before any result is seen, so whatever the data says becomes a strong, defensible poster.

## 1. Strategy on one page

The plan wins by design, not by luck: a strong physics baseline, a ladder of models that each add one idea, and a protocol fixed before any result is seen.

| Lever | What it means | Why it matters |
| --- | --- | --- |
| Strong baseline | Larson–Miller with its constant C fitted, not fixed at 20 | Beating a weak baseline impresses nobody; beating a strong one does |
| Physics-informed ladder | Models nested so each step adds one thing: composition, then nonlinearity | Each comparison answers a clear question, so even a "no" is a finding |
| Locked protocol | Features, models, metrics and splits written down before modelling | You get one honest shot, with no accidental tuning to the test data |

**The key idea: Larson–Miller is already a linear model.** Rearranging the master curve gives log life as a linear function of a few physics features (section 4). So the baseline, and a composition-aware version of it, can be fitted with ordinary linear regression. ML then only has to add what the physics misses.

**Why this suits small data.** Published single-crystal creep datasets typically hold a few hundred tests but only tens of distinct alloys. Composition effects are learned from the number of alloys, not the number of tests. So composition models stay simple, and physics carries the temperature and stress dependence.

**What "favourable" means here.** A clear, defensible answer to two questions: does composition help, and does ML help beyond physics? Cherry-picking a best-looking number would be easy for a judge to spot and would undercut the poster. The locked protocol prevents it, and section 9 shows every outcome still makes a good poster.

## 2. Ground rules: the one-shot protocol

Commit these to git with a date before running any model. Anything decided after seeing results is labelled exploratory.

- [ ] Primary metric: RMSE of log₁₀ rupture life, on alloys unseen in training
- [ ] Primary comparisons fixed now: M1 vs M0 (does composition help?) and M5 vs M1 (does ML nonlinearity help on top of physics?)
- [ ] All six models reported, including the ones that lose
- [ ] Hyperparameters tuned only inside training folds (nested CV), from the small grids in section 5
- [ ] Data rules (section 3) applied before modelling; no test removed later because a model predicts it badly
- [ ] Expected-sign table (section 7) agreed with your guide and committed before results
- [ ] Locked holdout scored exactly once, on 1 Dec, if the dataset qualifies (section 6)
- [ ] Random seeds fixed; every number on the poster produced by a script
- [ ] Ideas that come after seeing results are reported as exploratory, never as the main result
- [ ] Every important result is recorded in `RESULTS.md` (committed, with its date) as soon as it is produced; the report is written from that file. Large per-row outputs such as out-of-fold predictions stay in `results/`, which git ignores *(added 20 Nov 2026, after M0; a record-keeping rule, no change to the analysis)*

## 3. Data rules: which tests count

These rules are applied once, before any modelling, and never revisited because of a result.

| Rule | Decision | Reason |
| --- | --- | --- |
| Alloy class | Single-crystal Ni superalloys only | Keeps mechanisms comparable |
| Orientation | \[001\] tests only, where stated | Creep life depends strongly on crystal orientation |
| Unfinished tests (runouts) | Exclude | Life is only a lower bound, not a rupture time |
| Composition | Nominal wt%, Ni as balance; elements not added = 0 | Consistent across sources |
| Alloy names | Normalise spellings, e.g. CMSX-4 and CMSX4 | One alloy under two names leaks across folds |
| Same alloy, different heat treatment | Same alloy group | Conservative: prevents leakage |
| Same test in two sources | Keep once | Duplicates inflate accuracy |
| Rare elements | Drop an element column if fewer than 3 alloys contain it | No effect can be learned from 1–2 alloys |
| Entry errors | Fix against the source; spot-check 10% of rows | Every later number depends on this |

**Record before modelling** (these go on the poster): number of tests, number of alloys, tests per alloy, and the temperature, stress and life ranges.

Only descriptive checks are allowed at this stage: counts, ranges, and correlations between elements. No model scores until the protocol is committed.

## 4. Features: physics-informed inputs

Give the models the variables physics says matter, in the form physics says they enter. This is what lets a few hundred tests go a long way.

**From Larson–Miller to features.** The master curve says LMP is a smooth function of stress. Write s = log₁₀ σ (σ in MPa, T in kelvin) and take a quadratic:

```latex
T\,(C + \log_{10} t_r) = a_0 + a_1 s + a_2 s^2
```

Divide both sides by T, then subtract C from both sides:

```latex
\log_{10} t_r = a_0\,\frac{1}{T} + a_1\,\frac{s}{T} + a_2\,\frac{s^2}{T} - C
```

The unknowns a₀, a₁, a₂ and C appear linearly. So the LMP baseline is a linear regression on three features, 1/T, s/T and s²/T, with intercept −C. Fitting C instead of fixing it at 20 makes the baseline as strong as it can be.

**Adding composition the physical way.** Let composition shift the master curve: an alloy with more Re carries the same stress at a higher LMP. With cᵢ the wt% of element i:

```latex
T\,(C + \log_{10} t_r) = a_0 + a_1 s + a_2 s^2 + \sum_i \beta_i\, c_i
```

Dividing by T and subtracting C exactly as before:

```latex
\log_{10} t_r = \frac{a_0 + a_1 s + a_2 s^2}{T} + \sum_i \beta_i\,\frac{c_i}{T} - C
```

Still linear, now with extra features cᵢ/T. Physical meaning: LMP = Q / (2.303 R), so each βᵢ is roughly how much one wt% of element i raises the effective activation energy for creep. You expect β for Re and W to be positive.

**Feature sets**

| Set | Features | Used by |
| --- | --- | --- |
| P (physics) | 1/T, s/T, s²/T | M0 |
| P + composition/T | P plus cᵢ/T for each kept element | M1 |
| Plain | Element wt%, 1/T, log₁₀ σ | M2, M3, M4, and M5's correction |
| Grouped (ablation) | Al+Ti+Ta (γ′ formers), Re+W+Mo (refractory), Re, Cr, Co | Robustness check for M1 and M4 |

The grouped set tests whether conclusions survive when correlated elements are combined. This matters because Re and W tend to rise together across alloy generations.

## 5. Model ladder

Six models, nested so each step adds one idea, all run through the same folds. M0 → M1 → M5 is the main ladder; M2–M4 show what generic ML does.

| ID | Model | Adds | Question it answers | Tuning grid (inner CV) |
| --- | --- | --- | --- | --- |
| M0 | LMP master curve with fitted C (linear regression on P) | Baseline | How good is classical physics alone? | None |
| M1 | Composition-shifted LMP (ridge on P + composition/T) | Composition, linearly | Does composition help? | Ridge α: 0.01, 0.1, 1, 10, 100 |
| M2 | Ridge on plain features | Generic linear fit | Does the physics form beat a generic linear fit? | Ridge α as above |
| M3 | Random forest | Nonlinearity, unconstrained | How does a standard ML model do? | Min leaf 1, 3, 5; max features 0.5, 1.0 |
| M4 | Gradient boosting, monotone in T and σ | Nonlinearity with physics constraints | Does physically constrained ML do better? | Depth 2, 3; trees 200, 500 |
| M5 | M1 plus shallow gradient boosting on M1's residuals | ML correction on top of physics | Does ML add anything beyond composition-aware physics? | Depth 2; trees 100, 300 |

Fixed settings: learning rate 0.05 and row subsampling 0.8 for the boosting models, 500 trees for the forest, all random seeds fixed. Features are standardised inside each fold for M1 and M2.

*Clarification (added 25 Nov 2026, before any M1 result): in M1 the ridge penalty applies to the composition terms cᵢ/T only; the three physics terms 1/T, s/T, s²/T are unpenalised, so a very large α reduces M1 exactly to M0. α is chosen by grouped 3-fold CV inside each outer training set; the full-data fit chooses it the same way on all development alloys, and βᵢ intervals come from 2,000 alloy-bootstrap refits at that α.*

*Clarification (added 25 Nov 2026, before any M2 result): M2 is standard ridge, so every plain feature (element wt%, 1/T, log₁₀ σ) is penalised; α is chosen by grouped 3-fold CV inside each outer training set, as for M1. M2 vs M1 (does the physics form beat a generic linear fit?) and M2 vs M0 are secondary contrasts, computed with the same paired alloy bootstrap; they do not replace the two primary contrasts.*

*Clarification (added 27 Nov 2026, before any M5 result): M5's booster is trained on M1's out-of-fold residuals within each training set (grouped 5-fold over its alloys), so every residual comes from an M1 that never saw that alloy. The booster is scikit-learn GradientBoostingRegressor (depth 2, learning rate 0.05, row subsampling 0.8, fixed seed) on the plain feature set; the number of trees (100 or 300) is chosen by grouped 3-fold CV inside each outer training set, using staged predictions. Monotonicity in T and σ is not enforced for M5; violations are counted and reported (section 8). M5 vs M1 is the second primary contrast; M5 vs M0 is secondary.*

*Clarification (added 30 Nov 2026, before any M4 result, and after G001 was excluded): M4 is scikit-learn HistGradientBoostingRegressor on the plain feature set (element wt%, 1/T, log₁₀ σ), with predicted log life constrained to rise with 1/T and fall with log₁₀ σ; composition is unconstrained. XGBoost was planned but needs a system OpenMP library not installed here. HistGradientBoosting has no row subsampling, so M4 departs from the fixed 0.8 subsampling; other settings: learning rate 0.05, leaf size 1, no L2 penalty, no early stopping, fixed seed. Depth (2, 3) and trees (200, 500) are chosen jointly by grouped 3-fold CV inside each outer training set (staged predictions). M4 vs M1 and M4 vs M0 are secondary contrasts (same paired alloy bootstrap); they do not change the two primary contrasts. Also pre-declared for M4: the grouped-element robustness check (section 4) with contrasts vs M0 and M1; the shuffled-target control (lives permuted across all development tests with the fixed seed, same grouped CV; pass if mean R² ≤ 0.05); random vs grouped 5-fold CV (section 8); and on the full development fit, SHAP (TreeExplainer) global ranking by mean |SHAP| plus dependence data for 1/T, log₁₀ σ and Re, with mean Re SHAP by Re content to see whether the effect levels off.*

**Monotone constraints (M4).** Life must fall as temperature or stress rises. Gradient boosting libraries such as XGBoost can enforce this: life constrained to increase with 1/T and decrease with log₁₀ σ. With small data this stops the model learning unphysical wiggles, and it is a point judges appreciate.

**Why M5 is the best bet.** It keeps the physics backbone, so it behaves sensibly at temperatures and stresses near the edge of the data. The shallow trees only correct what the backbone misses. If M5 doesn't beat M1, that is itself a result: at this data size, linear physics already captures what composition tells you.

**The two primary contrasts** (fixed in section 2): M1 vs M0, and M5 vs M1.

## 6. Validation protocol

Every score comes from alloys the model never saw, and every tuning decision is made without touching those alloys.

&#91;embedded content: validation protocol · holdout, outer folds, inner tuning\]

The holdout sits outside every loop, and tuning happens inside each outer training set, so no score is computed on data that influenced the model.

1. **Locked holdout, only if there are at least 25 alloys.** Before anything else, set aside about 20% of alloys at random, spread across Re generations. Don't look at them until 1 Dec. With fewer than 25 alloys, skip it: a holdout of 3–4 alloys is too noisy to mean anything.
2. **Outer loop: repeated grouped 5-fold CV.** Split the remaining alloys into 5 groups; train on 4, predict the 5th; rotate. Repeat 10 times with a different random assignment of alloys to folds. Each repeat gives every test exactly one out-of-fold prediction.
3. **Inner loop: tuning.** Inside each outer training set, a grouped 3-fold CV picks hyperparameters from the grids in section 5. Outer test alloys are never used for tuning.
4. **Scoring.** For each repeat, compute the metrics below on the out-of-fold predictions. Report mean ± standard deviation across the 10 repeats.
5. **Contrast confidence.** For M1 vs M0 and M5 vs M1, resample alloys with replacement 2,000 times to get a 95% interval for the RMSE difference. If the interval excludes zero, the improvement is real for this data.
6. **Final exam, 1 Dec, once.** Refit each model on all development alloys and score the locked holdout. Report it beside the CV results, whatever it says.

*Clarification (added 30 Nov 2026, before the holdout is scored, with no holdout composition or life inspected): (a) Single-crystal screen. A holdout alloy is flagged as probably not a single crystal if Hf ≥ 0.75 wt% or C ≥ 0.12 wt% (grain-boundary strengtheners used in directionally solidified and conventionally cast alloys; the rule follows from G001's exclusion and flags none of the 82 development alloys). Holdout scores are reported for all 21 alloys and again without flagged alloys; the all-alloy score is the headline unless an alloy is flagged, in which case both are given equal weight. (b) Timing. The holdout is scored on 30 Nov instead of 1 Dec, by the author's decision, after M3 was cut and the secondary analyses were recorded; nothing is changed after scoring. (c) What is scored: M0, M1, M2, M4 and M5, each refit on all development alloys with the same inner tuning; metrics as in section 6; RMSE differences M1 − M0, M5 − M1 and M4 − M1 with 95% intervals from 2,000 bootstrap draws over holdout alloys; error by Re generation. The script refuses to run a second time.*

**Metrics**

| Metric | Meaning | Role |
| --- | --- | --- |
| RMSE (log₁₀ h) | Typical error size; 0.30 ≈ a factor of 2 | Primary |
| Share within ×2 | Fraction of tests predicted within a factor of 2 of actual life | Headline for metallurgists |
| MAE (log₁₀ h) | Average error, less sensitive to a few bad tests | Supporting |
| R² | Fraction of variation explained | Supporting only: inflated when the temperature range is wide |

A factor-of-2 scatter band is a common way to judge creep life predictions, so it reads instantly on the poster.

## 7. Interpretation: the physics check

Two independent windows on what the models learned: M1's coefficients (linear and directly physical) and SHAP on M4 (nonlinear). Agreement between them, and with metallurgy, is the strongest evidence on the poster.

**M1 coefficients.** Refit M1 on all development data and bootstrap over alloys for 95% intervals on each βᵢ. Each βᵢ is the LMP shift per wt% of element i, so a positive βᵢ means the element raises creep resistance.

| Element | Expected sign of β | Metallurgical reason | Confidence |
| --- | --- | --- | --- |
| Re | Positive, largest per wt% | Slowest diffuser; slows climb | High |
| W | Positive | Slow diffuser; strengthens γ | High |
| Ta | Positive | Strengthens γ′ | Medium |
| Al | Positive | Main γ′ former | Medium |
| Mo | Positive, smaller than W | Similar role to W, weaker | Medium |
| Ti | Small | Partly substitutes for Al in γ′ | Low |
| Cr, Co | Small or negative | Mainly oxidation and stability roles | Low |

Check this table with your guide and commit it with the protocol, before seeing any result.

**SHAP on M4.** A global ranking (expected: temperature and stress first, then Re and W) and dependence plots for T, σ and Re. If Re's effect levels off at high content, that is worth a sentence: very high refractory content is known to promote harmful brittle phases.

**Correlated elements.** Re and W often rise together across alloy generations, so a model can credit one for the other's effect. Report their correlation, and use the grouped-feature ablation from section 4: if conclusions hold with Re+W+Mo combined, they are robust.

**What counts as agreement.** Signs match for the high-confidence rows, and the top of the SHAP ranking matches expectations. Any disagreement goes on the poster with a likely reason, never hidden.

## 8. Sanity checks and secondary analyses

Sanity checks must all pass before any result is trusted. Secondary analyses add depth to the poster whichever way the main result goes.

**Sanity checks**

- [ ] Shuffled-target control: retrain M4 on randomly shuffled lives; its R² should be about zero or below. Anything higher means information is leaking.
- [ ] Monotonicity: for every alloy, predicted life falls as T or σ rises across the data range. Built in for M0, M1 and M4; check M3 and M5.
- [ ] No alloy appears in both training and test within a fold (assert it in code).
- [ ] Scaling and tuning happen inside folds only (scikit-learn Pipeline).
- [ ] Predicted lives are physically plausible: nothing below minutes or above centuries.

**Secondary analyses** (pre-declared, so they count as real results)

| Analysis | How | What it can show |
| --- | --- | --- |
| Random vs grouped splits | Also score M4 with ordinary random 5-fold CV | How much random splits overstate accuracy, a known pitfall in ML for materials |
| Error by temperature | Split tests into temperature thirds; RMSE per third, per model | Where physics alone struggles and where ML helps |
| Error by alloy generation | Group alloys by Re content: none, about 3%, 5% or more | Whether models carry over to newer alloys |
| Learning curve | Train on 5, 10, 15, … alloys, test on the rest, repeated | Whether more data would help ML; evidence for future work |

The random-vs-grouped gap deserves a small poster panel: a methods lesson judges rarely see from a student.

## 9. Reading the outcome

Every combination of the two primary contrasts already has a poster headline. Writing them now means the result can't steer the story.

| M1 vs M0 | M5 vs M1 | Headline |
| --- | --- | --- |
| Better | Better | Composition matters, and ML captures effects beyond linear physics |
| Better | Same or worse | Composition matters; a physics-informed linear model is enough at this data size |
| Same or worse | Better | Composition's effect is nonlinear; only flexible models pick it up |
| Same or worse | Same or worse | At this data size the Larson–Miller curve is hard to beat; the learning curve shows how much more data ML would need |

"Better" means the 95% bootstrap interval for the RMSE difference excludes zero.

Every row is a legitimate scientific result. The second row is a likely outcome at typical dataset sizes, and it makes a strong, clean poster: physics plus composition, explained.

## 10. Execution order to 1 Dec

Each step ends with something committed to git, so nothing has to be redone and the protocol date is on record.

| Dates | Step | Done when |
| --- | --- | --- |
| 19–21 Nov | Find data; agree the expected-sign table (section 7) with your guide | Data gate passed; sign table committed |
| 21 Nov | Commit this protocol, sections 2–9 | Dated git commit |
| 22–23 Nov | Clean data per section 3; descriptive summary; split the holdout if there are 25+ alloys | clean.csv and holdout list committed |
| 24–26 Nov | Build the CV harness; run M0 and M1; run the sanity checks | M0 and M1 scores; all checks pass |
| 27–29 Nov | Add M2–M5 with nested tuning | Six-model results table |
| 30 Nov | Bootstrap contrasts, coefficients, SHAP, secondary analyses | All figures drafted |
| 1 Dec | Freeze; score the holdout once; final figures and tables | Git tag results-final |

**If time runs short, cut in this order:** learning curve, error by generation, M2, M3. Never cut M0, M1, M5, grouped CV or the sanity checks.

The build guide's step 2 code uses a fixed C = 20 and no nested tuning. When you start building, it gets replaced by the harness described here.
