# Cleaning log: data/clean.csv

Source: `creeplife_superalloy.xlsx`, sheet 宏观数据集 (macro dataset, 267 rows).
Likely the single-crystal Ni superalloy creep dataset of Liu et al., Acta Materialia (2020); confirm against the paper.
Cleaned 2026-11-20, before any model was run on real data. Only descriptive checks were used.

## Changes

| Step | Rule (section 3) | Effect |
| --- | --- | --- |
| °F temperatures | Entry errors | 10 rows at 1800 (°F, paired with 248.4 MPa = 36 ksi) set to 982 °C. source_row 107, 125, 135, 151, 152, 153, 155, 161, 165, 178 |
| Implausible temperatures | Entry errors | 4 rows dropped (204 or 315 °C at 448–759 MPa; not verifiable). source_row 147, 157, 200, 217 |
| Alloy identity | Normalise names; one alloy per group | The source `Alloy` column is a row number, not a name. Alloys are defined by composition: compositions within 0.3 wt% on every element are linked into one group (113 compositions → 104 groups). Conservative, to prevent the same alloy leaking across folds |
| Heat treatment | Same alloy, different HT = same group | Heat treatment ignored for grouping |
| Duplicates | Keep once | No exact duplicates. 2 replicate pairs (same conditions, different life) kept: source_row 72/75 and 81/88 |
| Rare elements | Drop if in < 3 alloys | None dropped; every element is in ≥ 15 groups |
| Ni | Ni as balance | Column dropped: it is 100 minus the others, so it adds nothing |
| Unused columns | — | Heat-treatment and microstructure columns not carried over |

Merged groups: G017 (3 compositions), G037 (2; differ only by 0.2 Hf), G056 (2), G090 (4), G095 (2), G097 (2).

## Not checked (no source access)

- Orientation: the dataset does not state it; assumed [001] as in the source paper. Confirm.
- Runouts: none flagged; minimum life is 30 h. Confirm the source excluded unfinished tests.
- source_row 267 (950 °C, 165 MPa, 6910 h, the longest life) appears in the macro sheet but not in the multi-scale sheet. Kept.
- 10% spot-check against the source papers: not yet done.

## Summary (goes on the poster)

| Quantity | Value |
| --- | --- |
| Tests | 263 |
| Alloys (groups) | 104 |
| Tests per alloy | 1–9, median 2; 45 alloys have a single test |
| Temperature | 760–1200 °C |
| Stress | 70–759 MPa |
| Rupture life | 30–6910 h |
| Re generations (alloys) | 0%: 15 · ~3%: 70 · ≥ 4%: 19 |

104 alloys ≥ 25, so the locked holdout (section 6) applies.

## Locked holdout: data/holdout_alloys.txt

Picked 2026-11-20, before any model saw the real data. 20% of alloys per Re generation
(alloy's Re: 0 / > 0 and < 4 / ≥ 4 wt%), drawn with numpy `default_rng(20261121)` from the
alloy names sorted within each generation.

| Generation | Alloys | Held out |
| --- | --- | --- |
| Re 0 | 15 | 3 |
| Re ~3 | 70 | 14 |
| Re ≥ 4 | 19 | 4 |
| Total | 104 | 21 alloys, 55 tests |

Development set: 83 alloys, 208 tests. The holdout is scored once, on 1 Dec.

## Corrections made after modelling

These were found after a model had been run, so results from before and after the
correction are both reported in RESULTS.md.

### 2026-11-25: G044 Hf 5.6 → 0 wt%

- **Rows:** source_row 126, 150, 174, 186 (alloy G044, 4 tests). Only the `Hf` column changed.
- **How it was found:** while diagnosing M1's large errors on G044 (RESULTS.md, M1
  exploratory notes). The model's error is not evidence; it only prompted the check below.
- **Evidence:**
  1. The source spreadsheet's screened sheet (筛选) gives Hf = 0.0 for exactly these 4 rows;
     they are the only rows whose Hf differs between the macro and screened sheets, and all
     other columns match.
  2. G044's Al is 5.6 wt%, so 5.6 in the Hf column looks like a value copied from Al.
  3. The rest of the composition (Cr 8, Co 5, Mo 0.6, W 8, Ta 6, Al 5.6, Ti 1, no Re) matches
     the nominal composition of CMSX-2, which has no Hf added. *To confirm in a reference
     (e.g. Reed, The Superalloys, 2006) before citing.*
  4. 5.6 wt% Hf is implausible for a single-crystal alloy; every other alloy here has ≤ 2.0.
- **Effect on grouping:** none. The corrected G044 is still ≥ 1.4 wt% from every other alloy
  (merge tolerance 0.3), so the 104 groups and the locked holdout are unchanged.

### 2026-11-29: G001 excluded (not a single crystal)

- **Rows removed:** source_row 1, 27, 89, 106 (alloy G001, 4 tests, all in the development set).
  The locked holdout is unchanged. Counts after: 259 tests, 103 alloys (Re 0: 14); development
  set 204 tests, 82 alloys.
- **Rule:** section 3, single-crystal alloys only. The rule predates every result; applying it
  to G001 was prompted by its large errors in M1, M2 and M5 (RESULTS.md exploratory notes),
  so results before and after are both reported.
- **Evidence** (the spreadsheet has no per-row reference, so the original source is unconfirmed):
  1. Composition Ni-9Cr-10Co-12W-5Al-2Ti-2Hf-0.10C-0.015B matches MAR-M200 + Hf (PWA 1422), a
     directionally solidified alloy, except that the nominal ~1 Nb is missing here. C, B and 2 Hf
     are grain-boundary strengtheners that single-crystal alloys leave out; G001 is the only
     alloy with Hf above 0.5.
  2. Heat treatment in the source sheet (1204 °C solution, 1080 °C/4 h + 870 °C/32 h) matches
     the PWA 1422 schedule given in US patent 4,209,348 (2200 °F/2 h, 1975 °F/4 h, 1600 °F/32 h),
     apart from the 4 h vs 2 h solution time. 1204 °C is too low to solution a single-crystal alloy.
  3. Tests at round °F/ksi conditions (2000 °F/20 and 18 ksi, 1800 °F/36 ksi, 1600 °F/75 ksi), like
     other rows that appear to come from US patents, where PWA 1422 is a usual comparison alloy.
- **Holdout:** no holdout alloy was inspected for this. Whether the same screen applies to the
  holdout must be decided, with an objective rule, before it is scored on 1 Dec.
