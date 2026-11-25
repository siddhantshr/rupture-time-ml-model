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
