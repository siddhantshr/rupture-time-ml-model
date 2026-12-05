# rupture-time-ml-model

Physics-informed models of creep rupture life for single-crystal Ni superalloys.
The protocol ([docs/protocol.md](docs/protocol.md): models, metrics, splits, decision rules) was
fixed before any result was seen; later clarifications are dated in that file.

**Status: finished.** All models are run, the locked holdout was scored once on 2026-11-30
(tag `results-final`), and the full report is in [report/](report/). Every number, with its date,
is in [RESULTS.md](RESULTS.md).

## Headline

Composition matters, and a physics-informed linear model is enough at this data size.

| Model | What it is | Grouped CV RMSE (log₁₀ h) | Holdout RMSE | Holdout within ×2 |
| --- | --- | --- | --- | --- |
| M0 | Larson–Miller, fitted C | 0.485 | 0.370 | 58% |
| **M1** | **Larson–Miller shifted by composition** | **0.292** | **0.288** | **78%** |
| M2 | Ridge on plain features | 0.376 | 0.310 | 78% |
| M4 | Gradient boosting, monotone in T and stress | 0.308 | 0.297 | 75% |
| M5 | M1 + boosted residuals | 0.333 | 0.486 | 75% |

CV is grouped 5-fold by alloy, 10 repeats, on the development set without G001. M3 (random
forest) was cut for time under the protocol's cut order. M1 beats M0 in CV (bootstrap interval
excludes 0); M5 is worse than M1. Re-free alloys are the weak spot for every composition model.
The details, including runs before the data corrections, are in RESULTS.md.

## Data: `data/clean.csv`

One row per finished rupture test, after the protocol's data rules are applied.

| Column | Unit | Notes |
| --- | --- | --- |
| `alloy` | text | Normalised name (CMSX-4, not CMSX4). Used as the CV group |
| `temp_C` | °C | Converted to kelvin inside the code |
| `stress_MPa` | MPa | |
| `life_h` | hours | Rupture time; no runouts |
| element columns (`Re`, `W`, `Ta`, ...) | wt% | Nominal; 0 if not added; Ni omitted (balance). Not used by M0 |
| `source_row` | int | Row id in the source spreadsheet, for tracing back |

Every cleaning step and correction is in [data/CLEANING.md](data/CLEANING.md), including the
G044 Hf entry fix (2026-11-25) and the removal of G001, which is not a single crystal (2026-11-29).

`data/holdout_alloys.txt` lists the 21 locked holdout alloys (55 tests). They are dropped from
every development run and were scored only by `scripts/score_holdout.py`.

## Layout

| Path | Contents |
| --- | --- |
| `src/creep/` | Library: features, models M0–M5, grouped CV, metrics, bootstrap, sanity checks |
| `scripts/run_m*.py` | One script per model, with its contrasts |
| `scripts/run_split_compare.py` | Random vs grouped splits (exploratory) |
| `scripts/run_secondary.py` | Error by temperature and generation; learning curve |
| `scripts/score_holdout.py` | One-time holdout scoring; refuses to run a second time |
| `scripts/make_figures.py` | Every report figure, from `results/` into `report/figures/` |
| `tests/` | Synthetic-data tests of every model |
| `report/` | LaTeX report (`main.tex`, `chapters/`, `figures/`) |

## Running

```bash
uv sync
uv run pytest
uv run python scripts/run_m0.py
uv run python scripts/run_m1.py
uv run python scripts/run_m2.py
uv run python scripts/run_m4.py
uv run python scripts/run_m5.py
uv run python scripts/run_split_compare.py
uv run python scripts/run_secondary.py
uv run python scripts/make_figures.py
```

Each script takes about two minutes or less and uses the fixed seed 20261121, so reruns give the
same numbers. Scripts take `--data`, `--holdout` and `--out` (defaults: `data/clean.csv`,
`data/holdout_alloys.txt`, `results/`). Outputs go to `results/` (git-ignored).
`make_figures.py` also needs the holdout outputs in `results/` from the original scoring run.

The report compiles with pdfLaTeX: build `report/main.tex`, or upload the whole `report/` folder
to Overleaf.

## License

Code: MIT, see [LICENSE](LICENSE). The creep data in `data/` comes from a third-party
published dataset (`creeplife_superalloy.xlsx`, see data/CLEANING.md) and is not covered by this
license; cite and reuse it under its original terms.
