# rupture-time-ml-model

Physics-informed models of creep rupture life for single-crystal Ni superalloys.
The protocol (models, metrics, splits) is fixed in the ML game plan before any result is seen.

## Data schema: `data/clean.csv`

One row per finished rupture test, after the section 3 data rules are applied.

| Column | Unit | Notes |
| --- | --- | --- |
| `alloy` | text | Normalised name (CMSX-4, not CMSX4). Used as the CV group |
| `temp_C` | °C | Converted to kelvin inside the code |
| `stress_MPa` | MPa | |
| `life_h` | hours | Rupture time; no runouts |
| element columns (`Re`, `W`, `Ta`, ...) | wt% | Nominal; 0 if not added; Ni omitted (balance). Not used by M0 |
| `source_row` | int | Row id in the source spreadsheet, for tracing back |

How the current file was produced is in [data/CLEANING.md](data/CLEANING.md).

Optional: `data/holdout_alloys.txt`, one alloy name per line. These alloys are dropped
from every development run and only scored on 1 Dec.

## Running

```bash
uv sync
uv run pytest            # synthetic-data checks of the harness
uv run python scripts/run_m0.py --data data/clean.csv
```

Outputs go to `results/` (git-ignored).
