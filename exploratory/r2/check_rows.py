"""Cross-sheet check of the raw rows of named development alloys (entry-error hunt).
Usage: uv run --with openpyxl python exploratory/r2/check_rows.py G083 G005 ..."""
import sys
import pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
clean = pd.read_csv("data/clean.csv")
locked = set(open("data/holdout_alloys.txt").read().split())
x = pd.ExcelFile("data/raw/creeplife_superalloy.xlsx")
cols = ["Alloy", "Re_wt", "Co_wt", "Al_wt", "Ti_wt", "W_wt", "Mo_wt", "Cr_wt", "Ta_wt", "C_wt", "B_wt", "Hf_wt", "Nb_wt",
        "solution_treatment_temperature", "temperature", "applied_Stress", "creep_life"]
for g in sys.argv[1:]:
    assert g not in locked, "holdout alloy"
    rows = clean[clean.alloy == g].source_row.tolist()
    print(f"\n=== {g}: source rows {rows}")
    for s in x.sheet_names:
        d = pd.read_excel(x, sheet_name=s)
        if "Re_wt" not in d.columns:
            continue
        sub = d[d.Alloy.isin(rows)][[c for c in cols if c in d.columns]]
        print(f"-- {s}"); print(sub.to_string(index=False))
