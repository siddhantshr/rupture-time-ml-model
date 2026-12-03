"""Round 2 diagnostics (development set only; the holdout is never loaded).

Where does M1's out-of-fold error come from? Uses the recorded M1/M4 out-of-fold predictions
(results/m1_oof.npy, results/m4_oof.npy; same 10 x 5 grouped splits) and the raw spreadsheet's
heat-treatment columns. Usage: uv run --with openpyxl python exploratory/r2/diagnose.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

from creep.data import load_development
from creep.features import target

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
df = load_development(Path("data/clean.csv"), Path("data/holdout_alloys.txt"))
y = target(df)
m1 = np.load("results/m1_oof.npy")
m4 = np.load("results/m4_oof.npy")
df["res_m1"] = (y - m1).mean(axis=0)   # actual - predicted, averaged over repeats
df["res_m4"] = (y - m4).mean(axis=0)
df["sq_m1"] = ((y - m1) ** 2).mean(axis=0)
total = df.sq_m1.sum()
print(f"M1 RMSE {np.sqrt(df.sq_m1.mean()):.3f}; total squared error {total:.2f}")

gen = pd.cut(df.Re, [-0.01, 0.01, 3.99, 10], labels=["Re 0", "Re 0-4", "Re >=4"])
print("\nShare of M1 squared error by generation:")
print(df.groupby(gen, observed=True).agg(tests=("sq_m1", "size"), share=("sq_m1", lambda s: s.sum() / total),
                                          bias_m1=("res_m1", "mean"), bias_m4=("res_m4", "mean")).round(3))

macro = pd.read_excel("data/raw/creeplife_superalloy.xlsx", sheet_name="宏观数据集")
ht_cols = ["solution_treatment_temperature", "solution_treatment_time", "1st_step_aging_treatment_temperature",
           "1st_step_aging_treatment_time", "2nd_step_aging_treatment_temperature", "2nd_step_aging_treatment_time"]
ht = macro.set_index("Alloy").loc[df.source_row, ht_cols].reset_index(drop=True)
df["ht"] = ht.astype(str).agg("/".join, axis=1)
codes = {h: f"H{i:02d}" for i, h in enumerate(df.ht.value_counts().index)}
df["ht_id"] = df.ht.map(codes)

el = ["Re", "W", "Ta", "Mo", "Al", "Ti", "Cr", "Co", "Hf", "C", "Nb"]
a = df.groupby("alloy").agg(n=("res_m1", "size"), res_m1=("res_m1", "mean"), res_m4=("res_m4", "mean"),
                            sq=("sq_m1", "sum"), ht_id=("ht_id", "first"),
                            Tmin=("temp_C", "min"), Tmax=("temp_C", "max"), **{e: (e, "first") for e in el})
a["share"] = a.sq / total
print("\nRe-free development alloys (residual = actual - predicted, log10 h):")
print(a[a.Re == 0].sort_values("share", ascending=False).round(3).to_string())
print("\nTop 12 alloys by share of M1 squared error:")
print(a.sort_values("share", ascending=False).head(12).round(3).to_string())

print("\nHeat-treatment schedules (sol T/t, age1 T/t, age2 T/t): alloys, tests, M1 mean residual and its SE over alloys")
s = a.groupby("ht_id").agg(alloys=("n", "size"), tests=("n", "sum"), mean_res=("res_m1", "mean"),
                           sd_res=("res_m1", "std"), share=("share", "sum"),
                           Re_mean=("Re", "mean"), W_mean=("W", "mean"))
s["se"] = s.sd_res / np.sqrt(s.alloys)
s["schedule"] = [next(k for k, v in codes.items() if v == i) for i in s.index]
print(s.round(3).to_string())
tot_ss = (a.res_m1 ** 2 * a.n).sum()
between = (a.groupby("ht_id").res_m1.transform("mean") ** 2 * a.n).sum()
print(f"\nShare of alloy-level squared residual explained by schedule means: {between / tot_ss:.2f}")

# Standard US-patent conditions (round degF / ksi) vs other test conditions
F = df.temp_C * 9 / 5 + 32
ksi = df.stress_MPa / 6.894757
df["us_std"] = (np.abs(F - F.round(-2)) < 2) & (np.abs(ksi - ksi.round()) < 0.15)
print("\nTests at round degF/ksi conditions vs others:")
print(df.groupby("us_std").agg(tests=("res_m1", "size"), alloys=("alloy", "nunique"), bias=("res_m1", "mean"),
                                rmse=("sq_m1", lambda s: np.sqrt(s.mean()))).round(3))
print("\nAlloys whose tests are all at round degF/ksi:", int(df.groupby("alloy").us_std.all().sum()),
      " all at other conditions:", int((~df.groupby("alloy").us_std.any()).sum()))
