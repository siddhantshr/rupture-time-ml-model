"""Plot the M5 learning curve against M1 (exploratory). Same style as report fig11.

Reads exploratory/results/lc_m5_per_draw.csv (from lc_m5.py) and results/secondary_learning_curve.csv;
writes exploratory/figures/fig_lc_m5.pdf and .png. Usage: uv run python exploratory/plot_lc_m5.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

OUT = Path("exploratory/figures")
OUT.mkdir(parents=True, exist_ok=True)
C = {"M0": "#999999", "M1": "#0072B2", "M4": "#009E73", "M5": "#CC79A7"}  # as make_figures.py
LABEL = {"M0": "M0 Larson–Miller", "M1": "M1 LMP + composition", "M4": "M4 monotone boosting",
         "M5": "M5 M1 + boosted residuals"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.bbox": "tight", "figure.dpi": 150})

per_draw = pd.read_csv("exploratory/results/lc_m5_per_draw.csv").dropna(subset=["M5"])
saved = pd.read_csv("results/secondary_learning_curve.csv")
g = per_draw.groupby("n_train_alloys")
m5 = pd.DataFrame({"mean": g["M5"].mean(), "std": g["M5"].std()}).reset_index()
diff = pd.DataFrame({"mean": g["diff"].mean(), "std": g["diff"].std(),
                     "wins": g["diff"].apply(lambda d: (d < 0).mean())}).reset_index()

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for m in ["M0", "M4"]:  # context, as in fig11
    d = saved[saved.model == m]
    ax[0].plot(d.n_train_alloys, d["mean"], "o--", color=C[m], label=LABEL[m], ms=3, lw=1, alpha=0.6)
for m, d in (("M1", saved[saved.model == "M1"]), ("M5", m5)):
    ax[0].plot(d.n_train_alloys, d["mean"], "o-", color=C[m], label=LABEL[m], ms=4, lw=1.8)
    ax[0].fill_between(d.n_train_alloys, d["mean"] - d["std"], d["mean"] + d["std"], color=C[m], alpha=0.12)
ax[0].set_xlabel("Number of training alloys")
ax[0].set_ylabel("RMSE on unseen alloys (log$_{10}$ h)")
ax[0].set_title("(a) Learning curves (mean ± sd over 20 draws)")
ax[0].legend(fontsize=8, frameon=False)

ax[1].axhline(0, color="k", lw=0.8)
ax[1].plot(diff.n_train_alloys, diff["mean"], "o-", color=C["M5"], ms=4, lw=1.8)
ax[1].fill_between(diff.n_train_alloys, diff["mean"] - diff["std"], diff["mean"] + diff["std"],
                   color=C["M5"], alpha=0.15)
for _, r in diff.iterrows():
    ax[1].annotate(f"{100 * r.wins:.0f}%", (r.n_train_alloys, r["mean"]), textcoords="offset points",
                   xytext=(0, 7), ha="center", fontsize=7, color="#555555")
ax[1].set_xlabel("Number of training alloys")
ax[1].set_ylabel("RMSE, M5 − M1 (paired, same draws)")
ax[1].set_title("(b) M5 − M1; above 0 = M1 better\n(labels: share of draws where M5 wins)", fontsize=10)
ax[1].set_xlim(ax[0].get_xlim())
ax[1].text(0.98, 0.04, "M5 not fittable at 5 alloys", transform=ax[1].transAxes, ha="right",
           fontsize=7, color="#555555")
fig.suptitle("M1 beats M5 at every training size; the gap shrinks with data (exploratory)", y=1.03)
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"fig_lc_m5.{ext}")
print("wrote", OUT / "fig_lc_m5.pdf", "and .png")
