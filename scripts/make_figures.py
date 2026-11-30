"""Make every report/poster figure from the saved results (results-final run).

Reads results/ (written by run_m0 ... score_holdout, all on the data without G001) and
writes PDFs to report/figures/. Usage: uv run python scripts/make_figures.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from creep.data import load_development
from creep.features import GROUP_COL, kelvin, log_stress, target
from creep.metrics import FACTOR_2

R = Path("results")
OUT = Path("report/figures")
OUT.mkdir(parents=True, exist_ok=True)

# Colour-blind-safe palette (Okabe-Ito).
C = {"M0": "#999999", "M1": "#0072B2", "M2": "#E69F00", "M4": "#009E73", "M5": "#CC79A7",
     "gen0": "#D55E00", "gen3": "#0072B2", "gen4": "#009E73", "accent": "#D55E00"}
MODELS = ["M0", "M1", "M2", "M4", "M5"]
LABEL = {"M0": "M0 Larson–Miller", "M1": "M1 LMP + composition", "M2": "M2 plain ridge",
         "M4": "M4 monotone boosting", "M5": "M5 M1 + boosted residuals"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.bbox": "tight", "figure.dpi": 150})

dev = load_development(Path("data/clean.csv"), Path("data/holdout_alloys.txt"))
full = pd.read_csv("data/clean.csv")
locked = set(Path("data/holdout_alloys.txt").read_text().split())
y = target(dev)
oof = {m: np.load(R / f"{m.lower()}_oof.npy") for m in MODELS}
per_rep = {m: pd.read_csv(R / f"{m.lower()}_cv_per_repeat.csv") for m in MODELS}


def gen_of(re):
    return np.where(re == 0, "Re 0", np.where(re < 4, "Re >0 & <4", "Re ≥4"))


GEN_COL = {"Re 0": C["gen0"], "Re >0 & <4": C["gen3"], "Re ≥4": C["gen4"]}


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)
    print("wrote", name)


# 1. Data overview
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
is_hold = full[GROUP_COL].isin(locked)
sc = ax[0].scatter(full.temp_C, full.stress_MPa, c=np.log10(full.life_h), cmap="viridis", s=18,
                   edgecolors=np.where(is_hold, "k", "none"), linewidths=0.6)
ax[0].set_yscale("log")
ax[0].set_xlabel("Test temperature (°C)")
ax[0].set_ylabel("Applied stress (MPa)")
ax[0].set_title("(a) Test conditions (black ring = holdout)")
fig.colorbar(sc, ax=ax[0], label="log$_{10}$ rupture life (h)")
ax[1].hist(np.log10(full.life_h), bins=20, color=C["M1"], alpha=0.8)
ax[1].set_xlabel("log$_{10}$ rupture life (h)")
ax[1].set_ylabel("Number of tests")
ax[1].set_title("(b) Rupture lives: 30 h to 6910 h")
save(fig, "fig01_data_overview")

# 2. Larson-Miller master curve (M0 full fit)
m0 = json.loads((R / "m0_fit.json").read_text())
Cc, (a0, a1, a2) = m0["C"], m0["a0_a1_a2"]
T, s = kelvin(dev), log_stress(dev)
lmp = T * (Cc + y) / 1000
fig, ax = plt.subplots(figsize=(5.5, 3.8))
g = gen_of(dev.Re.to_numpy())
for lab, col in GEN_COL.items():
    k = g == lab
    ax.scatter(lmp[k], dev.stress_MPa[k], s=16, color=col, label=lab, alpha=0.8)
ss = np.linspace(s.min(), s.max(), 100)
ax.plot((a0 + a1 * ss + a2 * ss**2) / 1000, 10**ss, "k-", lw=2, label=f"M0 master curve (C = {Cc:.1f})")
ax.set_yscale("log")
ax.set_xlabel("Larson–Miller parameter  T (C + log$_{10}$ t) / 1000")
ax.set_ylabel("Stress (MPa)")
ax.legend(fontsize=8, frameon=False)
ax.set_title("One curve for all alloys: composition differences show as scatter")
save(fig, "fig02_lmp_master_curve")

# 3. Parity plots, grouped CV (mean prediction over the 10 repeats)
fig, ax = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True)
lims = [1.2, 4.2]
for a, m in zip(ax, ["M0", "M1"]):
    p = oof[m].mean(axis=0)
    w2 = np.mean(np.abs(oof[m] - y) <= FACTOR_2)
    a.fill_between(lims, [l - FACTOR_2 for l in lims], [l + FACTOR_2 for l in lims], color="0.9", label="within ×2")
    a.plot(lims, lims, "k-", lw=1)
    a.scatter(y, p, s=14, c=[GEN_COL[x] for x in gen_of(dev.Re.to_numpy())], alpha=0.85)
    a.set_xlim(lims); a.set_ylim(lims)
    a.set_xlabel("Measured log$_{10}$ life (h)")
    rmse = per_rep[m].rmse.mean()
    a.set_title(f"{LABEL[m]}\nRMSE {rmse:.3f}, {w2:.0%} within ×2")
ax[0].set_ylabel("Predicted log$_{10}$ life (h), unseen alloys")
for lab, col in GEN_COL.items():
    ax[1].scatter([], [], color=col, label=lab, s=14)
ax[1].legend(fontsize=8, frameon=False, loc="upper left")
save(fig, "fig03_parity_cv")

# 4. Model ladder
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
xs = np.arange(len(MODELS))
ax[0].bar(xs, [per_rep[m].rmse.mean() for m in MODELS], yerr=[per_rep[m].rmse.std() for m in MODELS],
          color=[C[m] for m in MODELS], capsize=3)
ax[0].set_ylabel("RMSE (log$_{10}$ h), lower is better")
ax[1].bar(xs, [100 * per_rep[m].within_x2.mean() for m in MODELS], color=[C[m] for m in MODELS])
ax[1].set_ylabel("% of tests within ×2, higher is better")
for a in ax:
    a.set_xticks(xs, MODELS)
ax[0].set_title("(a) Error on unseen alloys")
ax[1].set_title("(b) Hit rate within a factor of 2")
save(fig, "fig04_model_ladder")

# 5. Contrasts (forest plot)
m1r = json.loads((R / "m1_results.json").read_text())
m2r = json.loads((R / "m2_results.json").read_text())
m4r = json.loads((R / "m4_results.json").read_text())
m5r = json.loads((R / "m5_results.json").read_text())
rows = [("M1 − M0  (primary: does composition help?)", m1r["m1"]["contrast_vs_M0"]),
        ("M5 − M1  (primary: does ML add anything?)", m5r["contrast_M5_vs_M1_primary"]),
        ("M4 − M1", m4r["contrast_M4_vs_M1"]),
        ("M2 − M1", m2r["contrast_M2_vs_M1"]),
        ("M2 − M0", m2r["contrast_M2_vs_M0"]),
        ("M4 − M0", m4r["contrast_M4_vs_M0"]),
        ("M5 − M0", m5r["contrast_M5_vs_M0"])]
fig, ax = plt.subplots(figsize=(7, 3.4))
for i, (lab, c) in enumerate(rows[::-1]):
    col = C["M1"] if c["ci95_high"] < 0 else (C["accent"] if c["ci95_low"] > 0 else "0.4")
    ax.errorbar(c["rmse_diff"], i, xerr=[[c["rmse_diff"] - c["ci95_low"]], [c["ci95_high"] - c["rmse_diff"]]],
                fmt="o", color=col, capsize=3)
ax.axvline(0, color="k", lw=1)
ax.set_yticks(range(len(rows)), [r[0] for r in rows[::-1]])
ax.set_xlabel("RMSE difference (log$_{10}$ h); left of 0 = first model better")
ax.set_title("95% bootstrap intervals over alloys (blue = better, red = worse, grey = no difference)", fontsize=9)
save(fig, "fig05_contrasts")

# 6. M1 element coefficients
beta = pd.read_csv(R / "m1_beta.csv", index_col=0)
major = ["Re", "W", "Ta", "Al", "Mo", "Ti", "Cr", "Co"]
b = beta.loc[major]
fig, ax = plt.subplots(figsize=(6.5, 3.6))
for i, (el, r) in enumerate(b.iterrows()):
    col = C["M1"] if r.ci95_low > 0 else (C["accent"] if r.ci95_high < 0 else "0.5")
    ax.errorbar(r.beta_LMP_per_wt, i, xerr=[[r.beta_LMP_per_wt - r.ci95_low], [r.ci95_high - r.beta_LMP_per_wt]],
                fmt="o", color=col, capsize=3)
    ax.text(470, i, f"expected: {r.expected}", va="center", fontsize=8)
ax.axvline(0, color="k", lw=1)
ax.set_yticks(range(len(major)), major)
ax.invert_yaxis()
ax.set_xlim(-250, 700)
ax.set_xlabel("β: Larson–Miller shift per wt% (positive = longer life)")
ax.set_title("M1 element effects with 95% intervals (blue = clearly positive)", fontsize=10)
save(fig, "fig06_m1_coefficients")

# 7. Random vs grouped
sc_ = json.loads((R / "split_compare.json").read_text())
cvt = pd.DataFrame(sc_["cv"])
models4 = ["M0", "M1", "M2", "M5"]
rmse_g = [cvt[(cvt.model == m) & (cvt.split == "grouped")].rmse_mean.item() for m in models4]
rmse_r = [cvt[(cvt.model == m) & (cvt.split == "random")].rmse_mean.item() for m in models4]
r2_g = [cvt[(cvt.model == m) & (cvt.split == "grouped")].r2_mean.item() for m in models4]
r2_r = [cvt[(cvt.model == m) & (cvt.split == "random")].r2_mean.item() for m in models4]
m4cv = m4r["cv"]["M4"]
models5 = models4 + ["M4"]
rmse_g.append(m4cv["mean"]["rmse"]); rmse_r.append(m4r["random_split"]["mean"]["rmse"])
r2_g.append(m4cv["mean"]["r2"]); r2_r.append(m4r["random_split"]["mean"]["r2"])
known = sc_["known_alloy_loo"]
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
xs = np.arange(len(models5)); w = 0.38
ax[0].bar(xs - w / 2, rmse_g, w, color=C["M1"], label="split by alloy (honest)")
ax[0].bar(xs + w / 2, rmse_r, w, color="0.75", label="random split (common in papers)")
ax[0].axhline(known["rmse"], color=C["accent"], ls="--", lw=1.2, label="alloy already seen")
ax[0].set_ylabel("RMSE (log$_{10}$ h)")
ax[1].bar(xs - w / 2, r2_g, w, color=C["M1"])
ax[1].bar(xs + w / 2, r2_r, w, color="0.75")
ax[1].set_ylabel("R²")
for a in ax:
    a.set_xticks(xs, models5)
ax[0].legend(fontsize=8, frameon=False)
ax[0].set_title("(a) Random splits make every model look better")
ax[1].set_title("(b) and change which model looks best")
save(fig, "fig07_random_vs_grouped")

# 8. SHAP ranking and dependence
rank = pd.read_csv(R / "m4_shap_ranking.csv", index_col=0)["mean_abs_shap"]
fig, ax = plt.subplots(figsize=(5, 4))
ax.barh(rank.index[::-1], rank.values[::-1], color=C["M4"])
ax.set_xlabel("Mean |SHAP| (log$_{10}$ h)")
ax.set_title("M4: which inputs move the prediction most")
save(fig, "fig08_shap_ranking")

dep = pd.read_csv(R / "m4_shap_dependence.csv")
fig, ax = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
ax[0].scatter(dep.temp_C, dep.shap_inv_T, s=10, color=C["M4"]); ax[0].set_xlabel("Temperature (°C)")
ax[1].scatter(dep.stress_MPa, dep.shap_log_stress, s=10, color=C["M4"]); ax[1].set_xscale("log"); ax[1].set_xlabel("Stress (MPa)")
ax[2].scatter(dep.Re, dep.shap_Re, s=10, color=C["M4"]); ax[2].set_xlabel("Re (wt%)")
ax[0].set_ylabel("SHAP value (log$_{10}$ h)")
for a in ax:
    a.axhline(0, color="k", lw=0.8)
ax[0].set_title("Hotter → shorter life"); ax[1].set_title("Higher stress → shorter life"); ax[2].set_title("More Re → longer life")
save(fig, "fig09_shap_dependence")

# 10. Error by temperature and generation
byT = pd.read_csv(R / "secondary_by_temperature.csv")
byG = pd.read_csv(R / "secondary_by_generation.csv")
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
for a, d, labels in [(ax[0], byT, ["760–950 °C", "951–1040 °C", "1041–1200 °C"]),
                     (ax[1], byG, ["Re 0", "Re 0–4", "Re ≥ 4"])]:
    groups = list(dict.fromkeys(d.group))
    xs = np.arange(len(groups)); w = 0.16
    for j, m in enumerate(MODELS):
        vals = [d[(d.model == m) & (d.group == gname)].rmse_mean.item() for gname in groups]
        a.bar(xs + (j - 2) * w, vals, w, color=C[m], label=m)
    a.set_xticks(xs, labels)
ax[0].set_ylabel("RMSE (log$_{10}$ h)")
ax[0].set_title("(a) By temperature third"); ax[1].set_title("(b) By alloy generation (Re content)")
ax[1].legend(fontsize=8, frameon=False, ncol=5, loc="upper right")
save(fig, "fig10_error_by_group")

# 11. Learning curve
lc = pd.read_csv(R / "secondary_learning_curve.csv")
fig, ax = plt.subplots(figsize=(5.5, 3.6))
for m in ["M0", "M1", "M4"]:
    d = lc[lc.model == m]
    ax.plot(d.n_train_alloys, d["mean"], "o-", color=C[m], label=LABEL[m], ms=4)
    ax.fill_between(d.n_train_alloys, d["mean"] - d["std"], d["mean"] + d["std"], color=C[m], alpha=0.12)
ax.set_xlabel("Number of training alloys")
ax.set_ylabel("RMSE on unseen alloys (log$_{10}$ h)")
ax.legend(fontsize=8, frameon=False)
ax.set_title("More alloys help every model; M4 closes the gap slowly")
save(fig, "fig11_learning_curve")

# 12. Holdout
hp = pd.read_csv(R / "holdout_predictions.csv")
hr = json.loads((R / "holdout_results.json").read_text())
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.9))
yl = hp.log10_life.to_numpy(); p = hp.pred_M1.to_numpy()
lims = [1.2, 4.2]
ax[0].fill_between(lims, [l - FACTOR_2 for l in lims], [l + FACTOR_2 for l in lims], color="0.9")
ax[0].plot(lims, lims, "k-", lw=1)
cols = [GEN_COL[x] for x in gen_of(hp.Re.to_numpy())]
ax[0].scatter(yl, p, c=cols, s=18)
g37 = (hp.alloy == "G037").to_numpy()
ax[0].scatter(yl[g37], p[g37], facecolors="none", edgecolors="k", s=60, label="G037 (Re-free)")
ax[0].set_xlim(lims); ax[0].set_ylim(lims)
ax[0].set_xlabel("Measured log$_{10}$ life (h)"); ax[0].set_ylabel("M1 predicted log$_{10}$ life (h)")
ax[0].legend(fontsize=8, frameon=False, loc="upper left")
s_ = hr["scores"]["all"]
ax[0].set_title(f"(a) Holdout, M1: RMSE {s_['M1']['rmse']:.3f}, {s_['M1']['within_x2']:.0%} within ×2", fontsize=10)
xs = np.arange(len(MODELS)); w = 0.38
ax[1].bar(xs - w / 2, [per_rep[m].rmse.mean() for m in MODELS], w, color="white", edgecolor="0.4", hatch="///", label="grouped CV (82 alloys)")
ax[1].bar(xs + w / 2, [s_[m]["rmse"] for m in MODELS], w, color=[C[m] for m in MODELS], edgecolor="k", label="holdout (21 new alloys, solid)")
ax[1].set_xticks(xs, MODELS); ax[1].set_ylabel("RMSE (log$_{10}$ h)")
ax[1].legend(fontsize=8, frameon=False)
ax[1].set_title("(b) CV estimate vs final exam", fontsize=10)
save(fig, "fig12_holdout")
