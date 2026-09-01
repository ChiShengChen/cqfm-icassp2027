"""Fig. 2: C2ST vs. label budget (a) and vs. circuit depth (b).

Okabe-Ito colours, fixed per method across every figure (CVD-validated).
Fig. 1 is drawn in LaTeX -- see paper/fig_method.tex.
"""
import config
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.size": 7.5, "font.family": "DejaVu Sans",
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "pdf.fonttype": 42,
})

C = {"cqfm_info": "#0072B2", "prior_info": "#009E73",
     "cqfm_haar": "#E69F00", "quddpm": "#D55E00"}
LBL = {"cqfm_info": "CQFM (informative)", "prior_info": "Prior only",
       "cqfm_haar": "CQFM (Haar)", "quddpm": "QuDDPM"}
PAPER = str(config.PAPER)
RES = str(config.RESULTS)

# ---------------- Fig. 2: results ----------------
df = pd.read_csv(f"{RES}/e2e3_v2_all.csv")
e4 = pd.read_csv(f"{RES}/e4_all.csv")

fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.75))
NS = [10, 25, 50, 72]

ax = axes[0]
for m in ["quddpm", "cqfm_haar", "prior_info", "cqfm_info"]:
    g = df[df.method == m].groupby("N")["c2st"]
    mean, sem = g.mean(), g.std() / np.sqrt(g.count())
    ls = "--" if m == "prior_info" else "-"
    zo = 5 if m == "prior_info" else 3
    ax.errorbar(NS, mean[NS], yerr=1.96 * sem[NS], color=C[m], lw=1.3, ls=ls,
                marker="o", ms=2.3, capsize=1.5, elinewidth=0.7, zorder=zo)
ax.axhline(0.5, color="0.6", lw=0.6, ls=":")
ax.text(70, 0.515, "ideal", color="0.45", fontsize=6, ha="right")
ax.text(12, 0.925, LBL["quddpm"], color=C["quddpm"], fontsize=6)
ax.text(38, 1.01, LBL["cqfm_haar"], color=C["cqfm_haar"], fontsize=6)
ax.text(30, 0.70, LBL["cqfm_info"], color=C["cqfm_info"], fontsize=6)
ax.text(30, 0.85, LBL["prior_info"] + " (dashed)", color=C["prior_info"], fontsize=6)
ax.set_xlabel("labeled trials per class $N$", fontsize=7)
ax.set_ylabel("C2ST (lower = better)", fontsize=7)
ax.set_xticks(NS); ax.set_ylim(0.45, 1.05)
ax.set_title("(a) fidelity vs. label budget", fontsize=7.5)

ax = axes[1]
DEPTHS = [2, 4, 6, 8]
for m in ["quddpm", "cqfm_haar", "cqfm_info"]:
    g = e4[e4.method == m].groupby("L")["c2st"]
    mean, sem = g.mean(), g.std() / np.sqrt(g.count())
    ax.errorbar(DEPTHS, mean[DEPTHS], yerr=1.96 * sem[DEPTHS], color=C[m],
                lw=1.4, marker="o", ms=2.5, capsize=1.5, elinewidth=0.7)
ax.text(5.0, 0.885, "$L{=}2$ beats $L{=}8$ QuDDPM\n($p{=}10^{-8}$, 17$\\times$ faster)",
        fontsize=6, color="0.25", ha="center")
ax.text(2.0, 1.008, LBL["quddpm"], color=C["quddpm"], fontsize=6)
ax.text(4.8, 0.955, LBL["cqfm_haar"], color=C["cqfm_haar"], fontsize=6)
ax.text(2.0, 0.765, LBL["cqfm_info"], color=C["cqfm_info"], fontsize=6)
ax.set_xlabel("circuit depth $L$", fontsize=7)
ax.set_xticks(DEPTHS); ax.set_ylim(0.74, 1.03)
ax.set_title("(b) fidelity vs. depth", fontsize=7.5)

for ax in axes:
    ax.grid(axis="y", color="0.92", lw=0.5)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
fig.tight_layout(pad=0.4)
fig.savefig(f"{PAPER}/fig_results.pdf")
plt.close(fig)
print("Fig. 2 written ->", f"{PAPER}/fig_results.pdf")
