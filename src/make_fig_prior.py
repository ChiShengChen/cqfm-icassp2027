"""Fig. 3 (two panels): (a) TSTR vs prior degradation alpha;
(b) tuned classical-FM parameter sweep at alpha=1, with CQFM reference.
All values computed from results files."""
import config
import json, glob
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 7.5, "font.family": "DejaVu Sans",
                     "axes.linewidth": 0.6, "pdf.fonttype": 42})
C = {"cqfm": "#0072B2", "prior": "#009E73"}
RES = str(config.RESULTS)
PAPER = str(config.PAPER)

# ---- data: panel (a) ----
rows = []
for fn in glob.glob(f"{RES}/prior_sens/*.json"):
    d = json.load(open(fn))
    for m in ["prior_only", "cqfm"]:
        rows.append({"alpha": d["alpha"], "m": m, "tstr": d[m]["tstr"]})
pa = pd.DataFrame(rows)
A = [0.0, 0.25, 0.5, 0.75, 1.0]

# ---- data: panel (b) — best-of-4 tuned cFM per budget at alpha=1 ----
rows = []
for sub in ["cfm_h1", "cfm_sweep"]:
    for fn in glob.glob(f"{RES}/{sub}/*.json"):
        d = json.load(open(fn))
        for k, v in d.items():
            if isinstance(v, dict) and k.startswith("a1"):
                rows.append({"key": k, "params": v["params"], "tstr": v["tstr"]})
sw = pd.DataFrame(rows)
best = []
for p in sorted(sw.params.unique()):
    sub = sw[sw.params == p]
    bk = sub.groupby("key")["tstr"].mean().idxmax()
    b = sub[sub.key == bk]["tstr"]
    best.append((p, b.mean(), 1.96 * b.std() / np.sqrt(len(b))))
cq1 = pa[(pa.m == "cqfm") & (pa.alpha == 1.0)]["tstr"]
cq_mean, cq_ci = cq1.mean(), 1.96 * cq1.std() / np.sqrt(len(cq1))
pr1 = pa[(pa.m == "prior_only") & (pa.alpha == 1.0)]["tstr"].mean()

fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.8))

ax = axes[0]
for m, c, ls in [("prior_only", C["prior"], "--"), ("cqfm", C["cqfm"], "-")]:
    g = pa[pa.m == m].groupby("alpha")["tstr"]
    mean, sem = g.mean(), 1.96 * g.std() / np.sqrt(g.count())
    ax.errorbar(A, mean[A], yerr=sem[A], color=c, ls=ls, lw=1.3,
                marker="o", ms=2.3, capsize=1.5, elinewidth=0.7)
ax.axhline(0.25, color="0.6", lw=0.6, ls=":")
ax.text(0.03, 0.256, "chance", color="0.45", fontsize=6)
ax.text(0.08, 0.435, "CQFM", color=C["cqfm"], fontsize=6.5)
ax.text(0.02, 0.318, "prior only\n(dashed)", color=C["prior"], fontsize=6.5)
ax.set_xlabel(r"class-info removal $\alpha$", fontsize=7)
ax.set_ylabel("TSTR accuracy", fontsize=7)
ax.set_xticks([0, 0.5, 1]); ax.set_ylim(0.20, 0.47)
ax.set_title("(a) TSTR vs. prior degradation", fontsize=7.5)

ax = axes[1]
ps = [b[0] for b in best]
ax.axhline(cq_mean, color=C["cqfm"], lw=0.9, ls="--")
ax.errorbar([306], [cq_mean], yerr=[cq_ci], color=C["cqfm"], marker="o",
            ms=3.4, capsize=1.5, elinewidth=0.7, lw=0, zorder=6)
ax.errorbar(ps, [b[1] for b in best], yerr=[b[2] for b in best],
            color="0.4", marker="^", ms=2.8, lw=1.1, capsize=1.5,
            elinewidth=0.7)
ax.axhline(pr1, color="0.6", lw=0.6, ls=":")
ax.set_xscale("log")
ax.set_xticks([198, 1136, 8640])
ax.set_xticklabels(["198", "1.1k", "8.6k"])
ax.minorticks_off()
ax.text(212, pr1 - 0.019, "prior only", color="0.45", fontsize=6)
ax.text(206, 0.404, "CQFM (306)", color=C["cqfm"], fontsize=6)
ax.text(11000, 0.424, "tuned cFM", color="0.35", fontsize=6, ha="center")
ax.axvspan(170, 390, color="#0072B2", alpha=0.08, zorder=0)
ax.set_xlabel("cFM parameters (tuned)", fontsize=7)
ax.set_ylim(0.20, 0.47)
ax.set_title(r"(b) cFM sweep at $\alpha{=}1$", fontsize=7.5)

for ax in axes:
    ax.grid(axis="y", color="0.92", lw=0.5)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
fig.tight_layout(pad=0.4)
fig.savefig(f"{PAPER}/fig_prior.pdf")
print("ok", [(p, round(m, 3)) for p, m, _ in best], "cqfm", round(cq_mean, 3))
