"""Fig. 4: what the models actually generate.

Row 1 — class structure: class-mean spectra in the 64-d encoded space.
The leftmost panel is the real held-out data; a model reproduces class
structure if its four curves separate the way the real ones do.

Row 2 — samples: 15 individual generated spectra for one class, over the
15 real ones in grey. Shows what a single generated "signal" looks like
and whether the model is diverse or collapsed.

Subject: the MEDIAN subject by CQFM downstream accuracy at N=25 (S9),
seed 0 — chosen before looking at the plots, not cherry-picked.
"""
import config
import sys, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

plt.rcParams.update({"font.size": 7.5, "font.family": "DejaVu Sans",
                     "axes.linewidth": 0.6, "pdf.fonttype": 42})

RES = str(config.RESULTS)
PAPER = str(config.PAPER)
SUBJECT, SEED, SHOW_CLASS = 9, 0, 0
CLS_C = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]

z = np.load(f"{RES}/e2e3_v2/gen_s{SUBJECT}_n25_seed{SEED}.npz")
Vte, yte = z["Vte"].astype(np.float64), z["yte"]
Vsub, ysub = z["Vsub"].astype(np.float64), z["ysub"]
yg = np.repeat(np.arange(4), 200)

# regenerate tuned classical FM samples (not stored during the sweep)
from run_cfm_sweep import ShrunkPrior, train_cfm
import cqfm_core as cc
rng = np.random.RandomState(SEED * 1000 + SUBJECT)
Vcfm, _ = train_cfm(Vsub, ysub, ShrunkPrior(Vsub, ysub, 0.0), (2,), 1e-3, 1e-3, SEED, rng)
Vcfm = cc.project_nonneg(Vcfm)

panels = [
    ("Real data (held-out)", None, None),
    ("Prior only", z["prior_info"].astype(np.float64), yg),
    ("CQFM (ours)", z["cqfm_info"].astype(np.float64), yg),
    ("cFM (332 params)", Vcfm, yg),
    ("QuDDPM (official)", z["quddpm"].astype(np.float64), yg),
]

fig, axes = plt.subplots(2, 5, figsize=(7.0, 2.45))

for j, (title, Vg, yv) in enumerate(panels):
    # ---------- row 1: class-mean spectra ----------
    ax = axes[0, j]
    X, yv2 = (Vte, yte) if Vg is None else (Vg, yv)
    for c in range(4):
        ax.plot(X[yv2 == c].mean(0), color=CLS_C[c], lw=0.9, zorder=3)
    for b in (16, 32, 48):
        ax.axvline(b, color="0.88", lw=0.5, zorder=0)
    ax.set_xlim(0, 63); ax.set_ylim(0, 0.30)
    ax.set_xticks([]); ax.set_yticks([0, 0.15, 0.30])
    ax.tick_params(labelsize=6.5)
    if j > 0:
        ax.set_yticklabels([])
    else:
        ax.set_ylabel("class-mean\namplitude", fontsize=6.8)
    ax.set_title(title, fontsize=7.2, pad=3)
    for s_ in ["top", "right"]:
        ax.spines[s_].set_visible(False)

    # ---------- row 2: individual sample spectra ----------
    ax = axes[1, j]
    Rc = Vte[yte == SHOW_CLASS][:15]
    for r in Rc:
        ax.plot(r, color="0.75", lw=0.5, zorder=1)
    if Vg is not None:
        Gc = Vg[yv == SHOW_CLASS][:15]
        for g in Gc:
            ax.plot(g, color=CLS_C[SHOW_CLASS], lw=0.5, alpha=.55, zorder=3)
    for b in (16, 32, 48):
        ax.axvline(b, color="0.88", lw=0.5, zorder=0)
    ax.set_xlim(0, 63); ax.set_ylim(0, 0.62)
    ax.set_xticks([8, 24, 40, 56]); ax.set_xticklabels(["1", "2", "3", "4"],
                                                       fontsize=6.5)
    ax.set_yticks([0, 0.3, 0.6])
    ax.tick_params(labelsize=6.5)
    if j > 0:
        ax.set_yticklabels([])
    else:
        ax.set_ylabel("15 samples,\nclass 1", fontsize=6.8)
    ax.set_xlabel("CSP component", fontsize=6.8, labelpad=1)
    for s_ in ["top", "right"]:
        ax.spines[s_].set_visible(False)

handles = [Line2D([], [], color=CLS_C[c], lw=1.2, label=f"class {c+1}")
           for c in range(4)]
handles.append(Line2D([], [], color="0.75", lw=1.2, label="real"))
fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False,
           fontsize=6.8, handletextpad=0.25, columnspacing=1.4,
           bbox_to_anchor=(0.5, -0.012))

fig.tight_layout(rect=[0.012, 0.045, 1, 1])
fig.savefig(f"{PAPER}/fig_samples.pdf")
print(f"written (subject S{SUBJECT}, seed {SEED}, class {SHOW_CLASS+1} shown)")
