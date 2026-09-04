"""Graphical abstract: where the flow starts decides where it ends.

Two panels, animated together.

  (a) the idea      -- a schematic. A data manifold with the four classes
                       on it, a Haar-noise region far away, and the
                       class-conditional prior sitting on the manifold's
                       edge. Tokens walk from each starting point.
  (b) the measurement -- the same story in the actual data: a 2-D PCA view
                       of the 64-dim encoding, with real held-out trials in
                       grey and both generators' samples drawn as moving
                       points with fading trajectory tails.

The schematic is drawn to match what panel (b) measures, not to flatter:

  orange  QuDDPM   -- Haar start, 4.8 sigma from the real data. Moves 1.25
                      sigma per step in this projection but its net
                      displacement after ten steps is also 1.25 sigma, so
                      the steps cancel. The cartoon shows a walk that
                      wanders and never arrives, because that is what the
                      numbers say.
  blue    CQFM     -- class-conditional prior, 0.6 sigma from the real
                      centroid: already inside the cloud, and it stays.

Honest about the projection in (b): the first two components carry only
~27% of the variance, so it is a schematic too. It is fair for the one
claim it makes -- QuDDPM off the data manifold, CQFM on it -- because that
separation is 4.8 sigma and survives any reasonable projection (C2ST
against real is 1.000 for QuDDPM in the full 64 dimensions). It would NOT
be fair for reading off class structure: the four class centroids are only
0.62 sigma apart here. Use flow.gif for the class-structure story.

Reads the cached trajectories from make_anim_flow.py and
make_anim_compare.py; run those first. No training, seconds to render.
"""
import sys, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection
from matplotlib.patches import Ellipse
from sklearn.decomposition import PCA

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config

plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans",
                     "axes.linewidth": 0.6})

SUBJECT, SEED, T = 9, 0, 10
NSHOW, TAIL, HOLD = 45, 5, 8
NTOK = 7                                  # tokens per method in the cartoon
C_QD, C_CQ, C_REAL = "#D55E00", "#0072B2", "0.62"
CLS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]

fc, cc_ = config.ROOT / ".anim_cmp_cache.npz", config.ROOT / ".anim_cache.npz"
for f in (fc, cc_):
    if not f.exists():
        sys.exit("missing %s -- run make_anim_compare.py / make_anim_flow.py"
                 % f)
qd = np.load(fc)["qd"][::-1]                 # replay noise -> data
cq = np.load(cc_)["traj0"]

z = np.load(config.RESULTS / "e2e3_v2" / f"gen_s{SUBJECT}_n25_seed{SEED}.npz")
Vte = z["Vte"].astype(np.float64)

# One projection for everything, fitted on real + every snapshot, so the
# frame never moves under the points.
pool = np.concatenate([Vte] + [t[k] for t in (qd, cq) for k in range(T + 1)])
pca = PCA(2).fit(pool)
ev = pca.explained_variance_ratio_
R = pca.transform(Vte)
sig = R.std(0).mean()
rc = R.mean(0)

rng = np.random.RandomState(0)
sel = rng.choice(qd.shape[1], NSHOW, replace=False)
P_qd = np.stack([pca.transform(qd[k][sel]) for k in range(T + 1)])
P_cq = np.stack([pca.transform(cq[k][sel]) for k in range(T + 1)])

d_qd = [np.linalg.norm(P_qd[k].mean(0) - rc) / sig for k in range(T + 1)]
d_cq = [np.linalg.norm(P_cq[k].mean(0) - rc) / sig for k in range(T + 1)]
print("distance to the real centroid, in units of the real spread:")
print("  QuDDPM %.2f -> %.2f | CQFM %.2f -> %.2f"
      % (d_qd[0], d_qd[-1], d_cq[0], d_cq[-1]))

# ---------------------------------------------------------------- cartoon
# Token paths for panel (a). Orange wanders inside its own region and never
# leaves it; blue takes a short directed hop onto the manifold. Both match
# the measured behaviour in panel (b) -- see the module docstring.
g = np.random.RandomState(7)
HAAR_C, PRIOR_C = np.array([0.17, 0.50]), np.array([0.605, 0.50])
S_qd = np.zeros((T + 1, NTOK, 2)); S_cq = np.zeros((T + 1, NTOK, 2))
S_qd[0] = HAAR_C + g.randn(NTOK, 2) * 0.045
S_cq[0] = PRIOR_C + g.randn(NTOK, 2) * 0.032
for k in range(1, T + 1):
    step = g.randn(NTOK, 2) * 0.052                  # large, undirected
    nxt = S_qd[k - 1] + step
    off = nxt - HAAR_C                               # keep it in its region
    r = np.linalg.norm(off, axis=1, keepdims=True)
    S_qd[k] = HAAR_C + off * np.minimum(1.0, 0.105 / (r + 1e-9))
    # small, directed: a tenth of the way onto the manifold each step
    S_cq[k] = S_cq[k - 1] + (np.array([0.062, 0.0]) / T
                             + g.randn(NTOK, 2) * 0.004)

fig, (axS, axR) = plt.subplots(1, 2, figsize=(8.4, 3.7),
                               gridspec_kw={"width_ratios": [1.02, 1]})

# -- (a) the idea
axS.set_xlim(0, 1); axS.set_ylim(0.06, 0.94); axS.axis("off")
for w, h, a in [(0.40, 0.60, .07), (0.33, 0.50, .09), (0.25, 0.38, .11),
                (0.17, 0.26, .13)]:
    axS.add_patch(Ellipse((0.815, 0.50), w, h, angle=-22, facecolor="0.35",
                          alpha=a, lw=0, zorder=1))
for (cx, cy), col in zip([(0.78, 0.63), (0.89, 0.55), (0.76, 0.41),
                          (0.88, 0.37)], CLS):
    axS.scatter(*(cx + g.randn(9) * 0.020, cy + g.randn(9) * 0.020),
                s=8, c=col, alpha=.72, lw=0, zorder=2)
axS.text(0.815, 0.855, "data manifold", ha="center", fontsize=8.5,
         color="0.30", weight="bold")
axS.text(0.815, 0.805, "(four overlapping classes)", ha="center",
         fontsize=7, color="0.45")

axS.add_patch(Ellipse(HAAR_C, 0.30, 0.30, facecolor=C_QD, alpha=.07, lw=0))
axS.scatter(*(HAAR_C[0] + g.randn(26) * 0.048,
              HAAR_C[1] + g.randn(26) * 0.048),
            s=5, c="0.55", alpha=.55, lw=0, zorder=1)
axS.text(HAAR_C[0], 0.70, "Haar noise", ha="center", fontsize=8.5,
         color=C_QD, weight="bold")
axS.text(HAAR_C[0], 0.655, "no class information", ha="center", fontsize=7,
         color="0.45")

axS.add_patch(Ellipse(PRIOR_C, 0.15, 0.20, facecolor=C_CQ, alpha=.10, lw=0))
axS.text(PRIOR_C[0] - 0.01, 0.30, "class prior", ha="center", fontsize=8.5,
         color=C_CQ, weight="bold")
axS.text(PRIOR_C[0] - 0.01, 0.255, "already on the manifold", ha="center",
         fontsize=7, color="0.45")

tailS_qd = LineCollection([], colors=C_QD, linewidths=0.7, alpha=.4, zorder=3)
tailS_cq = LineCollection([], colors=C_CQ, linewidths=0.7, alpha=.4, zorder=3)
axS.add_collection(tailS_qd); axS.add_collection(tailS_cq)
tokS_qd = axS.scatter([], [], s=26, facecolor=C_QD, edgecolor="white",
                      linewidth=0.5, zorder=4)
tokS_cq = axS.scatter([], [], s=26, facecolor=C_CQ, edgecolor="white",
                      linewidth=0.5, zorder=4)
axS.set_title("(a)  the idea", fontsize=9, loc="left", color="0.30")

# -- (b) the measurement
try:
    from scipy.stats import gaussian_kde
    kde = gaussian_kde(R.T)
    gx, gy = np.mgrid[R[:, 0].min() - .3:R[:, 0].max() + .3:120j,
                      R[:, 1].min() - .3:R[:, 1].max() + .3:120j]
    axR.contourf(gx, gy,
                 kde(np.vstack([gx.ravel(), gy.ravel()])).reshape(gx.shape),
                 levels=6, cmap="Greys", alpha=.30, zorder=0)
except Exception:
    pass
axR.scatter(R[:, 0], R[:, 1], s=7, c=C_REAL, alpha=.45, lw=0, zorder=1)

groups = []
for P, col, lab in [(P_qd, C_QD, "QuDDPM"), (P_cq, C_CQ, "CQFM")]:
    tl = LineCollection([], colors=col, linewidths=0.6, alpha=.35, zorder=2)
    axR.add_collection(tl)
    pt = axR.scatter([], [], s=15, facecolor=col, edgecolor="white",
                     linewidth=0.4, zorder=3, label=lab)
    groups.append((P, tl, pt))

lim = np.concatenate([R, P_qd.reshape(-1, 2), P_cq.reshape(-1, 2)])
axR.set_xlim(lim[:, 0].min() - .05, lim[:, 0].max() + .05)
axR.set_ylim(lim[:, 1].min() - .05, lim[:, 1].max() + .05)
axR.set_xlabel(f"PC 1  ({ev[0]*100:.0f}% var)", fontsize=8)
axR.set_ylabel(f"PC 2  ({ev[1]*100:.0f}% var)", fontsize=8)
axR.tick_params(labelsize=7)
for s in ["top", "right"]:
    axR.spines[s].set_visible(False)
axR.set_title("(b)  the measurement  —  BCI IV-2a, subject S9",
              fontsize=9, loc="left", color="0.30")
axR.text(rc[0], rc[1] + sig * 1.7, "real trials", fontsize=7.5,
         color="0.35", ha="center")
d_txt = axR.text(0.985, 0.035, "", transform=axR.transAxes, va="bottom",
                 ha="right", fontsize=7.5, color="0.25", linespacing=1.5)
axR.legend(loc="lower left", frameon=False, fontsize=7.5, scatterpoints=1)

fig.suptitle("Where the flow starts decides where it ends",
             fontsize=11.5, weight="bold", y=0.985)
step_txt = fig.text(0.5, 0.913, "", ha="center", fontsize=8.5, color="0.35")
fig.tight_layout(rect=[0, 0, 1, 0.895])


def segs(P, k):
    lo = max(0, k - TAIL)
    return [P[j:j + 2, i] for i in range(P.shape[1]) for j in range(lo, k)]


def draw(f):
    k = min(f, T)
    step_txt.set_text(f"flow step {k} / {T}" + ("   (done)" if f > T else ""))
    tokS_qd.set_offsets(S_qd[k]); tokS_cq.set_offsets(S_cq[k])
    tailS_qd.set_segments(segs(S_qd, k)); tailS_cq.set_segments(segs(S_cq, k))
    for P, tl, pt in groups:
        pt.set_offsets(P[k]); tl.set_segments(segs(P, k))
    d_txt.set_text("distance from the real data\n"
                   "QuDDPM  %.1f$\\sigma$\nCQFM     %.1f$\\sigma$"
                   % (d_qd[k], d_cq[k]))
    return []


anim = FuncAnimation(fig, draw, frames=T + 1 + HOLD, interval=420, blit=False)
out = config.ROOT / "assets" / "manifold.gif"
out.parent.mkdir(parents=True, exist_ok=True)
anim.save(out, writer=PillowWriter(fps=2.4))
print("wrote", out, os.path.getsize(out) // 1024, "KB")
