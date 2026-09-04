"""Graphical abstract: where the flow starts decides where it ends.

A 2-D PCA view of the 64-dim encoding, with both generators' samples drawn
as moving points and short fading tails, against the cloud of real
held-out trials.

  orange  QuDDPM   -- Haar start. Sits 4.7 sigma from the real data and
                      jitters 1.25 sigma per step without ever closing the
                      gap; its net displacement equals one step's, so the
                      ten steps cancel.
  blue    CQFM     -- class-conditional prior. Starts 0.7 sigma from the
                      real centroid, i.e. already inside the cloud, and
                      stays there.

Honest about the projection: the first two components carry only ~27% of
the variance, so this is a schematic, not a faithful metric embedding. It
is fair for the one claim it makes -- QuDDPM is off the data manifold and
CQFM is on it -- because that separation is 4.7 sigma and survives any
reasonable projection (C2ST against real is 1.000 for QuDDPM in the full
64 dimensions). It would NOT be fair for reading off class structure: the
four class centroids are only 0.62 sigma apart here, so classes overlap
heavily in 2-D. Use flow.gif for the class-structure story.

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
from sklearn.decomposition import PCA

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config

plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans",
                     "axes.linewidth": 0.6})

SUBJECT, SEED, T = 9, 0, 10
NSHOW, TAIL, HOLD = 45, 5, 8
C_QD, C_CQ, C_REAL = "#D55E00", "#0072B2", "0.62"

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

fig, ax = plt.subplots(figsize=(6.6, 3.9))

# the data manifold: real trials, with a density contour behind them
try:
    from scipy.stats import gaussian_kde
    kde = gaussian_kde(R.T)
    gx, gy = np.mgrid[R[:, 0].min() - .3:R[:, 0].max() + .3:120j,
                      R[:, 1].min() - .3:R[:, 1].max() + .3:120j]
    ax.contourf(gx, gy, kde(np.vstack([gx.ravel(), gy.ravel()])).reshape(gx.shape),
                levels=6, cmap="Greys", alpha=.30, zorder=0)
except Exception:
    pass
ax.scatter(R[:, 0], R[:, 1], s=7, c=C_REAL, alpha=.45, lw=0, zorder=1)

groups = []
for P, col, lab in [(P_qd, C_QD, "QuDDPM"), (P_cq, C_CQ, "CQFM")]:
    tails = LineCollection([], colors=col, linewidths=0.6, alpha=.35, zorder=2)
    ax.add_collection(tails)
    pts = ax.scatter([], [], s=16, facecolor=col, edgecolor="white",
                     linewidth=0.4, zorder=3, label=lab)
    groups.append((P, tails, pts, col))

lim = np.concatenate([R, P_qd.reshape(-1, 2), P_cq.reshape(-1, 2)])
mx, my = lim[:, 0], lim[:, 1]
ax.set_xlim(mx.min() - .05, mx.max() + .05)
ax.set_ylim(my.min() - .05, my.max() + .05)
ax.set_xlabel(f"PC 1  ({ev[0]*100:.0f}% var)", fontsize=8)
ax.set_ylabel(f"PC 2  ({ev[1]*100:.0f}% var)", fontsize=8)
ax.tick_params(labelsize=7)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)

ax.text(0.5, 1.10, "Where the flow starts decides where it ends",
        transform=ax.transAxes, ha="center", fontsize=10.5, weight="bold")
step_txt = ax.text(0.5, 1.028, "", transform=ax.transAxes, ha="center",
                   fontsize=8.5, color="0.35")
ax.text(*(rc + [0, sig * 1.5]), "real trials", fontsize=8, color="0.35",
        ha="center")
d_txt = ax.text(0.015, 0.975, "", transform=ax.transAxes, va="top",
                fontsize=8, linespacing=1.5)
ax.legend(loc="lower left", frameon=False, fontsize=8, scatterpoints=1)
fig.tight_layout(rect=[0, 0, 1, 0.90])


def draw(f):
    k = min(f, T)
    step_txt.set_text(f"flow step {k} / {T}" + ("   (done)" if f > T else ""))
    for P, tails, pts, col in groups:
        pts.set_offsets(P[k])
        lo = max(0, k - TAIL)
        segs = [P[j:j + 2, i] for i in range(NSHOW) for j in range(lo, k)]
        tails.set_segments(segs)
    d_txt.set_text("distance from the real data\n"
                   "QuDDPM  %.1f$\\sigma$\nCQFM     %.1f$\\sigma$"
                   % (d_qd[k], d_cq[k]))
    d_txt.set_color("0.25")
    return []


anim = FuncAnimation(fig, draw, frames=T + 1 + HOLD, interval=420, blit=False)
out = config.ROOT / "assets" / "manifold.gif"
out.parent.mkdir(parents=True, exist_ok=True)
anim.save(out, writer=PillowWriter(fps=2.4))
print("wrote", out, os.path.getsize(out) // 1024, "KB")
