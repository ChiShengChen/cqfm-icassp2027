"""Animated view of the CQFM transport (README asset).

Two rows, same trained architecture, different starting points:

  row 1  alpha=0  informative prior -- already close to the data, so the
                  ten steps refine rather than rebuild
  row 2  alpha=1  class-agnostic prior -- the four classes start from the
                  same distribution and the circuit has to separate them,
                  which is the only regime where the quantum transport
                  demonstrably does work a same-size classical model cannot

One panel per class (solid = generated, dotted = the real held-out target),
so each class can be checked against its own target instead of being read
out of a four-curve tangle. The right-hand panel keeps the aggregate view:
mean pairwise distance between the four class means, drawn step by step
against the real data's value.

The panels plot each class mean *minus the mean over all four classes* --
what makes this class different -- not the raw spectrum. The raw spectra
are dominated by an envelope the four classes share (peak amplitude ~0.31
against a class-specific deviation of at most ~0.09), which hides exactly
the movement this animation is about. Sample-space spectra with the
envelope are in Fig. 3 of the paper (make_fig_samples.py).

Subject S9 (median subject by CQFM accuracy), seed 0, N=25.

Trajectories are cached in .anim_cache.npz so the plot can be re-styled
without re-training; delete the file or pass --refresh to retrain.
"""
import sys, os
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
import cqfm_core as cc

plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans",
                     "axes.linewidth": 0.6})

SUBJECT, SEED, N_GEN, T = 9, 0, 150, 10
CLS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]
CACHE = config.ROOT / ".anim_cache.npz"

z = np.load(config.RESULTS / "e2e3_v2" / f"gen_s{SUBJECT}_n25_seed{SEED}.npz")
Vte, yte = z["Vte"].astype(np.float64), z["yte"]
Vsub, ysub = z["Vsub"].astype(np.float64), z["ysub"]
yg = np.repeat(np.arange(4), N_GEN)


class ShrunkPrior:
    """Class prior with a knob that removes class information (alpha=1)."""
    def __init__(self, V, y, alpha):
        mu_g, sd_g = V.mean(0), V.std(0) + 1e-6
        self.mu = [(1 - alpha) * V[y == c].mean(0) + alpha * mu_g for c in range(4)]
        self.sd = [(1 - alpha) * (V[y == c].std(0) + 1e-6) + alpha * sd_g
                   for c in range(4)]
    def sample(self, c, n):
        x = self.mu[c] + self.sd[c] * np.random.randn(n, len(self.mu[c]))
        return x / np.linalg.norm(x, axis=-1, keepdims=True)


def trajectory(alpha):
    """Train a CQFM and return the ensemble after every flow step."""
    np.random.seed(SEED * 1000 + SUBJECT)
    prior = ShrunkPrior(Vsub, ysub, alpha)
    model = cc.CQFM(nq=6, L=6, T=T, seed=SEED)
    cc.train_cqfm(model, prior, Vsub, ysub, steps=1500)

    snaps = []
    with torch.no_grad():
        xs = [torch.tensor(prior.sample(c, N_GEN)) for c in range(4)]
        snaps.append(np.concatenate([x.numpy() for x in xs]))
        for k in range(T):
            nxt = []
            for c in range(4):
                cc_ = torch.full((N_GEN,), c, dtype=torch.long)
                tt = torch.full((N_GEN,), k / T, dtype=torch.float64)
                br, p = model.branches(xs[c], tt, cc_)
                r = torch.bernoulli(p[:, 1].clamp(0, 1)).long()
                x = br[torch.arange(N_GEN), r]
                nxt.append(x / x.norm(dim=-1, keepdim=True))
            xs = nxt
            snaps.append(np.concatenate([x.numpy() for x in xs]))
    return np.stack([cc.project_nonneg(s) for s in snaps])


if CACHE.exists() and "--refresh" not in sys.argv:
    print("using cached trajectories:", CACHE, flush=True)
    _c = np.load(CACHE)
    traj0, traj1 = _c["traj0"], _c["traj1"]
else:
    print("training alpha=0 ...", flush=True)
    traj0 = trajectory(0.0)
    print("training alpha=1 ...", flush=True)
    traj1 = trajectory(1.0)
    np.savez_compressed(CACHE, traj0=traj0, traj1=traj1)


def separation(V, y):
    """Mean pairwise distance between the four class means."""
    m = [V[y == c].mean(0) for c in range(4)]
    return float(np.mean([np.linalg.norm(m[i] - m[j])
                          for i in range(4) for j in range(i + 1, 4)]))

def class_dev(V, y):
    """Per-class mean minus the mean over all classes: the class signal
    alone, with the envelope the four classes share divided out."""
    m = np.stack([V[y == c].mean(0) for c in range(4)])
    return m - m.mean(0)

real_dev = class_dev(Vte, yte)
real_sep = separation(Vte, yte)
DEV = 0.105                   # shared y-limit for the class panels
sep0 = [separation(V, yg) for V in traj0]
sep1 = [separation(V, yg) for V in traj1]
sep_max = max(max(sep0), max(sep1), real_sep) * 1.18

fig = plt.figure(figsize=(9.4, 3.9))
gs = GridSpec(2, 6, figure=fig, width_ratios=[1, 1, 1, 1, 0.30, 1.45],
              wspace=0.18, hspace=0.34)
rows = [("informative prior   $\\alpha$=0", traj0, sep0),
        ("class-agnostic prior   $\\alpha$=1", traj1, sep1)]

art = []
for i, (label, traj, seps) in enumerate(rows):
    lines = []
    for c in range(4):
        ax = fig.add_subplot(gs[i, c])
        ax.axhline(0, color="0.75", lw=0.6, zorder=1)
        ax.plot(real_dev[c], color=CLS[c], lw=1.0, ls=":", alpha=.8)
        lines.append(ax.plot([], [], color=CLS[c], lw=1.6)[0])
        for b in (16, 32, 48):
            ax.axvline(b, color="0.92", lw=0.5, zorder=0)
        ax.set_xlim(0, 63); ax.set_ylim(-DEV, DEV)
        ax.set_xticks([8, 24, 40, 56]); ax.set_xticklabels(["1", "2", "3", "4"])
        ax.tick_params(labelsize=6, length=2, pad=1.5)
        ax.set_yticks([-0.1, 0, 0.1])
        if c == 0:
            ax.set_ylabel("class deviation", fontsize=7)
        else:
            ax.set_yticklabels([])
        if i == 0:
            ax.set_title(f"class {c + 1}", fontsize=8, pad=3, color=CLS[c])
        else:
            ax.set_xlabel("CSP comp.", fontsize=6.5, labelpad=1)
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)

    axR = fig.add_subplot(gs[i, 5])
    axR.axhline(real_sep, color="0.6", lw=0.9, ls=":")
    axR.text(T * 0.98, real_sep + sep_max * 0.03, "real data", fontsize=6.5,
             color="0.45", ha="right")
    trace, = axR.plot([], [], color="#333333", lw=1.8, marker="o", ms=2.6)
    axR.set_xlim(-0.4, T + 0.4); axR.set_ylim(0, sep_max)
    axR.set_xticks([0, 5, 10]); axR.tick_params(labelsize=7, length=2, pad=1.5)
    axR.set_ylabel("class separation", fontsize=7)
    if i == 0:
        axR.set_title("how far apart the classes are", fontsize=8, pad=8)
    else:
        axR.set_xlabel("flow step", fontsize=7, labelpad=1)
    axR.grid(axis="y", color="0.93", lw=0.5); axR.set_axisbelow(True)
    for sp in ["top", "right"]:
        axR.spines[sp].set_visible(False)
    art.append((lines, trace, traj, seps))

step_txt = fig.text(0.5, 0.975, "", ha="center", fontsize=9.5, weight="bold")
for i, (label, _, _) in enumerate(rows):
    fig.text(0.008, 0.705 - 0.475 * i, label, rotation=90, va="center",
             ha="left", fontsize=8, color="#1c3f52", weight="bold")

handles = [Line2D([], [], color="0.35", lw=1.6, label="generated"),
           Line2D([], [], color="0.35", lw=1.0, ls=":", label="real (held out)")]
fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False,
           fontsize=7.5, bbox_to_anchor=(0.5, 0.005))
fig.subplots_adjust(left=0.075, right=0.985, top=0.905, bottom=0.135)

HOLD = 6                      # frames to hold on the last step


def draw(f):
    k = min(f, T)
    step_txt.set_text(f"flow step  {k} / {T}" + ("   (converged)" if f > T else ""))
    for lines, trace, traj, seps in art:
        dev = class_dev(traj[k], yg)
        for c in range(4):
            lines[c].set_data(np.arange(64), dev[c])
        trace.set_data(np.arange(k + 1), seps[:k + 1])
    return []


anim = FuncAnimation(fig, draw, frames=T + 1 + HOLD, interval=420, blit=False)
out = config.ROOT / "assets" / "flow.gif"
out.parent.mkdir(parents=True, exist_ok=True)
anim.save(out, writer=PillowWriter(fps=2.4))
print("wrote", out, os.path.getsize(out) // 1024, "KB")
