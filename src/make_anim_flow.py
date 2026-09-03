"""Animated view of the CQFM transport (README asset).

Two rows, same trained architecture, different starting points:

  row 1  alpha=0  informative prior -- already close to the data, so the
                  ten steps refine rather than rebuild
  row 2  alpha=1  class-agnostic prior -- the four class curves start
                  identical and the circuit has to separate them, which is
                  the only regime where the quantum transport demonstrably
                  does work a same-size classical model cannot

Left column : class-mean spectra (dotted = real held-out class means)
Right column: class separation -- mean pairwise distance between the four
              class means -- drawn step by step, with the real data's value
              as a reference line

Subject S9 (median subject by CQFM accuracy), seed 0, N=25.
"""
import sys, os
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
import cqfm_core as cc

plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans",
                     "axes.linewidth": 0.6})

SUBJECT, SEED, N_GEN, T = 9, 0, 150, 10
CLS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]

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
    return [cc.project_nonneg(s) for s in snaps]


print("training alpha=0 ...", flush=True)
traj0 = trajectory(0.0)
print("training alpha=1 ...", flush=True)
traj1 = trajectory(1.0)

def separation(V, y):
    """Mean pairwise distance between the four class means."""
    m = [V[y == c].mean(0) for c in range(4)]
    return float(np.mean([np.linalg.norm(m[i] - m[j])
                          for i in range(4) for j in range(i + 1, 4)]))

real_mean = [Vte[yte == c].mean(0) for c in range(4)]
real_sep = separation(Vte, yte)
sep0 = [separation(V, yg) for V in traj0]
sep1 = [separation(V, yg) for V in traj1]
sep_max = max(max(sep0), max(sep1), real_sep) * 1.18

fig, axes = plt.subplots(2, 2, figsize=(6.6, 4.0),
                         gridspec_kw={"width_ratios": [1.5, 1]})
rows = [("informative prior  ($\\alpha$=0)", traj0, sep0),
        ("class-agnostic prior  ($\\alpha$=1)", traj1, sep1)]

art = []
for i, (label, traj, seps) in enumerate(rows):
    axL, axR = axes[i]
    for c in range(4):
        axL.plot(real_mean[c], color=CLS[c], lw=0.8, ls=":", alpha=.55)
    lines = [axL.plot([], [], color=CLS[c], lw=1.5)[0] for c in range(4)]
    for b in (16, 32, 48):
        axL.axvline(b, color="0.9", lw=0.5, zorder=0)
    axL.set_xlim(0, 63); axL.set_ylim(0, 0.30)
    axL.set_xticks([8, 24, 40, 56]); axL.set_xticklabels(["1", "2", "3", "4"])
    axL.set_yticks([0, 0.15, 0.30])
    axL.tick_params(labelsize=7)
    axL.set_ylabel("class-mean\namplitude", fontsize=7.5)
    axL.set_title(label, fontsize=8.5, pad=4)
    if i == 1:
        axL.set_xlabel("CSP component", fontsize=7.5)
    for s in ["top", "right"]:
        axL.spines[s].set_visible(False)

    axR.axhline(real_sep, color="0.6", lw=0.9, ls=":")
    axR.text(T * 0.98, real_sep + sep_max * 0.03, "real data", fontsize=6.5,
             color="0.45", ha="right")
    trace, = axR.plot([], [], color="#0072B2", lw=1.8, marker="o", ms=2.6)
    axR.set_xlim(-0.4, T + 0.4); axR.set_ylim(0, sep_max)
    axR.set_xticks([0, 5, 10]); axR.tick_params(labelsize=7)
    axR.set_ylabel("class separation", fontsize=7.5)
    axR.set_title("how far apart the classes are", fontsize=8.5, pad=4)
    if i == 1:
        axR.set_xlabel("flow step", fontsize=7.5)
    axR.grid(axis="y", color="0.93", lw=0.5); axR.set_axisbelow(True)
    for sp in ["top", "right"]:
        axR.spines[sp].set_visible(False)
    art.append((lines, trace, traj, seps))

step_txt = fig.text(0.5, 0.965, "", ha="center", fontsize=9.5, weight="bold")
handles = [Line2D([], [], color=CLS[c], lw=1.6, label=f"class {c+1}")
           for c in range(4)]
handles.append(Line2D([], [], color="0.6", lw=1.0, ls=":", label="real"))
fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False,
           fontsize=7.5, bbox_to_anchor=(0.5, -0.005))
fig.tight_layout(rect=[0, 0.045, 1, 0.95])

HOLD = 6                      # frames to hold on the last step


def draw(f):
    k = min(f, T)
    step_txt.set_text(f"flow step  {k} / {T}" + ("   (converged)" if f > T else ""))
    for lines, trace, traj, seps in art:
        V = traj[k]
        for c in range(4):
            lines[c].set_data(np.arange(64), V[yg == c].mean(0))
        trace.set_data(np.arange(k + 1), seps[:k + 1])
    return []


anim = FuncAnimation(fig, draw, frames=T + 1 + HOLD, interval=420, blit=False)
out = config.ROOT / "assets" / "flow.gif"
out.parent.mkdir(parents=True, exist_ok=True)
anim.save(out, writer=PillowWriter(fps=2.4))
print("wrote", out, os.path.getsize(out) // 1024, "KB")
