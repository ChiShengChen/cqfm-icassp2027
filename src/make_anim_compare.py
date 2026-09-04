"""Side-by-side animation: QuDDPM's chain vs CQFM's (README asset).

All three rows take T=10 steps to the same target ensemble; what differs
is how much the starting point already knows.

  row 1  QuDDPM (official)  -- Haar start, no class information. Its
                               backward chain is replayed t=T down to t=0.
  row 2  CQFM, alpha=1      -- class-agnostic prior, also no class
                               information. This is the row that is
                               information-matched to QuDDPM, and so the
                               fair comparison: same handicap, both models
                               have to build class structure themselves.
  row 3  CQFM, alpha=0      -- class-conditional prior, the deployed
                               setting. Starts on top of the data.

Left column : eight individual generated trials of one class (colour) over
              real held-out trials (grey). Individual samples, not class
              means: the class means barely move for any of these, but the
              samples tell the models apart immediately.
Right column: C2ST against real held-out data, recomputed at every step
              (0.5 = indistinguishable, 1.0 = trivially separable). Same
              metric as Table 1 and Fig. 2 of the paper.

Two numbers are printed that the picture cannot show directly. The
per-step movement says how far a sample travels each step; the coherence
ratio (net displacement / mean per-step displacement, max T) says whether
those steps agreed. QuDDPM scores ~1: it moves violently and the steps
cancel, a random walk. CQFM scores ~9-10: it moves little, but every step
pushes the same way.

Unlike flow.gif, this one plots raw amplitudes rather than class
deviations: QuDDPM's spectra stay flat and structureless, which is a
raw-amplitude difference, not a subtle one.

Subject S9 (median subject by CQFM accuracy), seed 0, N=25.

QuDDPM training is the slow part (~15 min); its trajectory is cached in
.anim_cmp_cache.npz. Pass --refresh to retrain.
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

SUBJECT, SEED, N_GEN, T, L = 9, 0, 150, 10, 6
CLS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]
CACHE = config.ROOT / ".anim_cmp_cache.npz"
CQFM_CACHE = config.ROOT / ".anim_cache.npz"

z = np.load(config.RESULTS / "e2e3_v2" / f"gen_s{SUBJECT}_n25_seed{SEED}.npz")
Vte, yte = z["Vte"].astype(np.float64), z["yte"]
Vsub, ysub = z["Vsub"].astype(np.float64), z["ysub"]
yg = np.repeat(np.arange(4), N_GEN)


def quddpm_trajectory():
    """Train the official QuDDPM per class and keep every backward step.

    _train_one_class throws away all but the final state; backDataGeneration
    already returns states[t] for every t, so this repeats it and keeps them.
    """
    sys.path.insert(0, str(config.ROOT / "src"))
    import tf_stub  # noqa: F401  (must precede tensorcircuit)
    sys.path.insert(0, str(config.EXTERNAL / "QuantGenMdl" / "src"))
    import QDDPM_torch as Q

    n, na = 6, 1
    snaps = np.zeros((T + 1, 4 * N_GEN, 2 ** n))
    for c in range(4):
        seed = SEED * 17 + c
        torch.manual_seed(seed); np.random.seed(seed)
        states = torch.from_numpy(Vsub[ysub == c]).cfloat()
        Ndata = len(states)

        diff = Q.DiffusionModel(n=n, T=T, Ndata=Ndata)
        diff_hs = torch.from_numpy(np.linspace(1.0, 4.0, T))
        states_diff = np.zeros((T + 1, Ndata, 2 ** n), dtype=np.complex64)
        states_diff[0] = states.numpy()
        for t in range(1, T + 1):
            states_diff[t] = diff.set_diffusionData_t(
                t, states, diff_hs[:t], seed=seed + t).numpy()

        model = Q.QDDPM(n=n, na=na, T=T, L=L)
        model.set_diffusionSet(states_diff)
        inputs_T = diff.HaarSampleGeneration(Ndata, seed=seed + 999)

        params_tot = np.zeros((T, 2 * (n + na) * L), dtype=np.float32)
        for t in range(T - 1, -1, -1):
            inp = model.prepareInput_t(inputs_T, params_tot, t, Ndata)
            p = torch.tensor(np.random.normal(size=2 * (n + na) * L),
                             requires_grad=True)
            opt = torch.optim.Adam([p], lr=5e-4)
            for _ in range(400):
                idx = np.random.choice(states_diff.shape[1], size=Ndata,
                                       replace=False)
                loss = Q.naturalDistance(model.backwardOutput_t(inp, p),
                                         model.states_diff[t, idx])
                opt.zero_grad(); loss.backward(); opt.step()
            params_tot[t] = p.detach().numpy()
        print(f"  quddpm class {c} trained", flush=True)

        gen_T = Q.DiffusionModel(n=n, T=T, Ndata=N_GEN).HaarSampleGeneration(
            N_GEN, seed=seed + 555)
        # states[t] for every t, not just t=0
        allt = model.backDataGeneration(gen_T, params_tot, N_GEN)
        sl = slice(c * N_GEN, (c + 1) * N_GEN)
        from quddpm_baseline import decode_states
        for t in range(T + 1):
            Vg, _ = decode_states(allt[t, :, :2 ** n])
            snaps[t, sl] = cc.project_nonneg(Vg)
    return snaps


if CACHE.exists() and "--refresh" not in sys.argv:
    print("using cached QuDDPM trajectory:", CACHE, flush=True)
    qd = np.load(CACHE)["qd"]
else:
    print("training QuDDPM (4 classes x 10 backward steps) ...", flush=True)
    qd = quddpm_trajectory()
    np.savez_compressed(CACHE, qd=qd)

if not CQFM_CACHE.exists():
    sys.exit("missing %s -- run make_anim_flow.py first" % CQFM_CACHE)
_c = np.load(CQFM_CACHE)
cq = _c["traj0"]        # alpha=0, informative prior,   forward 0 -> T
cq1 = _c["traj1"]       # alpha=1, class-agnostic prior, forward 0 -> T

# QuDDPM's backward chain runs t=T (noise) down to t=0 (data); replay it so
# that frame k is "k steps of generation done" for both models.
qd = qd[::-1]

print("scoring C2ST at every step ...", flush=True)
c2_qd = [cc.c2st(qd[k], yg, Vte, yte, seed=0) for k in range(T + 1)]
c2_c1 = [cc.c2st(cq1[k], yg, Vte, yte, seed=0) for k in range(T + 1)]
c2_cq = [cc.c2st(cq[k], yg, Vte, yte, seed=0) for k in range(T + 1)]


def step_move(traj):
    """Mean distance an individual sample travels at each step."""
    return [0.0] + [float(np.linalg.norm(traj[k] - traj[k - 1], axis=1).mean())
                    for k in range(1, T + 1)]


def coherence(traj):
    """Net displacement / mean per-step displacement, max T.

    T means every step pushed the same way (directed transport); 1 means
    the steps cancelled out (a random walk that goes nowhere).
    """
    mv = step_move(traj)
    net = float(np.linalg.norm(traj[-1] - traj[0], axis=1).mean())
    return net / (np.mean(mv[1:]) + 1e-12)

mv_qd, mv_c1, mv_cq = step_move(qd), step_move(cq1), step_move(cq)
for nm, mv, c2, tr in [("QuDDPM  ", mv_qd, c2_qd, qd),
                       ("CQFM a=1", mv_c1, c2_c1, cq1),
                       ("CQFM a=0", mv_cq, c2_cq, cq)]:
    print("  %s step %.4f | C2ST %.3f -> %.3f | coherence %.2f / %d"
          % (nm, np.mean(mv[1:]), c2[0], c2[-1], coherence(tr), T), flush=True)

# Individual samples, not class means: the class means barely move for either
# model, but QuDDPM's samples churn violently while CQFM's sit still. That
# contrast -- motion without progress -- is the point of the animation.
SHOW_C, NSHOW = 0, 8
real_c = Vte[yte == SHOW_C][:14]
sel = np.arange(SHOW_C * N_GEN, SHOW_C * N_GEN + NSHOW)

fig, axes = plt.subplots(3, 2, figsize=(6.8, 5.5),
                         gridspec_kw={"width_ratios": [1.5, 1]})
# First two rows are information-matched: neither start knows the class.
rows = [("QuDDPM — Haar start, no class information",
         qd, c2_qd, mv_qd, "#D55E00"),
        ("CQFM — class-agnostic prior ($\\alpha$=1), no class information",
         cq1, c2_c1, mv_c1, "#009E73"),
        ("CQFM — class-conditional prior ($\\alpha$=0), the deployed setting",
         cq, c2_cq, mv_cq, "#0072B2")]

art = []
for i, (label, traj, c2, mv, col) in enumerate(rows):
    axL, axR = axes[i]
    for r in real_c:
        axL.plot(r, color="0.75", lw=0.6, alpha=.8, zorder=1)
    lines = [axL.plot([], [], color=col, lw=0.9, alpha=.85, zorder=3)[0]
             for _ in range(NSHOW)]
    for b in (16, 32, 48):
        axL.axvline(b, color="0.93", lw=0.5, zorder=0)
    axL.set_xlim(0, 63); axL.set_ylim(0, 0.62)
    axL.set_xticks([8, 24, 40, 56]); axL.set_xticklabels(["1", "2", "3", "4"])
    axL.set_yticks([0, 0.3, 0.6]); axL.tick_params(labelsize=7)
    axL.set_ylabel("amplitude", fontsize=7.5)
    axL.set_title(label, fontsize=8.5, pad=4, color=col)
    mtxt = axL.text(0.975, 0.93, "", transform=axL.transAxes, ha="right",
                    va="top", fontsize=7, color=col)
    if i == 2:
        axL.set_xlabel("CSP component", fontsize=7.5)
    for s in ["top", "right"]:
        axL.spines[s].set_visible(False)

    axR.axhline(0.5, color="0.6", lw=0.9, ls=":")
    axR.text(T * 0.98, 0.525, "indistinguishable", fontsize=6.5,
             color="0.45", ha="right")
    trace, = axR.plot([], [], color=col, lw=1.8, marker="o", ms=2.6)
    axR.set_xlim(-0.4, T + 0.4); axR.set_ylim(0.45, 1.03)
    axR.set_xticks([0, 5, 10]); axR.tick_params(labelsize=7)
    axR.set_ylabel("C2ST vs real", fontsize=7.5)
    if i == 0:
        axR.set_title("how separable from real data", fontsize=8.5, pad=4)
    if i == 2:
        axR.set_xlabel("generation step", fontsize=7.5)
    axR.grid(axis="y", color="0.93", lw=0.5); axR.set_axisbelow(True)
    for s in ["top", "right"]:
        axR.spines[s].set_visible(False)
    art.append((lines, trace, mtxt, traj, c2, mv))

step_txt = fig.text(0.5, 0.976, "", ha="center", fontsize=9.5, weight="bold")
handles = [Line2D([], [], color="0.75", lw=1.0, label="real trials"),
           Line2D([], [], color="#D55E00", lw=1.2, label="QuDDPM"),
           Line2D([], [], color="#009E73", lw=1.2, label="CQFM ($\\alpha$=1)"),
           Line2D([], [], color="#0072B2", lw=1.2, label="CQFM ($\\alpha$=0)")]
fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
           fontsize=7.5, bbox_to_anchor=(0.5, -0.004))
fig.tight_layout(rect=[0, 0.035, 1, 0.960])

HOLD = 6


def draw(f):
    k = min(f, T)
    step_txt.set_text(f"generation step  {k} / {T}"
                      + ("   (done)" if f > T else ""))
    for lines, trace, mtxt, traj, c2, mv in art:
        V = traj[k]
        for j, s in enumerate(sel):
            lines[j].set_data(np.arange(64), V[s])
        trace.set_data(np.arange(k + 1), c2[:k + 1])
        mtxt.set_text("" if k == 0 else "moved %.3f this step" % mv[k])
    return []


anim = FuncAnimation(fig, draw, frames=T + 1 + HOLD, interval=420, blit=False)
out = config.ROOT / "assets" / "compare.gif"
out.parent.mkdir(parents=True, exist_ok=True)
anim.save(out, writer=PillowWriter(fps=2.4))
print("wrote", out, os.path.getsize(out) // 1024, "KB")
