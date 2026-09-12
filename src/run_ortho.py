"""Does CQFM's edge come from the measured-ancilla channel, or just from
its orthogonal near-identity parameterization?

The alpha=1 comparison in the paper pits CQFM (306 params, a real-orthogonal
circuit) against MLP velocity fields at 198/332. Those are bottleneck MLPs,
so the comparison confounds two things: the quantum channel, and the fact
that CQFM is a structured orthogonal near-identity map. At 6+1 qubits CQFM
is classically simulable anyway, so "quantum vs classical" is really
"orthogonal near-identity vs MLP".

OrthoFlow removes the confound. It is CQFM with the ancilla and the
measurement deleted and nothing else changed: same RY + ring-CRY family,
same 0.05*randn near-identity init, same theta + w*t + e_c conditioning,
same OT-paired per-step map regression, same T=10. Each step is therefore a
single orthogonal map rather than a channel.

  L=6 -> 252 params, L=8 -> 336: these bracket CQFM's 306, mirroring the
  198/332 bracketing the paper already uses for the MLP baseline.

If OrthoFlow matches CQFM, the credit belongs to the parameterization and
the paper's attribution to the channel is wrong. If CQFM still wins, the
measured-ancilla channel is what the 306 parameters buy.

Two regimes, both already run for CQFM so the numbers are comparable:
  a1  class-agnostic prior (alpha=1), the paper's controlled probe
  xs  prior transferred from the other eight subjects, the deployment case

Resumable: one JSON per (subject, seed, variant).
SHARED MACHINE: keep --workers small and nice(1) this.
"""
import os, sys, json, time, argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
OUT = "/media/meow/Data_B/Quantum_data_aug/results/ortho"
N_SHOT, N_GEN, STEPS, T, N_COMP, KBINS = 25, 200, 1500, 10, 4, 16
VARIANTS = [("a1", 6), ("a1", 8), ("xs", 6)]


class OrthoFlow:
    """CQFM's parameterization with the ancilla and measurement removed."""
    def __init__(self, nq=6, L=6, T=10, seed=0):
        import torch, cqfm_core as cc
        torch.manual_seed(seed)
        self.nq, self.L, self.T = nq, L, T
        self.block = cc._make_block(nq, L)
        g = lambda *s: torch.nn.Parameter(0.05 * torch.randn(*s, dtype=torch.float64))
        self.theta, self.w_t = g(L, nq), g(L, nq)
        self.emb, self.theta_ent = g(4, L, nq), g(L, nq)
        self.params = [self.theta, self.w_t, self.emb, self.theta_ent]
        self.n_params = sum(p.numel() for p in self.params)

    def _step(self, x, t, c):
        ang = self.theta[None] + self.w_t[None] * t[:, None, None] + self.emb[c]
        ent = self.theta_ent[None].expand(x.shape[0], -1, -1)
        return self.block(x, ang, ent).real

    def loss_step(self, xin, xtg, t, c):
        out = self._step(xin, t, c)
        return (1 - (out * xtg).sum(-1) ** 2).mean()

    def generate(self, prior, n_per_class):
        import torch
        outs, labels = [], []
        with torch.no_grad():
            for c in range(4):
                x = torch.tensor(prior.sample(c, n_per_class))
                cc_ = torch.full((n_per_class,), c, dtype=torch.long)
                for k in range(self.T):
                    tt = torch.full((n_per_class,), k / self.T, dtype=torch.float64)
                    x = self._step(x, tt, cc_)
                    x = x / x.norm(dim=-1, keepdim=True)
                outs.append(x.numpy()); labels.append(np.full(n_per_class, c))
        return np.concatenate(outs), np.concatenate(labels)


def mlp_acc(Vtr, ytr, Vte, yte, seed):
    from sklearn.neural_network import MLPClassifier
    return float(MLPClassifier(hidden_layer_sizes=(64,), alpha=1e-3,
                               max_iter=800, random_state=seed)
                 .fit(Vtr, ytr).score(Vte, yte))


def run_one(task):
    subject, seed, regime, L = task
    os.makedirs(OUT, exist_ok=True)
    path = f"{OUT}/s{subject}_seed{seed}_{regime}_L{L}.json"
    if os.path.exists(path):
        return path, "skip"
    try:
        import torch
        torch.set_num_threads(1)
        import cqfm_core as cc
        from run_crosssubj import ClassGaussian

        np.random.seed(seed * 1000 + subject)
        Xtr, ytr, Xte, yte = cc.load_subject(subject)
        idx = cc.subsample_idx(ytr, N_SHOT, seed)
        Xsub, ysub = Xtr[idx], ytr[idx]
        enc = cc.CSPMagEncoder(N_COMP, KBINS).fit(Xsub, ysub)
        Vsub, Vte = enc.encode(Xsub), enc.encode(Xte)

        if regime == "a1":            # class-agnostic prior, same as run_prior_sens
            mu_g, sd_g = Vsub.mean(0), Vsub.std(0) + 1e-6
            class P:
                mu = [mu_g] * 4
                sd = [sd_g] * 4
                def sample(self, c, n, rng=None):
                    r = np.random if rng is None else rng
                    x = self.mu[c] + self.sd[c] * r.randn(n, len(self.mu[c]))
                    return x / np.linalg.norm(x, axis=-1, keepdims=True)
            prior = P()
        else:                          # transferred from the other eight subjects
            Xo, yo = [], []
            for o in range(1, 10):
                if o == subject:
                    continue
                Xb, yb, _, _ = cc.load_subject(o)
                Xo.append(Xb); yo.append(yb)
            prior = ClassGaussian(enc.encode(np.concatenate(Xo)), np.concatenate(yo))

        t0 = time.time()
        m = OrthoFlow(nq=6, L=L, T=T, seed=seed)
        cc.train_cqfm(m, prior, Vsub, ysub, steps=STEPS)
        Vg, yg = m.generate(prior, N_GEN)
        Vg = cc.project_nonneg(Vg)
        res = {"subject": subject, "seed": seed, "regime": regime, "L": L,
               "n_params": m.n_params, "seconds": round(time.time() - t0, 1),
               "c2st": cc.c2st(Vg, yg, Vte, yte, seed=seed),
               "psd": cc.psd_dist(Vg, yg, Vte, yte),
               "aug": mlp_acc(np.concatenate([Vsub, Vg]),
                              np.concatenate([ysub, yg]), Vte, yte, seed),
               "tstr": mlp_acc(Vg, yg, Vte, yte, seed)}
        with open(path, "w") as f:
            json.dump(res, f, indent=1)
        return path, "done"
    except Exception:
        import traceback
        with open(path + ".err", "w") as f:
            f.write(traceback.format_exc())
        return path, "ERROR"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    tasks = [(s, sd, r, L) for s in range(1, 10) for sd in range(args.seeds)
             for r, L in VARIANTS]
    todo = [t for t in tasks
            if not os.path.exists(f"{OUT}/s{t[0]}_seed{t[1]}_{t[2]}_L{t[3]}.json")]
    print(f"{len(tasks)} tasks, {len(todo)} to run, {args.workers} workers", flush=True)
    from concurrent.futures import ProcessPoolExecutor, as_completed
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for fut in as_completed({ex.submit(run_one, t): t for t in todo}):
            path, status = fut.result(); done += 1
            if done % 10 == 0 or status != "done":
                print(f"[{done}/{len(todo)}] {status}", flush=True)
    print("all done", flush=True)
