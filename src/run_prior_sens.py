"""Prior-quality sensitivity: does the transport correct a degraded prior?

Knob: class-information shrinkage alpha.
  mu_c(a)    = (1-a) mu_c + a mu_global
  sigma_c(a) = (1-a) sigma_c + a sigma_global
alpha=0: the informative prior used in the main experiments.
alpha=1: class-agnostic global Gaussian (prior alone carries NO class
information; any class structure in the output must come from the
CQFM conditioning).

For each (subject, seed) at N=25 and each alpha: evaluate prior-only
vs CQFM (trained on that prior, main-budget) on C2ST / LSD / MLP
augmented accuracy. Encoded vectors are reused from the saved v2 npz.
"""
import config
import os, sys, json, time, argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
DIR = str(config.RESULTS / "e2e3_v2")
OUT = str(config.RESULTS / "prior_sens")
ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]
N_GEN = 200
STEPS = 1500


class ShrunkPrior:
    def __init__(self, V, y, alpha):
        import cqfm_core as cc
        mu_g, sd_g = V.mean(0), V.std(0) + 1e-6
        self.mu = [(1 - alpha) * V[y == c].mean(0) + alpha * mu_g
                   for c in range(4)]
        self.sd = [(1 - alpha) * (V[y == c].std(0) + 1e-6) + alpha * sd_g
                   for c in range(4)]
        self.dim = V.shape[1]

    def sample(self, c, n):
        x = self.mu[c] + self.sd[c] * np.random.randn(n, self.dim)
        return x / np.linalg.norm(x, axis=-1, keepdims=True)


def mlp_acc(Vtr, ytr, Vte, yte, seed):
    from sklearn.neural_network import MLPClassifier
    clf = MLPClassifier(hidden_layer_sizes=(64,), alpha=1e-3, max_iter=800,
                        random_state=seed)
    return float(clf.fit(Vtr, ytr).score(Vte, yte))


def run_one(task):
    subject, seed, alpha = task
    path = f"{OUT}/s{subject}_seed{seed}_a{int(alpha*100)}.json"
    if os.path.exists(path):
        return path, "skip"
    try:
        import torch
        torch.set_num_threads(1)
        import cqfm_core as cc
        z = np.load(f"{DIR}/gen_s{subject}_n25_seed{seed}.npz")
        Vsub, ysub, Vte, yte = z["Vsub"].astype(np.float64), z["ysub"], \
            z["Vte"].astype(np.float64), z["yte"]
        np.random.seed(seed * 1000 + subject)
        prior = ShrunkPrior(Vsub, ysub, alpha)
        yg = np.repeat(np.arange(4), N_GEN)
        res = {"subject": subject, "seed": seed, "alpha": alpha}

        def ev(Vg, tag):
            Vg = cc.project_nonneg(Vg)
            res[tag] = {
                "c2st": cc.c2st(Vg, yg, Vte, yte, seed=seed),
                "psd": cc.psd_dist(Vg, yg, Vte, yte),
                "aug": mlp_acc(np.concatenate([Vsub, Vg]),
                               np.concatenate([ysub, yg]), Vte, yte, seed),
                "tstr": mlp_acc(Vg, yg, Vte, yte, seed)}

        Vp = np.concatenate([prior.sample(c, N_GEN) for c in range(4)])
        ev(Vp, "prior_only")

        t0 = time.time()
        model = cc.CQFM(nq=6, L=6, T=10, seed=seed)
        cc.train_cqfm(model, prior, Vsub, ysub, steps=STEPS)
        Vg, _ = model.generate(prior, N_GEN)
        ev(Vg, "cqfm")
        res["train_seconds"] = round(time.time() - t0, 1)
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
    ap.add_argument("--workers", type=int, default=14)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    tasks = [(s, sd, a) for s in range(1, 10) for sd in range(5) for a in ALPHAS]
    print(f"{len(tasks)} tasks", flush=True)
    from concurrent.futures import ProcessPoolExecutor, as_completed
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_one, t): t for t in tasks}
        for fut in as_completed(futs):
            path, status = fut.result()
            done += 1
            if done % 25 == 0 or status != "done":
                print(f"[{done}/{len(tasks)}] {status}", flush=True)
    print("all done", flush=True)
