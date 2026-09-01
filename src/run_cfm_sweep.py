"""Classical cFM parameter sweep (the reviewers' converged request).

Budgets: MLP velocity-field widths spanning 332 -> 33k params.
Per budget: 4 hyperparameter variants (lr x weight decay), selection
IN FAVOR of the classical model (best mean metric per budget).
alpha=1: TSTR (class-structure recovery headline).
alpha=0: augmented accuracy (fixes the 'undertuned cFM-33k' question).

45 configs = 9 subjects x 5 seeds at N=25. JSON per config.
"""
import config
import os, sys, json, time, argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
DIR = str(config.RESULTS / "e2e3_v2")
OUT = str(config.RESULTS / "cfm_sweep")
N_GEN = 200
STEPS = 1500
BATCH = 128

BUDGETS = [(2,), (4,), (8,), (16,), (32,), (64,), (128, 128)]
VARIANTS = [(5e-3, 0.0), (1e-3, 0.0), (5e-3, 1e-3), (1e-3, 1e-3)]  # (lr, wd)


class ShrunkPrior:
    def __init__(self, V, y, alpha):
        mu_g, sd_g = V.mean(0), V.std(0) + 1e-6
        self.mu = [(1 - alpha) * V[y == c].mean(0) + alpha * mu_g for c in range(4)]
        self.sd = [(1 - alpha) * (V[y == c].std(0) + 1e-6) + alpha * sd_g for c in range(4)]
    def sample(self, c, n, rng):
        return self.mu[c] + self.sd[c] * rng.randn(n, len(self.mu[c]))


def train_cfm(V, y, prior, hidden, lr, wd, seed, rng):
    import torch
    from scipy.optimize import linear_sum_assignment
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    D = V.shape[1]
    dims = [D + 1 + 4] + list(hidden) + [D]
    layers = []
    for i in range(len(dims) - 1):
        layers.append(torch.nn.Linear(dims[i], dims[i + 1]))
        if i < len(dims) - 2:
            layers.append(torch.nn.Tanh())
    net = torch.nn.Sequential(*layers).double()
    n_par = sum(p.numel() for p in net.parameters())
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS)
    data_by_c = [V[y == c] for c in range(4)]
    per = BATCH // 4
    for step in range(STEPS):
        cs, x0s, x1s = [], [], []
        for c in range(4):
            a = prior.sample(c, per, rng)
            b = data_by_c[c][rng.randint(len(data_by_c[c]), size=per)]
            cost = ((a[:, None] - b[None]) ** 2).sum(-1)
            ri, cj = linear_sum_assignment(cost)
            cs.append(np.full(per, c)); x0s.append(a[ri]); x1s.append(b[cj])
        c_ = np.concatenate(cs); x0 = np.concatenate(x0s); x1 = np.concatenate(x1s)
        t = rng.rand(len(c_), 1)
        inp = torch.tensor(np.concatenate([(1 - t) * x0 + t * x1, t, np.eye(4)[c_]], -1))
        loss = ((net(inp) - torch.tensor(x1 - x0)) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    import torch as th
    outs = []
    with th.no_grad():
        for c in range(4):
            x = prior.sample(c, N_GEN, rng)
            oh = np.eye(4)[np.full(N_GEN, c)]
            for k in range(10):
                t = np.full((N_GEN, 1), k / 10)
                x = x + net(th.tensor(np.concatenate([x, t, oh], -1))).numpy() / 10
            outs.append(x)
    return np.concatenate(outs), n_par


def run_config(fn):
    import cqfm_core as cc
    from sklearn.neural_network import MLPClassifier
    z = np.load(f"{DIR}/{fn}")
    parts = fn[:-4].split("_")
    subject, seed = int(parts[1][1:]), int(parts[3][4:])
    rng = np.random.RandomState(seed * 1000 + subject)
    Vsub = z["Vsub"].astype(np.float64); ysub = z["ysub"]
    Vte = z["Vte"].astype(np.float64); yte = z["yte"]
    yg = np.repeat(np.arange(4), N_GEN)
    res = {"subject": subject, "seed": seed}
    priors = {0.0: ShrunkPrior(Vsub, ysub, 0.0), 1.0: ShrunkPrior(Vsub, ysub, 1.0)}
    for alpha in [0.0, 1.0]:
        for hidden in BUDGETS:
            for lr, wd in VARIANTS:
                Vg, npar = train_cfm(Vsub, ysub, priors[alpha], hidden, lr, wd, seed, rng)
                Vg = cc.project_nonneg(Vg)
                key = f"a{int(alpha)}_h{'x'.join(map(str,hidden))}_lr{lr}_wd{wd}"
                if alpha == 1.0:
                    clf = MLPClassifier(hidden_layer_sizes=(64,), alpha=1e-3,
                                        max_iter=800, random_state=seed)
                    res[key] = {"params": npar,
                                "tstr": float(clf.fit(Vg, yg).score(Vte, yte))}
                else:
                    clf = MLPClassifier(hidden_layer_sizes=(64,), alpha=1e-3,
                                        max_iter=800, random_state=seed)
                    res[key] = {"params": npar,
                                "aug": float(clf.fit(np.concatenate([Vsub, Vg]),
                                                     np.concatenate([ysub, yg]))
                                             .score(Vte, yte))}
    return res


def worker(fn):
    parts = fn[:-4].split("_")
    path = f"{OUT}/{parts[1]}_{parts[3]}.json"
    if os.path.exists(path):
        return path, "skip"
    try:
        res = run_config(fn)
        with open(path, "w") as f:
            json.dump(res, f)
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
    files = sorted(f for f in os.listdir(DIR) if f.startswith("gen_") and "_n25_" in f)
    print(f"{len(files)} configs x {len(BUDGETS)} budgets x {len(VARIANTS)} variants x 2 alphas", flush=True)
    from concurrent.futures import ProcessPoolExecutor, as_completed
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(worker, f): f for f in files}
        for fut in as_completed(futs):
            path, status = fut.result()
            done += 1
            print(f"[{done}/{len(files)}] {os.path.basename(path)}: {status}", flush=True)
    print("all done", flush=True)
