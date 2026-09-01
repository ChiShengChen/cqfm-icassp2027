"""Decisive experiment: classical conditional generators in the same 64-dim
space, same splits (saved npz), same metrics — the baseline all three
simulated reviewers demanded.

Models:
  cgauss   class-conditional Gaussian, Ledoit-Wolf full covariance
  cvae     small conditional VAE (one-hot class conditioning)
  cfm306   classical conditional flow matching, MLP velocity field
           parameter-matched to CQFM (~306 params), OT-paired, Euler-10
  cfm33k   same but unrestricted MLP (2x128 hidden)

Grid: all 180 (subject, N, seed) configs.
Alpha arm (N=25 only): cfm306/cfm33k started from the SAME class-agnostic
(alpha=1) prior CQFM was tested on — conditioning lives in the model.

Outputs one JSON per config in results/classical/.
"""
import config
import os, sys, json, time, argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
DIR = str(config.RESULTS / "e2e3_v2")
OUT = str(config.RESULTS / "classical")
N_GEN = 200
STEPS = 1500
BATCH = 128


def sample_gauss_lw(V, y, n_per_class, rng):
    from sklearn.covariance import LedoitWolf
    outs = []
    for c in range(4):
        Vc = V[y == c]
        lw = LedoitWolf().fit(Vc)
        outs.append(rng.multivariate_normal(Vc.mean(0), lw.covariance_, n_per_class))
    return np.concatenate(outs)


class ShrunkPrior:
    def __init__(self, V, y, alpha):
        mu_g, sd_g = V.mean(0), V.std(0) + 1e-6
        self.mu = [(1 - alpha) * V[y == c].mean(0) + alpha * mu_g for c in range(4)]
        self.sd = [(1 - alpha) * (V[y == c].std(0) + 1e-6) + alpha * sd_g for c in range(4)]
    def sample(self, c, n, rng):
        return self.mu[c] + self.sd[c] * rng.randn(n, len(self.mu[c]))


def train_cfm(V, y, prior, hidden, seed, rng):
    """Conditional FM: v(x,t,onehot(c)) MLP; OT pairing; Euler-10 sampling."""
    import torch
    from scipy.optimize import linear_sum_assignment
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    D = V.shape[1]
    layers = []
    dims = [D + 1 + 4] + list(hidden) + [D]
    for i in range(len(dims) - 1):
        layers.append(torch.nn.Linear(dims[i], dims[i + 1]))
        if i < len(dims) - 2:
            layers.append(torch.nn.Tanh())
    net = torch.nn.Sequential(*layers).double()
    n_par = sum(p.numel() for p in net.parameters())
    opt = torch.optim.Adam(net.parameters(), lr=5e-3)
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
        xt = (1 - t) * x0 + t * x1
        oh = np.eye(4)[c_]
        inp = torch.tensor(np.concatenate([xt, t, oh], -1))
        tgt = torch.tensor(x1 - x0)
        loss = ((net(inp) - tgt) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    # sampling
    import torch as th
    outs = []
    with th.no_grad():
        for c in range(4):
            x = prior.sample(c, N_GEN, rng)
            oh = np.eye(4)[np.full(N_GEN, c)]
            for k in range(10):
                t = np.full((N_GEN, 1), k / 10)
                inp = th.tensor(np.concatenate([x, t, oh], -1))
                x = x + net(inp).numpy() / 10
            outs.append(x)
    return np.concatenate(outs), n_par


def train_cvae(V, y, seed, rng):
    import torch
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    D, Z = V.shape[1], 8
    enc = torch.nn.Sequential(torch.nn.Linear(D + 4, 32), torch.nn.Tanh(),
                              torch.nn.Linear(32, 2 * Z)).double()
    dec = torch.nn.Sequential(torch.nn.Linear(Z + 4, 32), torch.nn.Tanh(),
                              torch.nn.Linear(32, D)).double()
    opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=2e-3)
    X = torch.tensor(V); OH = torch.tensor(np.eye(4)[y])
    for step in range(2000):
        h = enc(torch.cat([X, OH], -1))
        mu, logv = h[:, :Z], h[:, Z:]
        z = mu + torch.exp(0.5 * logv) * torch.randn_like(mu)
        rec = dec(torch.cat([z, OH], -1))
        loss = ((rec - X) ** 2).mean() + 1e-3 * (
            -0.5 * (1 + logv - mu ** 2 - logv.exp()).mean())
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        outs = []
        for c in range(4):
            z = torch.randn(N_GEN, Z, dtype=torch.float64)
            oh = torch.tensor(np.eye(4)[np.full(N_GEN, c)])
            outs.append(dec(torch.cat([z, oh], -1)).numpy())
    return np.concatenate(outs)


def run_config(fn):
    import cqfm_core as cc
    from sklearn.neural_network import MLPClassifier
    z = np.load(f"{DIR}/{fn}")
    parts = fn[:-4].split("_")
    subject, n_shot, seed = int(parts[1][1:]), int(parts[2][1:]), int(parts[3][4:])
    rng = np.random.RandomState(seed * 1000 + subject)
    Vsub = z["Vsub"].astype(np.float64); ysub = z["ysub"]
    Vte = z["Vte"].astype(np.float64); yte = z["yte"]
    gamma = cc.gamma_median(Vte)
    yg = np.repeat(np.arange(4), N_GEN)
    res = {"subject": subject, "N": n_shot, "seed": seed}

    def ev(Vg, tag, extra=None):
        Vg = cc.project_nonneg(Vg)
        clf = MLPClassifier(hidden_layer_sizes=(64,), alpha=1e-3, max_iter=800,
                            random_state=seed)
        aug = float(clf.fit(np.concatenate([Vsub, Vg]),
                            np.concatenate([ysub, yg])).score(Vte, yte))
        clf2 = MLPClassifier(hidden_layer_sizes=(64,), alpha=1e-3, max_iter=800,
                             random_state=seed)
        r = {"aug": aug,
             "tstr": float(clf2.fit(Vg, yg).score(Vte, yte)),
             "c2st": cc.c2st(Vg, yg, Vte, yte, seed=seed),
             "psd": cc.psd_dist(Vg, yg, Vte, yte),
             "mmd2": cc.mmd2_mean(Vg, yg, Vte, yte, gamma)}
        if extra:
            r.update(extra)
        res[tag] = r

    prior0 = ShrunkPrior(Vsub, ysub, 0.0)
    t0 = time.time()
    ev(sample_gauss_lw(Vsub, ysub, N_GEN, rng), "cgauss")
    ev(train_cvae(Vsub, ysub, seed, rng), "cvae")
    Vg, npar = train_cfm(Vsub, ysub, prior0, (2,), seed, rng)
    ev(Vg, "cfm306", {"params": npar})
    Vg, npar = train_cfm(Vsub, ysub, prior0, (128, 128), seed, rng)
    ev(Vg, "cfm33k", {"params": npar})

    if n_shot == 25:  # alpha=1 arm: conditioning must rescue a class-agnostic prior
        prior1 = ShrunkPrior(Vsub, ysub, 1.0)
        Vg, _ = train_cfm(Vsub, ysub, prior1, (2,), seed, rng)
        ev(Vg, "cfm306_a1")
        Vg, _ = train_cfm(Vsub, ysub, prior1, (128, 128), seed, rng)
        ev(Vg, "cfm33k_a1")
    res["seconds"] = round(time.time() - t0, 1)
    return res


def worker(fn):
    parts = fn[:-4].split("_")
    path = f"{OUT}/{parts[1]}_{parts[2]}_{parts[3]}.json"
    if os.path.exists(path):
        return path, "skip"
    try:
        res = run_config(fn)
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
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    files = sorted(f for f in os.listdir(DIR) if f.startswith("gen_"))
    if args.smoke:
        t0 = time.time()
        r = run_config("gen_s1_n25_seed0.npz")
        for k, v in r.items():
            print(k, v)
        print(f"total {time.time()-t0:.0f}s"); sys.exit(0)
    print(f"{len(files)} configs", flush=True)
    from concurrent.futures import ProcessPoolExecutor, as_completed
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(worker, f): f for f in files}
        for fut in as_completed(futs):
            path, status = fut.result()
            done += 1
            if done % 20 == 0 or status != "done":
                print(f"[{done}/{len(files)}] {status}", flush=True)
    print("all done", flush=True)
