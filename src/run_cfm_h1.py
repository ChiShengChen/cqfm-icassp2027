"""Bracket CQFM's 306 parameters from BELOW.

Reviewer point: cFM hidden=(2,) has 332 params, not 306 — integer MLP
widths cannot hit 306 exactly. hidden=(1,) gives 198 params, so 306 is
bracketed by 198 and 332. If CQFM beats tuned classical FM at BOTH
budgets, the per-parameter claim no longer depends on "matched size".

Same protocol as run_cfm_sweep.py: 45 configs (9 subjects x 5 seeds at
N=25), best of four hyperparameter settings, selected in the classical
model's favor. Both alphas.
"""
import config
import os, sys, json, argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_cfm_sweep import ShrunkPrior, train_cfm, VARIANTS, N_GEN

DIR = str(config.RESULTS / "e2e3_v2")
OUT = str(config.RESULTS / "cfm_h1")
HIDDEN = (1,)


def run_config(fn):
    import cqfm_core as cc
    from sklearn.neural_network import MLPClassifier
    z = np.load(f"{DIR}/{fn}")
    parts = fn[:-4].split("_")
    subject, seed = int(parts[1][1:]), int(parts[3][4:])
    rng = np.random.RandomState(seed * 1000 + subject)
    Vsub, ysub = z["Vsub"].astype(np.float64), z["ysub"]
    Vte, yte = z["Vte"].astype(np.float64), z["yte"]
    yg = np.repeat(np.arange(4), N_GEN)
    res = {"subject": subject, "seed": seed}
    priors = {0.0: ShrunkPrior(Vsub, ysub, 0.0), 1.0: ShrunkPrior(Vsub, ysub, 1.0)}
    for alpha in [0.0, 1.0]:
        for lr, wd in VARIANTS:
            Vg, npar = train_cfm(Vsub, ysub, priors[alpha], HIDDEN, lr, wd, seed, rng)
            Vg = cc.project_nonneg(Vg)
            key = f"a{int(alpha)}_h1_lr{lr}_wd{wd}"
            clf = MLPClassifier(hidden_layer_sizes=(64,), alpha=1e-3,
                                max_iter=800, random_state=seed)
            if alpha == 1.0:
                res[key] = {"params": npar,
                            "tstr": float(clf.fit(Vg, yg).score(Vte, yte))}
            else:
                res[key] = {"params": npar,
                            "aug": float(clf.fit(np.concatenate([Vsub, Vg]),
                                                 np.concatenate([ysub, yg]))
                                         .score(Vte, yte))}
    return res


def worker(fn):
    parts = fn[:-4].split("_")
    path = f"{OUT}/{parts[1]}_{parts[3]}.json"
    if os.path.exists(path):
        return "skip"
    try:
        with open(path, "w") as f:
            json.dump(run_config(fn), f)
        return "done"
    except Exception:
        import traceback
        os.remove(path) if os.path.exists(path) else None
        with open(path + ".err", "w") as f:
            f.write(traceback.format_exc())
        return "ERROR"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=14)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    files = sorted(f for f in os.listdir(DIR)
                   if f.startswith("gen_") and "_n25_" in f)
    print(f"{len(files)} configs x {len(VARIANTS)} variants x 2 alphas", flush=True)
    from concurrent.futures import ProcessPoolExecutor, as_completed
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(worker, f) for f in files]
        for fut in as_completed(futs):
            r = fut.result(); done += 1
            if done % 15 == 0 or r != "done":
                print(f"[{done}/{len(files)}] {r}", flush=True)
    print("all done", flush=True)
