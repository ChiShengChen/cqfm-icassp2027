"""Tuned cFM (best sweep variants) across the FULL 180-config grid, to
correct Table 1 honestly: h2 lr1e-3 wd1e-3 and h128x128 lr5e-3 wd1e-3."""
import config
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_cfm_sweep import ShrunkPrior, train_cfm
DIR = str(config.RESULTS / "e2e3_v2")
OUT = str(config.RESULTS / "cfm_tuned")

def worker(fn):
    parts = fn[:-4].split("_")
    path = f"{OUT}/{parts[1]}_{parts[2]}_{parts[3]}.json"
    if os.path.exists(path):
        return "skip"
    try:
        import cqfm_core as cc
        from sklearn.neural_network import MLPClassifier
        z = np.load(f"{DIR}/{fn}")
        subject, n_shot, seed = int(parts[1][1:]), int(parts[2][1:]), int(parts[3][4:])
        rng = np.random.RandomState(seed * 1000 + subject)
        Vsub, ysub = z["Vsub"].astype(np.float64), z["ysub"]
        Vte, yte = z["Vte"].astype(np.float64), z["yte"]
        yg = np.repeat(np.arange(4), 200)
        prior = ShrunkPrior(Vsub, ysub, 0.0)
        res = {"subject": subject, "N": n_shot, "seed": seed}
        for tag, hidden, lr in [("cfm332t", (2,), 1e-3), ("cfm33kt", (128, 128), 5e-3)]:
            Vg, _ = train_cfm(Vsub, ysub, prior, hidden, lr, 1e-3, seed, rng)
            Vg = cc.project_nonneg(Vg)
            clf = MLPClassifier(hidden_layer_sizes=(64,), alpha=1e-3, max_iter=800,
                                random_state=seed)
            res[tag] = {"aug": float(clf.fit(np.concatenate([Vsub, Vg]),
                                             np.concatenate([ysub, yg])).score(Vte, yte)),
                        "c2st": cc.c2st(Vg, yg, Vte, yte, seed=seed),
                        "psd": cc.psd_dist(Vg, yg, Vte, yte)}
        with open(path, "w") as f:
            json.dump(res, f)
        return "done"
    except Exception:
        import traceback
        with open(path + ".err", "w") as f:
            f.write(traceback.format_exc())
        return "ERROR"

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    files = sorted(f for f in os.listdir(DIR) if f.startswith("gen_"))
    print(len(files), "configs", flush=True)
    from concurrent.futures import ProcessPoolExecutor, as_completed
    done = 0
    with ProcessPoolExecutor(max_workers=14) as ex:
        futs = [ex.submit(worker, f) for f in files]
        for fut in as_completed(futs):
            done += 1
            if done % 40 == 0:
                print(done, flush=True)
    print("all done", flush=True)
