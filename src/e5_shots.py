"""E5 — finite-shot readout and depolarizing-noise robustness.

The nonneg-amplitude encoding makes readout tomography trivial:
generated states have v_j >= 0, so computational-basis sampling gives
p_hat -> v_hat = sqrt(p_hat). We post-process the saved cqfm_info
states: v -> multinomial(S, v^2)/S -> sqrt -> renormalize, for
S in {256, 1024, 4096}; depolarizing channel approximated at readout as
p = (1-lam) v^2 + lam/64 for lam in {0.01, 0.05}.

Metrics: C2ST, PSD distance, MLP augmented accuracy. Uses N=25 configs
(the low-label operating point).
"""
import config
import os, json, numpy as np
from concurrent.futures import ProcessPoolExecutor

DIR = str(config.RESULTS / "e2e3_v2")
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

CONDS = [("inf", None, 0.0), ("4096", 4096, 0.0), ("1024", 1024, 0.0),
         ("256", 256, 0.0), ("dep01", 4096, 0.01), ("dep05", 4096, 0.05)]

def perturb(V, shots, lam, rng):
    P = V.astype(np.float64) ** 2
    P = (1 - lam) * P + lam / V.shape[1]
    if shots is None:
        Vh = np.sqrt(P)
    else:
        Vh = np.stack([np.sqrt(rng.multinomial(shots, p / p.sum()) / shots)
                       for p in P])
    return Vh / (np.linalg.norm(Vh, axis=-1, keepdims=True) + 1e-12)

def one(fn):
    import cqfm_core as cc
    from sklearn.neural_network import MLPClassifier
    z = np.load(f"{DIR}/{fn}")
    parts = fn[:-4].split("_")
    subject, seed = int(parts[1][1:]), int(parts[3][4:])
    rng = np.random.RandomState(seed * 100 + subject)
    Vsub, ysub, Vte, yte = z["Vsub"], z["ysub"], z["Vte"], z["yte"]
    Vg = z["cqfm_info"]
    yg = np.repeat(np.arange(4), 200)
    row = {"subject": subject, "seed": seed}
    for tag, shots, lam in CONDS:
        Vh = perturb(Vg, shots, lam, rng)
        clf = MLPClassifier(hidden_layer_sizes=(64,), alpha=1e-3,
                            max_iter=800, random_state=seed)
        aug = clf.fit(np.concatenate([Vsub, Vh]),
                      np.concatenate([ysub, yg])).score(Vte, yte)
        row[tag] = {"c2st": cc.c2st(Vh, yg, Vte, yte, seed=seed),
                    "psd": cc.psd_dist(Vh, yg, Vte, yte),
                    "aug": float(aug)}
    return row

if __name__ == "__main__":
    files = sorted(f for f in os.listdir(DIR)
                   if f.startswith("gen_") and "_n25_" in f)
    print(f"{len(files)} configs (N=25)")
    with ProcessPoolExecutor(max_workers=14) as ex:
        rows = list(ex.map(one, files))
    with open(str(config.RESULTS / "e5_shots.json"), "w") as f:
        json.dump(rows, f)
    for tag, _, _ in CONDS:
        c = np.mean([r[tag]["c2st"] for r in rows])
        p = np.mean([r[tag]["psd"] for r in rows])
        a = np.mean([r[tag]["aug"] for r in rows])
        print(f"{tag:6s} c2st={c:.3f} psd={p:.2f} aug_acc={a:.3f}")
