"""Re-evaluate downstream augmentation with a nonlinear classifier (MLP),
using the generated vectors saved by run_e2e3_v2 (no retraining).

Hypothesis: a linear logreg cannot benefit from augmentation (synthetic
samples derive from the same N real trials); a small MLP that overfits
tiny N should. Also records TSTR under the MLP.
"""
import config
import os, json, numpy as np
from concurrent.futures import ProcessPoolExecutor

DIR = str(config.RESULTS / "e2e3_v2")
METHODS = ["prior_info", "cqfm_info", "cqfm_haar", "quddpm"]

def mlp_acc(Vtr, ytr, Vte, yte, seed):
    from sklearn.neural_network import MLPClassifier
    clf = MLPClassifier(hidden_layer_sizes=(64,), alpha=1e-3, max_iter=800,
                        random_state=seed)
    return float(clf.fit(Vtr, ytr).score(Vte, yte))

def one(fn):
    z = np.load(f"{DIR}/{fn}")
    parts = fn[:-4].split("_")  # gen_s{S}_n{N}_seed{X}
    subject, N, seed = int(parts[1][1:]), int(parts[2][1:]), int(parts[3][4:])
    Vsub, ysub, Vte, yte = z["Vsub"], z["ysub"], z["Vte"], z["yte"]
    yg = np.repeat(np.arange(4), 200)
    row = {"subject": subject, "N": N, "seed": seed,
           "realonly": mlp_acc(Vsub, ysub, Vte, yte, seed)}
    for m in METHODS:
        if m not in z:
            continue
        Vg = z[m]
        row[m] = mlp_acc(np.concatenate([Vsub, Vg]),
                         np.concatenate([ysub, yg]), Vte, yte, seed)
        row[m + "_tstr"] = mlp_acc(Vg, yg, Vte, yte, seed)
    return row

if __name__ == "__main__":
    files = sorted(f for f in os.listdir(DIR) if f.startswith("gen_") and f.endswith(".npz"))
    print(f"{len(files)} configs")
    with ProcessPoolExecutor(max_workers=14) as ex:
        rows = list(ex.map(one, files))
    with open(str(config.RESULTS / "mlp_reeval.json"), "w") as f:
        json.dump(rows, f)

    import pandas as pd
    from scipy.stats import wilcoxon
    df = pd.DataFrame(rows)
    print("\n=== MLP aug_acc (mean±std over 45 runs) ===")
    for m in ["realonly"] + METHODS:
        p = df.groupby("N")[m].agg(["mean", "std"])
        print(f'{m:11s} ' + " | ".join(f"{p.loc[n,'mean']:.3f}±{p.loc[n,'std']:.3f}"
                                       for n in [10, 25, 50, 72]))
    print("\n=== paired Wilcoxon (MLP aug_acc, 180 configs) ===")
    for a, b in [("cqfm_info", "realonly"), ("cqfm_info", "prior_info"),
                 ("cqfm_info", "quddpm"), ("prior_info", "realonly")]:
        d = (df[a] - df[b]).dropna()
        _, pv = wilcoxon(d)
        print(f"{a} vs {b}: {d.mean():+.4f}, win {(d>0).mean():.2f}, p={pv:.2e}")
    print("\n=== per-N: cqfm_info - realonly ===")
    for n in [10, 25, 50, 72]:
        d = df[df.N == n]["cqfm_info"] - df[df.N == n]["realonly"]
        _, pv = wilcoxon(d)
        print(f"N={n:2d}: {d.mean():+.4f} ± {d.std():.4f}, p={pv:.4f}")
