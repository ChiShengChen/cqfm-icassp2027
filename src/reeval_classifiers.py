"""Re-evaluate augmentation with alternative downstream classifiers
(ICASSP 2027 review 27E5, point 4), reusing the generated vectors saved by
run_e2e3_v2 -- no generator is retrained.

Classifiers: shrinkage LDA (the canonical CSP-feature classifier in BCI),
RBF-SVM and linear SVM (both standardized), standardized logistic
regression, and the paper's MLP for reference. Same N-shot real set,
same 800 synthetic samples, same held-out session E as the paper.

Needs the full results/e2e3_v2/gen_*.npz set (run run_e2e3_v2.py first;
only one npz ships with this repository).
Output: results/reeval_classifiers.json (one row per config).
"""
import config
import os, json, sys, numpy as np
from concurrent.futures import ProcessPoolExecutor

DIR = str(config.RESULTS / "e2e3_v2")
OUT = str(config.RESULTS / "reeval_classifiers.json")
METHODS = ["prior_info", "cqfm_info", "cqfm_haar", "quddpm"]


def make(name, seed):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.svm import SVC, LinearSVC
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    if name == "lda":
        return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    if name == "svm_rbf":
        return make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, gamma="scale"))
    if name == "svm_lin":
        return make_pipeline(StandardScaler(), LinearSVC(C=1.0, max_iter=20000))
    if name == "logreg_std":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=4000))
    if name == "mlp":
        return MLPClassifier(hidden_layer_sizes=(64,), alpha=1e-3, max_iter=800,
                             random_state=seed)
    raise ValueError(name)


CLFS = ["lda", "svm_rbf", "svm_lin", "logreg_std", "mlp"]


def one(fn):
    z = np.load(f"{DIR}/{fn}")
    parts = fn[:-4].split("_")  # gen_s{S}_n{N}_seed{X}
    subject, N, seed = int(parts[1][1:]), int(parts[2][1:]), int(parts[3][4:])
    Vsub, ysub, Vte, yte = z["Vsub"], z["ysub"], z["Vte"], z["yte"]
    yg = np.repeat(np.arange(4), 200)
    row = {"subject": subject, "N": N, "seed": seed}
    for c in CLFS:
        row[f"{c}:realonly"] = float(make(c, seed).fit(Vsub, ysub).score(Vte, yte))
        for m in METHODS:
            if m not in z.files:
                continue
            Vf = np.concatenate([Vsub, z[m]])
            yf = np.concatenate([ysub, yg])
            row[f"{c}:{m}"] = float(make(c, seed).fit(Vf, yf).score(Vte, yte))
    return row


if __name__ == "__main__":
    workers = int(os.environ.get("OMP_NUM_THREADS", "3"))
    os.environ["OMP_NUM_THREADS"] = "1"
    files = sorted(f for f in os.listdir(DIR)
                   if f.startswith("gen_") and f.endswith(".npz"))
    print(f"{len(files)} configs, {workers} workers", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, r in enumerate(ex.map(one, files), 1):
            rows.append(r)
            print(f"[{i}/{len(files)}]", flush=True)
    with open(OUT, "w") as f:
        json.dump(rows, f)

    import pandas as pd
    from scipy.stats import wilcoxon
    df = pd.DataFrame(rows)
    print("\n=== mean accuracy by classifier x method x N ===")
    for c in CLFS:
        print(f"\n-- {c}")
        for m in ["realonly"] + METHODS:
            col = f"{c}:{m}"
            p = df.groupby("N")[col].mean()
            print(f"  {m:11s} " + "  ".join(f"N={n}:{p.loc[n]:.3f}" for n in [10, 25, 50, 72])
                  + f"  avg={df[col].mean():.3f}")
    print("\n=== subject-level paired Wilcoxon (n=9, seed+N averaged) ===")
    subj = df.groupby("subject").mean(numeric_only=True)
    for c in CLFS:
        for a, b in [("cqfm_info", "realonly"), ("cqfm_info", "prior_info"),
                     ("cqfm_info", "quddpm"), ("prior_info", "realonly")]:
            d = subj[f"{c}:{a}"] - subj[f"{c}:{b}"]
            pv = wilcoxon(d).pvalue if (d != 0).any() else 1.0
            print(f"  {c:10s} {a} - {b}: {d.mean():+.4f}  "
                  f"wins {(d > 0).sum()}/9  p={pv:.3f}")
