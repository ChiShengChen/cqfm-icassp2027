"""Bracket analysis: does CQFM (306 params) beat tuned classical FM at
BOTH 198 and 332 parameters? Subject-level paired Wilcoxon (n=9)."""
import config
import json, glob
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

RES = str(config.RESULTS)

# CQFM at alpha=1
ps = [json.load(open(f)) for f in glob.glob(f"{RES}/prior_sens/*.json")]
cq = {(d["subject"], d["seed"]): d["cqfm"]["tstr"] for d in ps if d["alpha"] == 1.0}
cq_s = pd.DataFrame([{"s": k[0], "v": v} for k, v in cq.items()]).groupby("s")["v"].mean()
print(f"CQFM (306 params), alpha=1: TSTR = {np.mean(list(cq.values())):.4f}")

def best_budget(rows, metric):
    """rows: list of dicts with key/params/metric -> per-budget best-of-variants."""
    df = pd.DataFrame(rows)
    out = {}
    for p in sorted(df.params.unique()):
        sub = df[df.params == p]
        bk = sub.groupby("key")[metric].mean().idxmax()
        b = sub[sub.key == bk]
        out[p] = (b[metric].mean(), b, bk)
    return out

# 198-param run
rows = []
for fn in glob.glob(f"{RES}/cfm_h1/*.json"):
    d = json.load(open(fn))
    for k, v in d.items():
        if isinstance(v, dict) and k.startswith("a1"):
            rows.append({"subject": d["subject"], "seed": d["seed"], "key": k,
                         "params": v["params"], "tstr": v["tstr"]})
# 332..33k sweep
for fn in glob.glob(f"{RES}/cfm_sweep/*.json"):
    d = json.load(open(fn))
    for k, v in d.items():
        if isinstance(v, dict) and k.startswith("a1"):
            rows.append({"subject": d["subject"], "seed": d["seed"], "key": k,
                         "params": v["params"], "tstr": v["tstr"]})

best = best_budget(rows, "tstr")
print("\n=== tuned classical FM at alpha=1 (best of 4 settings per budget) ===")
for p, (m, b, bk) in best.items():
    bs = b.set_index(["subject", "seed"])["tstr"]
    pairs = pd.DataFrame([{"s": k[0], "d": cq[k] - bs[k]} for k in cq if k in bs.index])
    subj = pairs.groupby("s")["d"].mean()
    _, pv = wilcoxon(subj)
    flag = "CQFM wins" if subj.mean() > 0 else "classical wins"
    print(f"params={p:6d}: TSTR={m:.4f}  |  CQFM-classical={subj.mean():+.4f}, "
          f"{int((subj>0).sum())}/9 subjects, p={pv:.4f}  [{flag}]")

# alpha=0 (operating point) for the 198 budget
rows0 = []
for fn in glob.glob(f"{RES}/cfm_h1/*.json"):
    d = json.load(open(fn))
    for k, v in d.items():
        if isinstance(v, dict) and k.startswith("a0"):
            rows0.append({"subject": d["subject"], "seed": d["seed"], "key": k,
                          "params": v["params"], "aug": v["aug"]})
b0 = best_budget(rows0, "aug")
for p, (m, _, _) in b0.items():
    print(f"\nalpha=0 (N=25) cFM {p} params: aug acc = {m:.4f}   "
          f"(CQFM .411, prior-only .404, cFM-332 .405)")
