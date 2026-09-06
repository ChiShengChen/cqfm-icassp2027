"""Class geometry behind the C2ST/TSTR split in the cross-subject study.

Classical FM wins C2ST and LSD there while losing TSTR and augmented
accuracy. This measures why: how far apart each method puts the four class
means, scaled by within-class spread. Run over ALL nine subjects -- the
single-subject numbers differ enough that reporting one would misstate the
group (S9's prior displacement is 1.94x the between-class distance against
a group mean of 1.32x).

Seed 0 only; that is enough for a geometry statistic and keeps the job
small on a shared machine.
"""
import os, sys, json, argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
OUT = "/media/meow/Data_B/Quantum_data_aug/results/crosssubj_geom"
N_SHOT, N_GEN, STEPS, T, N_COMP, KBINS = 25, 200, 1500, 10, 4, 16


def sep_ratio(V, y):
    """Mean pairwise class-mean distance / mean within-class spread."""
    m = [V[y == c].mean(0) for c in range(4)]
    sep = np.mean([np.linalg.norm(m[i] - m[j])
                   for i in range(4) for j in range(i + 1, 4)])
    within = np.mean([V[y == c].std(0).mean() for c in range(4)])
    return float(sep), float(within), float(sep / within)


def run_one(subject, seed=0):
    os.makedirs(OUT, exist_ok=True)
    path = f"{OUT}/s{subject}.json"
    if os.path.exists(path):
        return path, "skip"
    try:
        import torch
        torch.set_num_threads(1)
        import cqfm_core as cc
        from run_crosssubj import ClassGaussian
        from run_classical import train_cfm

        np.random.seed(seed * 1000 + subject)
        rng = np.random.RandomState(seed * 1000 + subject)
        Xtr, ytr, Xte, yte = cc.load_subject(subject)
        idx = cc.subsample_idx(ytr, N_SHOT, seed)
        Xsub, ysub = Xtr[idx], ytr[idx]
        enc = cc.CSPMagEncoder(N_COMP, KBINS).fit(Xsub, ysub)
        Vsub, Vte = enc.encode(Xsub), enc.encode(Xte)

        Xo, yo = [], []
        for o in range(1, 10):
            if o == subject:
                continue
            Xb, yb, _, _ = cc.load_subject(o)
            Xo.append(Xb); yo.append(yb)
        Vo = enc.encode(np.concatenate(Xo)); yo = np.concatenate(yo)
        prior = ClassGaussian(Vo, yo)
        yg = np.repeat(np.arange(4), N_GEN)

        m = cc.CQFM(nq=6, L=6, T=T, seed=seed)
        cc.train_cqfm(m, prior, Vsub, ysub, steps=STEPS)
        Vq = cc.project_nonneg(m.generate(prior, N_GEN)[0])
        Vc = cc.project_nonneg(train_cfm(Vsub, ysub, prior, (2,), seed, rng)[0])
        Vp = cc.project_nonneg(
            np.concatenate([prior.sample(c, N_GEN) for c in range(4)]))

        res = {"subject": subject}
        for nm, V, y in [("real", Vte, yte), ("prior_xs", Vp, yg),
                         ("cfm_xs", Vc, yg), ("cqfm_xs", Vq, yg)]:
            s_, w_, r_ = sep_ratio(V, y)
            res[nm] = {"sep": s_, "within": w_, "ratio": r_}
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
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    todo = [s for s in range(1, 10) if not os.path.exists(f"{OUT}/s{s}.json")]
    print(f"{len(todo)} subjects to run, {args.workers} workers", flush=True)
    from concurrent.futures import ProcessPoolExecutor, as_completed
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for fut in as_completed({ex.submit(run_one, s): s for s in todo}):
            print(fut.result(), flush=True)
    print("all done", flush=True)
