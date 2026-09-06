"""Cross-subject (transferred) prior: the deployment case the alpha sweep
stands in for.

The alpha study degrades the prior with a synthetic shrinkage knob, which
the paper is careful to call a controlled probe rather than a deployment
scenario. This runs the real thing.

For target subject A with N=25 labelled trials:
  * fit A's encoder on A's N-shot subset only, exactly as the main grid does
  * take the OTHER eight subjects' session-T trials and push them through
    A's encoder (A's CSP filters, A's F-score bin masks), so they land in
    A's 64-dim feature space
  * fit the class-conditional Gaussian on those, giving a prior that is
    genuinely misspecified for A -- built from nobody's brain but A's own
    feature basis

then compare, all starting from that same transferred prior:
  prior_xs   the transferred prior alone, no transport
  cqfm_xs    CQFM (306 params) transporting it toward A's N-shot data
  cfm_xs     classical conditional FM, 332 params, same prior/OT/steps

and, as the reference point already in the paper, A's own N-shot prior:
  prior_self the alpha=0 informative prior
  cqfm_self  CQFM on it

Evaluation matches run_prior_sens.py: C2ST, LSD, augmented MLP accuracy and
TSTR against A's held-out session E.

Resumable: one JSON per (subject, seed), finished ones are skipped, so an
interrupted run continues by re-issuing the same command.

NOTE ON A SHARED MACHINE: default --workers is deliberately small and the
launcher is expected to nice(1) this. Do not raise it without checking the
load first; the box has no scheduler.
"""
import os, sys, json, time, argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
OUT = "/media/meow/Data_B/Quantum_data_aug/results/crosssubj"
N_SHOT, N_GEN, STEPS, T = 25, 200, 1500, 10
N_COMP, KBINS = 4, 16


class ClassGaussian:
    """Diagonal class-conditional Gaussian, sampled onto the unit sphere.

    sample() takes an optional rng so the same object works for both
    cqfm_core.train_cqfm (2-arg) and run_classical.train_cfm (3-arg).
    """
    def __init__(self, V, y, n_classes=4):
        self.mu = [V[y == c].mean(0) for c in range(n_classes)]
        self.sd = [V[y == c].std(0) + 1e-6 for c in range(n_classes)]
        self.dim = V.shape[1]

    def sample(self, c, n, rng=None):
        r = np.random if rng is None else rng
        x = self.mu[c] + self.sd[c] * r.randn(n, self.dim)
        return x / np.linalg.norm(x, axis=-1, keepdims=True)


def mlp_acc(Vtr, ytr, Vte, yte, seed):
    from sklearn.neural_network import MLPClassifier
    clf = MLPClassifier(hidden_layer_sizes=(64,), alpha=1e-3, max_iter=800,
                        random_state=seed)
    return float(clf.fit(Vtr, ytr).score(Vte, yte))


def run_one(task):
    subject, seed = task
    os.makedirs(OUT, exist_ok=True)   # so the error handler can always write
    path = f"{OUT}/s{subject}_seed{seed}.json"
    if os.path.exists(path):
        return path, "skip"
    try:
        import torch
        torch.set_num_threads(1)
        import cqfm_core as cc
        from run_classical import train_cfm

        np.random.seed(seed * 1000 + subject)
        rng = np.random.RandomState(seed * 1000 + subject)

        # --- target subject, exactly the main grid's protocol
        Xtr, ytr, Xte, yte = cc.load_subject(subject)
        idx = cc.subsample_idx(ytr, N_SHOT, seed)
        Xsub, ysub = Xtr[idx], ytr[idx]
        enc = cc.CSPMagEncoder(N_COMP, KBINS).fit(Xsub, ysub)
        Vsub, Vte = enc.encode(Xsub), enc.encode(Xte)

        # --- the other eight subjects, pushed through THIS subject's encoder
        Xo, yo = [], []
        for other in range(1, 10):
            if other == subject:
                continue
            Xb, yb, _, _ = cc.load_subject(other)
            Xo.append(Xb)
            yo.append(yb)
        Vo = enc.encode(np.concatenate(Xo))
        yo = np.concatenate(yo)

        prior_xs = ClassGaussian(Vo, yo)          # transferred, misspecified
        prior_self = ClassGaussian(Vsub, ysub)    # the paper's alpha=0 prior

        yg = np.repeat(np.arange(4), N_GEN)
        res = {"subject": subject, "seed": seed, "n_other_trials": len(yo)}

        def ev(Vg, tag, secs=None):
            Vg = cc.project_nonneg(Vg)
            res[tag] = {
                "c2st": cc.c2st(Vg, yg, Vte, yte, seed=seed),
                "psd": cc.psd_dist(Vg, yg, Vte, yte),
                "aug": mlp_acc(np.concatenate([Vsub, Vg]),
                               np.concatenate([ysub, yg]), Vte, yte, seed),
                "tstr": mlp_acc(Vg, yg, Vte, yte, seed)}
            if secs is not None:
                res[tag]["seconds"] = round(secs, 1)

        # how far the transferred prior sits from the subject's own
        res["prior_shift"] = float(np.mean([
            np.linalg.norm(prior_xs.mu[c] - prior_self.mu[c]) for c in range(4)]))

        ev(np.concatenate([prior_xs.sample(c, N_GEN) for c in range(4)]),
           "prior_xs")
        ev(np.concatenate([prior_self.sample(c, N_GEN) for c in range(4)]),
           "prior_self")

        t0 = time.time()
        m = cc.CQFM(nq=6, L=6, T=T, seed=seed)
        cc.train_cqfm(m, prior_xs, Vsub, ysub, steps=STEPS)
        Vg, _ = m.generate(prior_xs, N_GEN)
        ev(Vg, "cqfm_xs", time.time() - t0)

        t0 = time.time()
        Vc, npar = train_cfm(Vsub, ysub, prior_xs, (2,), seed, rng)
        res_par = npar
        ev(Vc, "cfm_xs", time.time() - t0)
        res["cfm_params"] = res_par

        t0 = time.time()
        m2 = cc.CQFM(nq=6, L=6, T=T, seed=seed)
        cc.train_cqfm(m2, prior_self, Vsub, ysub, steps=STEPS)
        Vg2, _ = m2.generate(prior_self, N_GEN)
        ev(Vg2, "cqfm_self", time.time() - t0)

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
    ap.add_argument("--workers", type=int, default=3,
                    help="keep small on a shared box; see module docstring")
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    tasks = [(s, sd) for s in range(1, 10) for sd in range(args.seeds)]
    todo = [t for t in tasks
            if not os.path.exists(f"{OUT}/s{t[0]}_seed{t[1]}.json")]
    print(f"{len(tasks)} tasks, {len(todo)} to run, {args.workers} workers",
          flush=True)
    from concurrent.futures import ProcessPoolExecutor, as_completed
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_one, t): t for t in todo}
        for fut in as_completed(futs):
            path, status = fut.result()
            done += 1
            print(f"[{done}/{len(todo)}] {status} {os.path.basename(path)}",
                  flush=True)
    print("all done", flush=True)
