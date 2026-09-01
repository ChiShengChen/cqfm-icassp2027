"""E2/E3 full grid driver: 9 subjects x N in {10,25,50,72} x 5 seeds.

(The dataset has 72 trials/class in session T, so the planned N=100 tier
becomes N=72 = use-all.)

Methods per config:
  realonly      classifier on the N-shot real subset only
  prior_info    informative prior samples, no transport
  cqfm_info     CQFM with informative prior (main method)
  cqfm_haar     CQFM with Haar/noise prior (E3 ablation arm)
  quddpm        official QuDDPM (per-class, noise-initialized)

Metrics: MMD^2 vs held-out E session, TSTR (raw / magnitude features),
augmented-classification accuracy. CQFM runs also record an MMD
trajectory at checkpoints (E3 sample-efficiency curves).

One JSON per (subject, N, seed) in results/e2e3/ — resumable: existing
files are skipped. Merge to CSV afterwards with --merge.
"""
import config
import os, sys, json, time, argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

OUT = str(config.RESULTS / "e2e3")
SUBJECTS = list(range(1, 10))
NS = [10, 25, 50, 72]
SEEDS = [0, 1, 2, 3, 4]
K = 32
CH = 7
N_GEN = 200
CQFM_STEPS = 1500
CKPTS = (200, 500, 1000, 1500)
QUDDPM_EPOCHS = 400


def run_config(subject, n_shot, seed):
    import torch
    torch.set_num_threads(1)
    import cqfm_core as cc
    from quddpm_baseline import train_quddpm_generate

    np.random.seed(seed * 1000 + subject)
    Xtr, ytr, Xte, yte = cc.load_subject(subject)
    idx = cc.subsample_idx(ytr, n_shot, seed)
    Xsub, ysub = Xtr[idx], ytr[idx]

    mask = cc.make_mask(Xsub, CH, K)          # fit on subset only
    Vsub = cc.encode(Xsub, CH, mask)
    Vte = cc.encode(Xte, CH, mask)
    gamma = cc.gamma_median(Vte)

    res = {"subject": subject, "N": n_shot, "seed": seed}

    def add(method, Vg, yg, secs, extra=None):
        r = {"mmd2": cc.mmd2_mean(Vg, yg, Vte, yte, gamma) if len(Vg) else None,
             "tstr_acc": None, "tstr_mag": None,
             "aug_acc": cc.aug_acc(Vsub, ysub, Vg, yg, Vte, yte),
             "seconds": round(secs, 1)}
        if len(Vg):
            r["tstr_acc"], r["tstr_mag"] = cc.tstr_scores(Vg, yg, Vte, yte)
        if extra:
            r.update(extra)
        res[method] = r

    # real-only reference
    t0 = time.time()
    add("realonly", np.empty((0, 2 * K)), np.empty(0, int), time.time() - t0)

    # prior-only
    t0 = time.time()
    info_prior = cc.InformativePrior(Vsub, ysub)
    Vp = np.concatenate([info_prior.sample(c, N_GEN) for c in range(4)])
    yp = np.repeat(np.arange(4), N_GEN)
    add("prior_info", Vp, yp, time.time() - t0)

    # CQFM (both priors, identical budget)
    for mname, prior in [("cqfm_info", info_prior),
                         ("cqfm_haar", cc.HaarPrior(2 * K))]:
        t0 = time.time()
        model = cc.CQFM(nq=int(np.log2(2 * K)), L=6, T=10, seed=seed)
        eval_fn = lambda m: cc.mmd2_mean(*m.generate(prior, 100), Vte, yte, gamma)
        traj = cc.train_cqfm(model, prior, Vsub, ysub, steps=CQFM_STEPS,
                             ckpt_steps=CKPTS, eval_fn=eval_fn)
        Vg, yg = model.generate(prior, N_GEN)
        add(mname, Vg, yg, time.time() - t0, {"mmd_traj": traj})

    # official QuDDPM
    t0 = time.time()
    Vq, yq, imag_e = train_quddpm_generate(Vsub, ysub, N_GEN, T=10, L=6,
                                           epochs=QUDDPM_EPOCHS, seed=seed)
    add("quddpm", Vq, yq, time.time() - t0, {"imag_energy": imag_e})
    return res


def worker(task):
    subject, n_shot, seed = task
    path = f"{OUT}/s{subject}_n{n_shot}_seed{seed}.json"
    if os.path.exists(path):
        return path, "skip"
    try:
        res = run_config(subject, n_shot, seed)
        with open(path, "w") as f:
            json.dump(res, f, indent=1)
        return path, "done"
    except Exception as e:
        import traceback
        with open(path + ".err", "w") as f:
            f.write(traceback.format_exc())
        return path, f"ERROR {type(e).__name__}: {e}"


def merge_csv():
    import csv
    rows = []
    for fn in sorted(os.listdir(OUT)):
        if not fn.endswith(".json"):
            continue
        d = json.load(open(f"{OUT}/{fn}"))
        for m in ["realonly", "prior_info", "cqfm_info", "cqfm_haar", "quddpm"]:
            if m in d:
                rows.append({"subject": d["subject"], "N": d["N"],
                             "seed": d["seed"], "method": m,
                             **{k: v for k, v in d[m].items() if k != "mmd_traj"}})
    path = str(config.RESULTS / "e2e3_all.csv")
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)
    print(f"merged {len(rows)} rows -> {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="single config, verbose timing")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    if args.merge:
        merge_csv(); sys.exit(0)

    if args.smoke:
        t0 = time.time()
        res = run_config(1, 25, 0)
        for m in ["realonly", "prior_info", "cqfm_info", "cqfm_haar", "quddpm"]:
            print(m, json.dumps(res[m]))
        print(f"total {time.time() - t0:.0f}s"); sys.exit(0)

    tasks = [(s, n, sd) for s in SUBJECTS for n in NS for sd in SEEDS]
    print(f"{len(tasks)} configs, {args.workers} workers", flush=True)
    from concurrent.futures import ProcessPoolExecutor, as_completed
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(worker, t): t for t in tasks}
        for fut in as_completed(futs):
            path, status = fut.result()
            done += 1
            print(f"[{done}/{len(tasks)}] {os.path.basename(path)}: {status}", flush=True)
    merge_csv()
