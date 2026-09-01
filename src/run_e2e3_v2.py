"""E2/E3 grid v2 — CSP magnitude-spectrum encoding + sharper metrics.

Changes vs v1:
  encoding   CSPMagEncoder(4 comps x 16 F-score bins) -> 64-d nonneg,
             6 qubits (E1b: downstream 0.389 vs 0.282 for old C3 space)
  metrics    + C2ST (0.5 = indistinguishable), + PSD log-spectral dist;
             mmd2 kept for continuity but not headline
  outputs    generated vectors saved per config (results/e2e3_v2/*.npz)
"""
import config
import os, sys, json, time, argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

OUT = str(config.RESULTS / "e2e3_v2")
SUBJECTS = list(range(1, 10))
NS = [10, 25, 50, 72]
SEEDS = [0, 1, 2, 3, 4]
N_COMP, KBINS = 4, 16
N_GEN = 200
CQFM_STEPS = 1500
CKPTS = (200, 500, 1000, 1500)
QUDDPM_EPOCHS = 400


def run_config(subject, n_shot, seed, quddpm_L=6, cqfm_L=6, out_dir=OUT,
               with_quddpm=True):
    import torch
    torch.set_num_threads(1)
    import cqfm_core as cc
    from quddpm_baseline import train_quddpm_generate

    np.random.seed(seed * 1000 + subject)
    Xtr, ytr, Xte, yte = cc.load_subject(subject)
    idx = cc.subsample_idx(ytr, n_shot, seed)
    Xsub, ysub = Xtr[idx], ytr[idx]

    enc = cc.CSPMagEncoder(N_COMP, KBINS).fit(Xsub, ysub)   # subset only
    Vsub, Vte = enc.encode(Xsub), enc.encode(Xte)
    gamma = cc.gamma_median(Vte)

    res = {"subject": subject, "N": n_shot, "seed": seed,
           "cqfm_L": cqfm_L, "quddpm_L": quddpm_L}
    gen_store = {}

    def add(method, Vg, yg, secs, extra=None):
        r = {"aug_acc": None, "seconds": round(secs, 1)}
        if len(Vg):
            Vg = cc.project_nonneg(Vg)
            gen_store[method] = Vg.astype(np.float32)
            r["tstr_acc"] = cc.clf_acc_v2(Vg, yg, Vte, yte)
            r["c2st"] = cc.c2st(Vg, yg, Vte, yte, seed=seed)
            r["psd_dist"] = cc.psd_dist(Vg, yg, Vte, yte)
            r["mmd2"] = cc.mmd2_mean(Vg, yg, Vte, yte, gamma)
            Vf = np.concatenate([Vsub, Vg]); yf = np.concatenate([ysub, yg])
        else:
            Vf, yf = Vsub, ysub
        r["aug_acc"] = cc.clf_acc_v2(Vf, yf, Vte, yte)
        if extra:
            r.update(extra)
        res[method] = r

    t0 = time.time()
    add("realonly", np.empty((0, N_COMP * KBINS)), np.empty(0, int), time.time() - t0)

    t0 = time.time()
    info_prior = cc.InformativePrior(Vsub, ysub)
    Vp = np.concatenate([info_prior.sample(c, N_GEN) for c in range(4)])
    yp = np.repeat(np.arange(4), N_GEN)
    add("prior_info", Vp, yp, time.time() - t0)

    for mname, prior in [("cqfm_info", info_prior),
                         ("cqfm_haar", cc.HaarPrior(N_COMP * KBINS))]:
        t0 = time.time()
        model = cc.CQFM(nq=int(np.log2(N_COMP * KBINS)), L=cqfm_L, T=10, seed=seed)
        eval_fn = lambda m: cc.c2st(cc.project_nonneg(m.generate(prior, 100)[0]),
                                    np.repeat(np.arange(4), 100), Vte, yte, seed=seed)
        traj = cc.train_cqfm(model, prior, Vsub, ysub, steps=CQFM_STEPS,
                             ckpt_steps=CKPTS, eval_fn=eval_fn)
        Vg, yg = model.generate(prior, N_GEN)
        add(mname, Vg, yg, time.time() - t0, {"c2st_traj": traj})

    if with_quddpm:
        t0 = time.time()
        Vq, yq, imag_e = train_quddpm_generate(Vsub, ysub, N_GEN, T=10, L=quddpm_L,
                                               epochs=QUDDPM_EPOCHS, seed=seed)
        add("quddpm", Vq, yq, time.time() - t0, {"imag_energy": imag_e})

    np.savez_compressed(
        f"{out_dir}/gen_s{subject}_n{n_shot}_seed{seed}.npz",
        Vte=Vte.astype(np.float32), yte=yte, Vsub=Vsub.astype(np.float32),
        ysub=ysub, **gen_store)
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
    except Exception:
        import traceback
        with open(path + ".err", "w") as f:
            f.write(traceback.format_exc())
        return path, "ERROR (see .err)"


def merge_csv(out_dir=OUT, csv_path=None):
    import csv
    csv_path = csv_path or str(config.RESULTS / "e2e3_v2_all.csv")
    rows = []
    for fn in sorted(os.listdir(out_dir)):
        if not fn.endswith(".json"):
            continue
        d = json.load(open(f"{out_dir}/{fn}"))
        for m in ["realonly", "prior_info", "cqfm_info", "cqfm_haar", "quddpm"]:
            if m in d:
                rows.append({"subject": d["subject"], "N": d["N"], "seed": d["seed"],
                             "method": m,
                             **{k: v for k, v in d[m].items()
                                if not isinstance(v, dict)}})
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)
    print(f"merged {len(rows)} rows -> {csv_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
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
