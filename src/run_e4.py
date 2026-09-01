"""E4 — quality vs circuit depth (v2 encoding).

Grid: 9 subjects x N=25 x seeds {0,1,2} x L in {2,4,6,8},
methods cqfm_info / cqfm_haar / quddpm at each depth.
Shows whether the informative prior buys quality at shallow depth (C2).
"""
import config
import os, sys, json, time, argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_e2e3_v2 import run_config, merge_csv

OUT = str(config.RESULTS / "e4")
SUBJECTS = list(range(1, 10))
N_SHOT = 25
SEEDS = [0, 1, 2]
DEPTHS = [2, 4, 6, 8]


def worker(task):
    subject, seed, L = task
    path = f"{OUT}/s{subject}_L{L}_seed{seed}.json"
    if os.path.exists(path):
        return path, "skip"
    try:
        res = run_config(subject, N_SHOT, seed, quddpm_L=L, cqfm_L=L,
                         out_dir=OUT)
        res["L"] = L
        with open(path, "w") as f:
            json.dump(res, f, indent=1)
        return path, "done"
    except Exception:
        import traceback
        with open(path + ".err", "w") as f:
            f.write(traceback.format_exc())
        return path, "ERROR (see .err)"


def merge():
    import csv
    rows = []
    for fn in sorted(os.listdir(OUT)):
        if not fn.endswith(".json"):
            continue
        d = json.load(open(f"{OUT}/{fn}"))
        for m in ["cqfm_info", "cqfm_haar", "quddpm"]:
            if m in d:
                rows.append({"subject": d["subject"], "L": d["L"],
                             "seed": d["seed"], "method": m,
                             **{k: v for k, v in d[m].items()
                                if not isinstance(v, dict)}})
    path = str(config.RESULTS / "e4_all.csv")
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)
    print(f"merged {len(rows)} rows -> {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if args.merge:
        merge(); sys.exit(0)

    tasks = [(s, sd, L) for s in SUBJECTS for sd in SEEDS for L in DEPTHS]
    print(f"{len(tasks)} configs, {args.workers} workers", flush=True)
    from concurrent.futures import ProcessPoolExecutor, as_completed
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(worker, t): t for t in tasks}
        for fut in as_completed(futs):
            path, status = fut.result()
            done += 1
            print(f"[{done}/{len(tasks)}] {os.path.basename(path)}: {status}", flush=True)
    merge()
