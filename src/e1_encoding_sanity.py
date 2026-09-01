"""E1 — Encoding sanity check (go/no-go gate).

Question: does the frequency-domain amplitude-embedding bottleneck
(keep K rFFT coefficients, L2-normalize, store norm as side info)
preserve class separability on BCI IV-2a?

For each subject and each K:
  1. rFFT every trial per channel, keep K bins (two mask strategies),
     zero the rest, irFFT back -> reconstructed trials.
  2. NRMSE between raw and reconstructed trials.
  3. CSP+LDA accuracy: session T train / session E test,
     on raw vs reconstructed signals.

Output: results/e1_encoding_sanity.csv + console summary.
"""
import config
import numpy as np
import scipy.io as sio
from numpy.fft import rfft, irfft
import csv, os, warnings

warnings.filterwarnings("ignore")

DATA = str(config.DATA)
OUT = str(config.RESULTS)
os.makedirs(OUT, exist_ok=True)

FS = 250.0
KS = [16, 32, 64]
MASKS = ["lowpass", "topk"]  # first-K bins vs top-K by train-set mean magnitude


def load_subject(s):
    t = sio.loadmat(f"{DATA}/BCIC_S{s:02d}_T.mat")
    e = sio.loadmat(f"{DATA}/BCIC_S{s:02d}_E.mat")
    return (t["x_train"], t["y_train"].ravel().astype(int),
            e["x_test"], e["y_test"].ravel().astype(int))


def make_mask(Xtr, K, kind, n_freq):
    if kind == "lowpass":
        idx = np.arange(K)
    else:  # topk: bins with largest mean |rFFT| across train trials/channels
        mag = np.abs(rfft(Xtr, axis=-1)).mean(axis=(0, 1))
        idx = np.sort(np.argsort(mag)[::-1][:K])
    mask = np.zeros(n_freq, dtype=bool)
    mask[idx] = True
    return mask


def reconstruct(X, mask, n_time):
    F = rfft(X, axis=-1)
    F[..., ~mask] = 0
    return irfft(F, n=n_time, axis=-1)


def nrmse(X, Xr):
    return np.sqrt(((X - Xr) ** 2).mean()) / np.sqrt((X ** 2).mean())


def csp_lda_acc(Xtr, ytr, Xte, yte):
    from mne.decoding import CSP
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.pipeline import Pipeline
    clf = Pipeline([
        ("csp", CSP(n_components=8, reg="ledoit_wolf", log=True)),
        ("lda", LinearDiscriminantAnalysis()),
    ])
    clf.fit(Xtr.astype(np.float64), ytr)
    return clf.score(Xte.astype(np.float64), yte)


rows = []
for s in range(1, 10):
    Xtr, ytr, Xte, yte = load_subject(s)
    n_time = Xtr.shape[-1]
    n_freq = n_time // 2 + 1
    acc_raw = csp_lda_acc(Xtr, ytr, Xte, yte)
    rows.append(dict(subject=s, K=0, mask="raw", nrmse=0.0, acc=acc_raw))
    print(f"S{s:02d} raw: acc={acc_raw:.3f}")
    for K in KS:
        for kind in MASKS:
            mask = make_mask(Xtr, K, kind, n_freq)
            Xtr_r = reconstruct(Xtr, mask, n_time)
            Xte_r = reconstruct(Xte, mask, n_time)
            err = nrmse(np.concatenate([Xtr, Xte]), np.concatenate([Xtr_r, Xte_r]))
            acc = csp_lda_acc(Xtr_r, ytr, Xte_r, yte)
            rows.append(dict(subject=s, K=K, mask=kind, nrmse=err, acc=acc))
            print(f"S{s:02d} K={K:2d} {kind:8s}: NRMSE={err:.3f} acc={acc:.3f} (Δ={acc-acc_raw:+.3f})")

with open(f"{OUT}/e1_encoding_sanity.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader(); w.writerows(rows)

# summary
print("\n=== MEAN OVER 9 SUBJECTS ===")
raw_mean = np.mean([r["acc"] for r in rows if r["mask"] == "raw"])
print(f"raw acc: {raw_mean:.3f}")
for K in KS:
    for kind in MASKS:
        sel = [r for r in rows if r["K"] == K and r["mask"] == kind]
        a = np.mean([r["acc"] for r in sel]); e = np.mean([r["nrmse"] for r in sel])
        print(f"K={K:2d} {kind:8s}: NRMSE={e:.3f} acc={a:.3f} (Δ={a-raw_mean:+.3f})")
