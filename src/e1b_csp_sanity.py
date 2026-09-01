"""E1b — CSP-space encoding sanity check.

Generation space v2: project trials onto CSP spatial filters (fit on the
N-shot subset), encode each component's spectrum with a per-component
top-K mask. Question: which (n_comp, K) keeps discriminability under the
qubit budget?  Candidates:
  (2, 16) -> 64 dims, 6 qubits
  (4,  8) -> 64 dims, 6 qubits
  (4, 16) -> 128 dims, 7 qubits
Reference: untruncated CSP-space spectra, and the old C3 encoding.
"""
import numpy as np, warnings
warnings.filterwarnings("ignore")
import cqfm_core as cc
from sklearn.linear_model import LogisticRegression

N_SHOT, SEED = 25, 0

def fit_csp(X, y, n_comp):
    from mne.decoding import CSP
    csp = CSP(n_components=n_comp, reg="ledoit_wolf", log=None,
              transform_into="csp_space")
    csp.fit(X.astype(np.float64), y)
    return csp

def encode_csp(X, csp, masks, K):
    S = csp.transform(X.astype(np.float64))          # (trials, n_comp, time)
    per = []
    for j in range(S.shape[1]):
        F = np.fft.rfft(S[:, j, :], axis=-1)[:, masks[j]]
        per.append(np.concatenate([F.real, F.imag], axis=-1))
    V = np.concatenate(per, axis=-1)
    return V / np.linalg.norm(V, axis=-1, keepdims=True)

def comp_masks(X, csp, K):
    S = csp.transform(X.astype(np.float64))
    masks = []
    for j in range(S.shape[1]):
        mag = np.abs(np.fft.rfft(S[:, j, :], axis=-1)).mean(0)
        m = np.zeros(S.shape[-1] // 2 + 1, dtype=bool)
        m[np.sort(np.argsort(mag)[::-1][:K])] = True
        masks.append(m)
    return masks

def acc_of(Vtr, ytr, Vte, yte):
    f = lambda V: np.concatenate([V, cc.mag_feats(V)], axis=-1)
    return LogisticRegression(max_iter=2000).fit(f(Vtr), ytr).score(f(Vte), yte)

res = {}
for s in range(1, 10):
    Xtr, ytr, Xte, yte = cc.load_subject(s)
    idx = cc.subsample_idx(ytr, N_SHOT, SEED)
    Xs, ys = Xtr[idx], ytr[idx]
    for n_comp, K in [(2, 16), (4, 8), (4, 16)]:
        csp = fit_csp(Xs, ys, n_comp)
        masks = comp_masks(Xs, csp, K)
        a = acc_of(encode_csp(Xs, csp, masks, K), ys,
                   encode_csp(Xte, csp, masks, K), yte)
        res.setdefault((n_comp, K), []).append(a)
    # untruncated CSP reference (all bins)
    csp = fit_csp(Xs, ys, 4)
    full = [np.ones(Xs.shape[-1] // 2 + 1, dtype=bool)] * 4
    a = acc_of(encode_csp(Xs, csp, full, None), ys,
               encode_csp(Xte, csp, full, None), yte)
    res.setdefault(("full4", "all"), []).append(a)
    # old C3 encoding reference
    m = cc.make_mask(Xs, 7, 32)
    a = acc_of(cc.encode(Xs, 7, m), ys, cc.encode(Xte, 7, m), yte)
    res.setdefault(("C3", 32), []).append(a)

print(f"N={N_SHOT}/class, seed {SEED}, mean over 9 subjects:")
for k, v in res.items():
    print(f"{str(k):14s} acc={np.mean(v):.3f} ± {np.std(v):.3f}")
