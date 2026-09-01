"""Core library for the CQFM experiments (refactor of cqfm_mvp2 v3).

Everything is parameterized; no module-level experiment state.
Low-label protocol: the spectral mask, priors, generative models and
classifiers are fit ONLY on the N-shot labeled subset (no leakage).
"""
import config
import numpy as np
import scipy.io as sio
import torch
import pennylane as qml

DATA = str(config.DATA)
N_CLASSES = 4
EPS = 1e-12

# ---------------- data ----------------

def load_subject(subject):
    t = sio.loadmat(f"{DATA}/BCIC_S{subject:02d}_T.mat")
    e = sio.loadmat(f"{DATA}/BCIC_S{subject:02d}_E.mat")
    return (t["x_train"], t["y_train"].ravel().astype(int),
            e["x_test"], e["y_test"].ravel().astype(int))

def make_mask(X, ch, K):
    """Top-K rFFT bins by mean magnitude over the given trials (subset only)."""
    n_time = X.shape[-1]
    mag = np.abs(np.fft.rfft(X[:, ch, :], axis=-1)).mean(axis=0)
    mask = np.zeros(n_time // 2 + 1, dtype=bool)
    mask[np.sort(np.argsort(mag)[::-1][:K])] = True
    return mask

def encode(X, ch, mask):
    F = np.fft.rfft(X[:, ch, :], axis=-1)[:, mask]
    V = np.concatenate([F.real, F.imag], axis=-1)
    return V / np.linalg.norm(V, axis=-1, keepdims=True)

def subsample_idx(y, n_per_class, seed):
    rng = np.random.RandomState(seed)
    return np.concatenate([
        rng.choice(np.where(y == c)[0], n_per_class, replace=False)
        for c in range(N_CLASSES)])

# ---------------- priors ----------------

class InformativePrior:
    def __init__(self, V, y):
        self.mu = [V[y == c].mean(0) for c in range(N_CLASSES)]
        self.sd = [V[y == c].std(0) + 1e-6 for c in range(N_CLASSES)]
        self.dim = V.shape[1]
    def sample(self, c, n):
        x = self.mu[c] + self.sd[c] * np.random.randn(n, self.dim)
        return x / np.linalg.norm(x, axis=-1, keepdims=True)

class HaarPrior:
    def __init__(self, dim):
        self.dim = dim
    def sample(self, c, n):
        x = np.random.randn(n, self.dim)
        return x / np.linalg.norm(x, axis=-1, keepdims=True)

# ---------------- model ----------------

def _make_block(nw, L):
    dev = qml.device("default.qubit", wires=nw)
    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def block(state, angles, ent):
        qml.StatePrep(state, wires=range(nw))
        for l in range(L):
            for q in range(nw):
                qml.RY(angles[:, l, q], wires=q)
            for q in range(nw):
                qml.CRY(ent[:, l, q], wires=[q, (q + 1) % nw])
        return qml.state()
    return block

def _apply_ry_system(state, thetas, nq):
    B = state.shape[0]
    for j in range(nq):
        s = state.reshape(B, 2 ** j, 2, 2 ** (nq - 1 - j))
        c, sn = torch.cos(thetas[j] / 2), torch.sin(thetas[j] / 2)
        s0 = c * s[:, :, 0] - sn * s[:, :, 1]
        s1 = sn * s[:, :, 0] + c * s[:, :, 1]
        state = torch.stack([s0, s1], dim=2).reshape(B, 2 ** nq)
    return state

class CQFM:
    """Conditional quantum flow matching: RY+CRY real-amplitude circuit
    over system + 1 ancilla; ancilla measurement makes the per-step
    channel dissipative (branch-averaged fidelity loss keeps it
    differentiable); minibatch OT pairing straightens the interpolants."""

    def __init__(self, nq=6, L=6, T=10, seed=0):
        torch.manual_seed(seed)
        self.nq, self.nw, self.L, self.T = nq, nq + 1, L, T
        self.block = _make_block(self.nw, L)
        g = lambda *s: torch.nn.Parameter(0.05 * torch.randn(*s, dtype=torch.float64))
        self.theta, self.w_t = g(L, self.nw), g(L, self.nw)
        self.emb, self.theta_ent = g(N_CLASSES, L, self.nw), g(L, self.nw)
        self.theta_cond = g(2, nq)
        self.params = [self.theta, self.w_t, self.emb, self.theta_ent, self.theta_cond]

    def branches(self, state_sys, t, c):
        B = state_sys.shape[0]
        full = torch.cat([state_sys, torch.zeros_like(state_sys)], dim=-1)
        ang = self.theta[None] + self.w_t[None] * t[:, None, None] + self.emb[c]
        ent = self.theta_ent[None].expand(B, -1, -1)
        out = self.block(full, ang, ent).real
        br = out.reshape(B, 2, 2 ** self.nq)
        p = (br ** 2).sum(-1)
        brn = br / torch.sqrt(p + EPS)[:, :, None]
        cor = torch.stack([_apply_ry_system(brn[:, r], self.theta_cond[r], self.nq)
                           for r in range(2)], dim=1)
        return cor, p

    def loss_step(self, xin, xtg, t, c):
        br, p = self.branches(xin, t, c)
        fid = (br * xtg[:, None, :]).sum(-1) ** 2
        return (p * (1 - fid)).sum(-1).mean()

    def generate(self, prior, n_per_class):
        outs, labels = [], []
        with torch.no_grad():
            for c in range(N_CLASSES):
                x = torch.tensor(prior.sample(c, n_per_class))
                cc = torch.full((n_per_class,), c, dtype=torch.long)
                for k in range(self.T):
                    tt = torch.full((n_per_class,), k / self.T, dtype=torch.float64)
                    br, p = self.branches(x, tt, cc)
                    r = torch.bernoulli(p[:, 1].clamp(0, 1)).long()
                    x = br[torch.arange(n_per_class), r]
                    x = x / x.norm(dim=-1, keepdim=True)
                outs.append(x.numpy()); labels.append(np.full(n_per_class, c))
        return np.concatenate(outs), np.concatenate(labels)

def ot_pairs(prior, data_by_class, per_class):
    from scipy.optimize import linear_sum_assignment
    cs, x0s, x1s = [], [], []
    for ci in range(N_CLASSES):
        a = prior.sample(ci, per_class)
        pool = data_by_class[ci]
        b = pool[np.random.randint(len(pool), size=per_class)]
        cost = ((a[:, None] - b[None]) ** 2).sum(-1)
        ri, cj = linear_sum_assignment(cost)
        cs.append(np.full(per_class, ci)); x0s.append(a[ri]); x1s.append(b[cj])
    return np.concatenate(cs), np.concatenate(x0s), np.concatenate(x1s)

def train_cqfm(model, prior, V, y, steps=1500, batch=128, lr=0.02,
               ckpt_steps=(), eval_fn=None, verbose=False):
    data_by_class = [V[y == c] for c in range(N_CLASSES)]
    opt = torch.optim.Adam(model.params, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    T = model.T
    ckpts = {}
    for step in range(steps):
        c, x0, x1 = ot_pairs(prior, data_by_class, batch // N_CLASSES)
        k = np.random.randint(0, T, len(c))
        t0, t1 = k / T, (k + 1) / T
        xin = (1 - t0[:, None]) * x0 + t0[:, None] * x1
        xtg = (1 - t1[:, None]) * x0 + t1[:, None] * x1
        xin /= np.linalg.norm(xin, axis=-1, keepdims=True)
        xtg /= np.linalg.norm(xtg, axis=-1, keepdims=True)
        loss = model.loss_step(torch.tensor(xin), torch.tensor(xtg),
                               torch.tensor(t0, dtype=torch.float64),
                               torch.tensor(c, dtype=torch.long))
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if verbose and step % 200 == 0:
            print(f"  step {step} loss {float(loss):.5f}", flush=True)
        if (step + 1) in ckpt_steps and eval_fn is not None:
            ckpts[step + 1] = eval_fn(model)
    return ckpts

# ---------------- metrics ----------------

def gamma_median(V):
    n = min(len(V), 200)
    d2 = ((V[:n, None] - V[None, :n]) ** 2).sum(-1)
    return 1.0 / np.median(d2[d2 > 0])

def mmd2(A, B, gamma):
    kk = lambda X, Y: np.exp(-gamma * ((X[:, None] - Y[None]) ** 2).sum(-1))
    return kk(A, A).mean() + kk(B, B).mean() - 2 * kk(A, B).mean()

def mmd2_mean(Vg, yg, Vref, yref, gamma):
    return float(np.mean([mmd2(Vg[yg == c], Vref[yref == c], gamma)
                          for c in range(N_CLASSES)]))

def mag_feats(V):
    K = V.shape[1] // 2
    return np.sqrt(V[:, :K] ** 2 + V[:, K:] ** 2)

def _logreg_acc(Vf, yf, Vt, yt):
    from sklearn.linear_model import LogisticRegression
    return float(LogisticRegression(max_iter=2000).fit(Vf, yf).score(Vt, yt))

def tstr_scores(Vg, yg, Vte, yte):
    return (_logreg_acc(Vg, yg, Vte, yte),
            _logreg_acc(mag_feats(Vg), yg, mag_feats(Vte), yte))

def aug_acc(Vreal, yreal, Vg, yg, Vte, yte):
    """Downstream classification with real N-shot + synthetic augmentation
    (pass empty Vg for the real-only baseline). Features: [V, |F|]."""
    f = lambda V: np.concatenate([V, mag_feats(V)], axis=-1)
    if len(Vg):
        Vf = np.concatenate([Vreal, Vg]); yf = np.concatenate([yreal, yg])
    else:
        Vf, yf = Vreal, yreal
    return _logreg_acc(f(Vf), yf, f(Vte), yte)

# ---------------- v2: CSP magnitude-spectrum encoding ----------------

class CSPMagEncoder:
    """v2 generation space: CSP component magnitude spectra.

    Fit on the N-shot subset only: CSP spatial filters (csp_space),
    then per-component top-K rFFT bins ranked by class-discriminability
    (ANOVA F on magnitudes). encode() -> nonnegative unit vectors of
    dim n_comp*K. Phase is discarded by design (it carried mostly noise
    and halved downstream accuracy in E1b).
    """
    def __init__(self, n_comp=4, K=16):
        self.n_comp, self.K = n_comp, K
        self.dim = n_comp * K

    def fit(self, X, y):
        from mne.decoding import CSP
        from sklearn.feature_selection import f_classif
        self.csp = CSP(n_components=self.n_comp, reg="ledoit_wolf",
                       log=None, transform_into="csp_space")
        self.csp.fit(X.astype(np.float64), y)
        F = np.fft.rfft(self.csp.transform(X.astype(np.float64)), axis=-1)
        self.masks = []
        for j in range(self.n_comp):
            score, _ = f_classif(np.abs(F[:, j, :]), y)
            m = np.zeros(F.shape[-1], dtype=bool)
            m[np.sort(np.argsort(np.nan_to_num(score))[::-1][:self.K])] = True
            self.masks.append(m)
        return self

    def encode(self, X):
        F = np.fft.rfft(self.csp.transform(X.astype(np.float64)), axis=-1)
        V = np.concatenate([np.abs(F[:, j, self.masks[j]])
                            for j in range(self.n_comp)], axis=-1)
        return V / np.linalg.norm(V, axis=-1, keepdims=True)

def project_nonneg(V):
    """Map generated vectors back onto the magnitude manifold."""
    V = np.abs(V)
    return V / (np.linalg.norm(V, axis=-1, keepdims=True) + 1e-12)

# ---------------- v2 metrics ----------------

def c2st(Vg, yg, Vref, yref, seed=0):
    """Classifier two-sample test: 5-fold CV accuracy of a logreg
    separating generated from real, per class (0.5 = indistinguishable)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    rng = np.random.RandomState(seed)
    vals = []
    for c in range(N_CLASSES):
        A, B = Vg[yg == c], Vref[yref == c]
        n = min(len(A), len(B))
        A = A[rng.choice(len(A), n, replace=False)]
        B = B[rng.choice(len(B), n, replace=False)]
        X = np.concatenate([A, B]); lab = np.r_[np.zeros(n), np.ones(n)]
        vals.append(cross_val_score(LogisticRegression(max_iter=2000),
                                    X, lab, cv=5).mean())
    return float(np.mean(vals))

def psd_dist(Vg, yg, Vref, yref):
    """Log-spectral distance (dB) between class-mean power in the kept bins."""
    vals = []
    for c in range(N_CLASSES):
        Pg = (Vg[yg == c] ** 2).mean(0) + 1e-9
        Pr = (Vref[yref == c] ** 2).mean(0) + 1e-9
        vals.append(np.mean(np.abs(10 * np.log10(Pg / Pr))))
    return float(np.mean(vals))

def clf_acc_v2(Vtr, ytr, Vte, yte):
    return _logreg_acc(Vtr, ytr, Vte, yte)
