"""CQFM MVP v2 — adds the QFM ancilla + measurement layer.

Why: a unitary-only transport preserves pairwise inner products between
ensemble members, so it provably cannot contract a spread prior (Haar)
into the narrow cone where real spectra live (verified empirically in
v1: MMD unchanged after transport). QFM's partly-measured layers make
the channel dissipative; this version implements that.

Per flow step:
  |psi_sys> ⊗ |0>_anc -> variational RY+CRY block over 7 wires
  -> measure ancilla (z): branch r with Born prob p_r
  -> branch-conditioned RY correction on system qubits -> renormalize.

Training: differentiable expected-fidelity over both branches:
  loss = sum_r p_r (1 - <target|psi_r_corrected>^2)
Generation: ancilla outcome sampled per sample per step.

Also reports ensemble-spread diagnostics (mean pairwise |cos|) to show
whether contraction actually happens.
"""
import config
import numpy as np
import scipy.io as sio
import torch
import pennylane as qml
import os, json, time, warnings

warnings.filterwarnings("ignore")
torch.manual_seed(0); np.random.seed(0)

DATA = str(config.DATA)
OUT = str(config.RESULTS)
os.makedirs(OUT, exist_ok=True)

SUBJECT = 1
CH = 7
K = 32
NQ = 6            # system qubits
NW = NQ + 1       # + 1 ancilla (wire 0 = ancilla, most significant)
L = 6
T = 10
N_CLASSES = 4
STEPS = 1500
BATCH = 128
LR = 0.02
N_GEN = 200
EPS = 1e-12

# ---------------- data ----------------

def spectral_vectors(X, mask):
    F = np.fft.rfft(X[:, CH, :], axis=-1)[:, mask]
    V = np.concatenate([F.real, F.imag], axis=-1)
    return V / np.linalg.norm(V, axis=-1, keepdims=True)

t_mat = sio.loadmat(f"{DATA}/BCIC_S{SUBJECT:02d}_T.mat")
e_mat = sio.loadmat(f"{DATA}/BCIC_S{SUBJECT:02d}_E.mat")
Xtr, ytr = t_mat["x_train"], t_mat["y_train"].ravel().astype(int)
Xte, yte = e_mat["x_test"], e_mat["y_test"].ravel().astype(int)

n_time = Xtr.shape[-1]
mag = np.abs(np.fft.rfft(Xtr[:, CH, :], axis=-1)).mean(axis=0)
mask = np.zeros(n_time // 2 + 1, dtype=bool)
mask[np.sort(np.argsort(mag)[::-1][:K])] = True

Vtr, Vte = spectral_vectors(Xtr, mask), spectral_vectors(Xte, mask)
Vtr_c = [Vtr[ytr == c] for c in range(N_CLASSES)]

class InformativePrior:
    def __init__(self, Vc):
        self.mu = [v.mean(0) for v in Vc]
        self.sd = [v.std(0) + 1e-6 for v in Vc]
    def sample(self, c, n):
        x = self.mu[c] + self.sd[c] * np.random.randn(n, 2 * K)
        return x / np.linalg.norm(x, axis=-1, keepdims=True)

class HaarPrior:
    def sample(self, c, n):
        x = np.random.randn(n, 2 * K)
        return x / np.linalg.norm(x, axis=-1, keepdims=True)

# ---------------- circuit ----------------

dev = qml.device("default.qubit", wires=NW)

@qml.qnode(dev, interface="torch", diff_method="backprop")
def block(state, angles, ent):
    """state: (B, 128); angles, ent: (B, L, NW) -> (B, 128)."""
    qml.StatePrep(state, wires=range(NW))
    for l in range(L):
        for q in range(NW):
            qml.RY(angles[:, l, q], wires=q)
        for q in range(NW):
            qml.CRY(ent[:, l, q], wires=[q, (q + 1) % NW])
    return qml.state()

def apply_ry_system(state, thetas):
    """state: (B, 64) real; thetas: (NQ,) — RY on each system qubit."""
    B = state.shape[0]
    for j in range(NQ):  # j=0 is MSB of the 64-dim system register
        s = state.reshape(B, 2 ** j, 2, 2 ** (NQ - 1 - j))
        c, sn = torch.cos(thetas[j] / 2), torch.sin(thetas[j] / 2)
        s0 = c * s[:, :, 0] - sn * s[:, :, 1]
        s1 = sn * s[:, :, 0] + c * s[:, :, 1]
        state = torch.stack([s0, s1], dim=2).reshape(B, 2 ** NQ)
    return state

class CQFM:
    def __init__(self):
        g = lambda *s: torch.nn.Parameter(0.05 * torch.randn(*s, dtype=torch.float64))
        self.theta, self.w_t, self.emb = g(L, NW), g(L, NW), g(N_CLASSES, L, NW)
        self.theta_ent = g(L, NW)
        self.theta_cond = g(2, NQ)   # branch-conditioned correction
        self.params = [self.theta, self.w_t, self.emb, self.theta_ent, self.theta_cond]

    def branches(self, state_sys, t, c):
        """state_sys: (B, 64) -> branch states (B, 2, 64) normalized, probs (B, 2)."""
        B = state_sys.shape[0]
        full = torch.cat([state_sys, torch.zeros_like(state_sys)], dim=-1)
        ang = (self.theta[None] + self.w_t[None] * t[:, None, None] + self.emb[c])
        ent = self.theta_ent[None].expand(B, -1, -1)
        out = block(full, ang, ent).real          # (B, 128)
        br = out.reshape(B, 2, 2 ** NQ)           # ancilla is MSB
        p = (br ** 2).sum(-1)                     # (B, 2)
        brn = br / torch.sqrt(p + EPS)[:, :, None]
        cor = torch.stack([apply_ry_system(brn[:, r], self.theta_cond[r])
                           for r in range(2)], dim=1)
        return cor, p

    def loss_step(self, xin, xtg, t, c):
        br, p = self.branches(xin, t, c)
        fid = (br * xtg[:, None, :]).sum(-1) ** 2  # (B, 2)
        return (p * (1 - fid)).sum(-1).mean()

    def generate(self, prior, n_per_class):
        outs, labels = [], []
        with torch.no_grad():
            for c in range(N_CLASSES):
                x = torch.tensor(prior.sample(c, n_per_class))
                cc = torch.full((n_per_class,), c, dtype=torch.long)
                for k in range(T):
                    tt = torch.full((n_per_class,), k / T, dtype=torch.float64)
                    br, p = self.branches(x, tt, cc)
                    r = torch.bernoulli(p[:, 1].clamp(0, 1)).long()
                    x = br[torch.arange(n_per_class), r]
                    x = x / x.norm(dim=-1, keepdim=True)
                outs.append(x.numpy()); labels.append(np.full(n_per_class, c))
        return np.concatenate(outs), np.concatenate(labels)

def ot_pairs(prior, per_class):
    """Minibatch OT pairing within each class (OT-CFM): straighter paths,
    lower conditional variance in the regression target."""
    from scipy.optimize import linear_sum_assignment
    cs, x0s, x1s = [], [], []
    for ci in range(N_CLASSES):
        a = prior.sample(ci, per_class)
        b = Vtr_c[ci][np.random.randint(len(Vtr_c[ci]), size=per_class)]
        cost = ((a[:, None] - b[None]) ** 2).sum(-1)
        ri, cj = linear_sum_assignment(cost)
        x0s.append(a[ri]); x1s.append(b[cj]); cs.append(np.full(per_class, ci))
    return np.concatenate(cs), np.concatenate(x0s), np.concatenate(x1s)

def train(model, prior, tag):
    opt = torch.optim.Adam(model.params, lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS)
    for step in range(STEPS):
        c, x0, x1 = ot_pairs(prior, BATCH // N_CLASSES)
        k = np.random.randint(0, T, BATCH)
        t0, t1 = k / T, (k + 1) / T
        xin = (1 - t0[:, None]) * x0 + t0[:, None] * x1
        xtg = (1 - t1[:, None]) * x0 + t1[:, None] * x1
        xin /= np.linalg.norm(xin, axis=-1, keepdims=True)
        xtg /= np.linalg.norm(xtg, axis=-1, keepdims=True)
        loss = model.loss_step(torch.tensor(xin), torch.tensor(xtg),
                               torch.tensor(t0, dtype=torch.float64),
                               torch.tensor(c, dtype=torch.long))
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step % 100 == 0 or step == STEPS - 1:
            print(f"[{tag}] step {step:4d} loss {float(loss):.5f}", flush=True)

# ---------------- eval ----------------

def mmd2(A, B, gamma):
    def kk(X, Y):
        return np.exp(-gamma * ((X[:, None] - Y[None]) ** 2).sum(-1))
    return kk(A, A).mean() + kk(B, B).mean() - 2 * kk(A, B).mean()

d2 = ((Vte[:200, None] - Vte[None, :200]) ** 2).sum(-1)
GAMMA = 1.0 / np.median(d2[d2 > 0])

def eval_mmd(Vg, yg, tag):
    vals = [mmd2(Vg[yg == c], Vte[yte == c], GAMMA) for c in range(N_CLASSES)]
    print(f"MMD2 [{tag}]: mean={np.mean(vals):.4f}")
    return float(np.mean(vals))

def mag_feats(V):
    return np.sqrt(V[:, :K] ** 2 + V[:, K:] ** 2)

def tstr(Vg, yg, tag):
    from sklearn.linear_model import LogisticRegression
    acc = LogisticRegression(max_iter=2000).fit(Vg, yg).score(Vte, yte)
    accm = (LogisticRegression(max_iter=2000)
            .fit(mag_feats(Vg), yg).score(mag_feats(Vte), yte))
    print(f"TSTR [{tag}]: acc={acc:.3f} mag={accm:.3f}")
    return float(acc), float(accm)

def spread(V, n=150):
    """mean pairwise |cos| — ensemble concentration diagnostic."""
    Vs = V[np.random.choice(len(V), min(n, len(V)), replace=False)]
    G = np.abs(Vs @ Vs.T)
    return float((G.sum() - np.trace(G)) / (len(Vs) * (len(Vs) - 1)))

results = {"spread_data_T": spread(Vtr), "spread_data_E": spread(Vte)}
print(f"spread: data T={results['spread_data_T']:.3f} E={results['spread_data_E']:.3f}")
results["mmd_realT_vs_E"] = eval_mmd(Vtr, ytr, "real T vs E (floor)")
results["tstr_realT"] = tstr(Vtr, ytr, "real T (upper ref)")

for name, prior in [("informative", InformativePrior(Vtr_c)), ("haar", HaarPrior())]:
    Vp = np.concatenate([prior.sample(c, N_GEN) for c in range(N_CLASSES)])
    yp = np.concatenate([np.full(N_GEN, c) for c in range(N_CLASSES)])
    results[f"spread_prior_{name}"] = spread(Vp)
    results[f"mmd_prioronly_{name}"] = eval_mmd(Vp, yp, f"prior-only {name}")
    results[f"tstr_prioronly_{name}"] = tstr(Vp, yp, f"prior-only {name}")

    t0 = time.time()
    model = CQFM(); train(model, prior, name)
    Vg, yg = model.generate(prior, N_GEN)
    results[f"spread_cqfm_{name}"] = spread(Vg)
    print(f"spread: prior {results[f'spread_prior_{name}']:.3f} -> gen {results[f'spread_cqfm_{name}']:.3f}")
    results[f"mmd_cqfm_{name}"] = eval_mmd(Vg, yg, f"CQFM {name}")
    results[f"tstr_cqfm_{name}"] = tstr(Vg, yg, f"CQFM {name}")
    results[f"train_seconds_{name}"] = round(time.time() - t0, 1)
    np.save(f"{OUT}/cqfm_mvp3_gen_{name}.npy", Vg)

with open(f"{OUT}/cqfm_mvp3_s01.json", "w") as f:
    json.dump(results, f, indent=2)
print("\n=== SUMMARY v2 (S01, K=32, 6+1 qubits, L=6, T=10) ===")
for k, v in results.items():
    print(f"{k:28s} {v}")
