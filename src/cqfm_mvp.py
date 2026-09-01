"""CQFM minimal viable version — subject S01, BCI IV-2a, channel C3.

Pipeline:
  trial -> rFFT(C3) -> top-K bins (train-set mask, K=32) -> [Re;Im] 64-d
  -> L2 normalize -> 6-qubit amplitude embedding.

Model: real-amplitude variational circuit (RY + ring CNOT), angles
conditioned on (t, class):  angle[l,q] = theta[l,q] + w_t[l,q]*t + emb[c,l,q].
States stay real by construction (no global-phase headache on decode).

Flow-matching training: sample (x0 ~ class prior, x1 ~ class data,
t = k/T); circuit maps psi(norm((1-t)x0+t x1)) -> psi(norm((1-t')x0+t' x1)),
t' = t + 1/T; loss = 1 - fidelity. Generation: iterate the T steps from a
prior sample.

Two priors trained with identical budget (mini preview of E3):
  informative = per-class Gaussian fit on training spectra
  haar        = N(0, I) normalized (noise prior, QuDDPM-like condition)

Eval vs held-out E session (normalized spectral space):
  MMD^2 (RBF, median heuristic) per class + TSTR logistic regression.
"""
import config
import numpy as np
import scipy.io as sio
import torch
import pennylane as qml
import csv, os, json, time, warnings

warnings.filterwarnings("ignore")
torch.manual_seed(0); np.random.seed(0)

DATA = str(config.DATA)
OUT = str(config.RESULTS)
os.makedirs(OUT, exist_ok=True)

SUBJECT = 1
CH = 7            # C3 in the standard 22-ch IV-2a montage
K = 32            # spectral coefficients kept  -> 2K = 64 dims -> 6 qubits
NQ = 6
L = 6             # circuit layers
T = 10            # flow steps
N_CLASSES = 4
STEPS = 800
BATCH = 128
LR = 0.01
N_GEN = 200       # generated samples per class for eval

# ---------------- data -> spectral vectors ----------------

def spectral_vectors(X, mask):
    """X: (trials, channels, time) -> normalized (trials, 2K), norms."""
    F = np.fft.rfft(X[:, CH, :], axis=-1)[:, mask]
    V = np.concatenate([F.real, F.imag], axis=-1)
    norms = np.linalg.norm(V, axis=-1, keepdims=True)
    return V / norms, norms.ravel()

t_mat = sio.loadmat(f"{DATA}/BCIC_S{SUBJECT:02d}_T.mat")
e_mat = sio.loadmat(f"{DATA}/BCIC_S{SUBJECT:02d}_E.mat")
Xtr, ytr = t_mat["x_train"], t_mat["y_train"].ravel().astype(int)
Xte, yte = e_mat["x_test"], e_mat["y_test"].ravel().astype(int)

n_time = Xtr.shape[-1]
mag = np.abs(np.fft.rfft(Xtr[:, CH, :], axis=-1)).mean(axis=0)
mask_idx = np.sort(np.argsort(mag)[::-1][:K])
mask = np.zeros(n_time // 2 + 1, dtype=bool); mask[mask_idx] = True

Vtr, _ = spectral_vectors(Xtr, mask)
Vte, _ = spectral_vectors(Xte, mask)
Vtr_c = [Vtr[ytr == c] for c in range(N_CLASSES)]

# ---------------- priors ----------------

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

dev = qml.device("default.qubit", wires=NQ)

@qml.qnode(dev, interface="torch", diff_method="backprop")
def step_circuit(state, angles, ent):
    """state: (B, 64); angles, ent: (B, L, NQ) -> output statevector (B, 64).

    RY + CRY only: real-orthogonal circuit, and near-identity at small
    angles so the flow's small-step transport starts from fidelity ~1
    (a fixed-CNOT ring is a basis permutation and buries the signal).
    """
    qml.StatePrep(state, wires=range(NQ))
    for l in range(L):
        for q in range(NQ):
            qml.RY(angles[:, l, q], wires=q)
        for q in range(NQ):
            qml.CRY(ent[:, l, q], wires=[q, (q + 1) % NQ])
    return qml.state()

class CQFM:
    def __init__(self):
        g = lambda *s: torch.nn.Parameter(0.05 * torch.randn(*s, dtype=torch.float64))
        self.theta, self.w_t, self.emb = g(L, NQ), g(L, NQ), g(N_CLASSES, L, NQ)
        self.theta_ent = torch.nn.Parameter(0.05 * torch.randn(L, NQ, dtype=torch.float64))
        self.params = [self.theta, self.w_t, self.emb, self.theta_ent]

    def angles(self, t, c):
        # t: (B,) float tensor, c: (B,) long tensor -> (B, L, NQ)
        return (self.theta[None] + self.w_t[None] * t[:, None, None]
                + self.emb[c])

    def apply(self, state, t, c):
        B = state.shape[0]
        ent = self.theta_ent[None].expand(B, -1, -1)
        out = step_circuit(state, self.angles(t, c), ent)
        return out.real  # circuit is real-orthogonal by construction

    def generate(self, prior, n_per_class):
        outs, labels = [], []
        with torch.no_grad():
            for c in range(N_CLASSES):
                x = torch.tensor(prior.sample(c, n_per_class))
                cc = torch.full((n_per_class,), c, dtype=torch.long)
                for k in range(T):
                    tt = torch.full((n_per_class,), k / T, dtype=torch.float64)
                    x = self.apply(x, tt, cc)
                    x = x / x.norm(dim=-1, keepdim=True)
                outs.append(x.numpy()); labels.append(np.full(n_per_class, c))
        return np.concatenate(outs), np.concatenate(labels)

def train(model, prior, tag):
    opt = torch.optim.Adam(model.params, lr=LR)
    hist = []
    for step in range(STEPS):
        c = np.random.randint(0, N_CLASSES, BATCH)
        x0 = np.stack([prior.sample(ci, 1)[0] for ci in c])
        x1 = np.stack([Vtr_c[ci][np.random.randint(len(Vtr_c[ci]))] for ci in c])
        k = np.random.randint(0, T, BATCH)
        t0, t1 = k / T, (k + 1) / T
        xin = (1 - t0[:, None]) * x0 + t0[:, None] * x1
        xtg = (1 - t1[:, None]) * x0 + t1[:, None] * x1
        xin /= np.linalg.norm(xin, axis=-1, keepdims=True)
        xtg /= np.linalg.norm(xtg, axis=-1, keepdims=True)

        xin_t = torch.tensor(xin); xtg_t = torch.tensor(xtg)
        tt = torch.tensor(t0, dtype=torch.float64)
        cc = torch.tensor(c, dtype=torch.long)
        out = model.apply(xin_t, tt, cc)
        fid = (out * xtg_t).sum(-1) ** 2
        loss = (1 - fid).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 50 == 0 or step == STEPS - 1:
            hist.append((step, float(loss)))
            print(f"[{tag}] step {step:4d} loss {float(loss):.5f}", flush=True)
    return hist

# ---------------- eval ----------------

def mmd2(A, B, gamma):
    def k(X, Y):
        d = ((X[:, None] - Y[None]) ** 2).sum(-1)
        return np.exp(-gamma * d)
    return k(A, A).mean() + k(B, B).mean() - 2 * k(A, B).mean()

d2 = ((Vte[:200, None] - Vte[None, :200]) ** 2).sum(-1)
GAMMA = 1.0 / np.median(d2[d2 > 0])

def eval_mmd(Vgen, ygen, tag):
    vals = [mmd2(Vgen[ygen == c], Vte[yte == c], GAMMA) for c in range(N_CLASSES)]
    print(f"MMD2 [{tag}]: " + " ".join(f"c{c}={v:.4f}" for c, v in enumerate(vals))
          + f"  mean={np.mean(vals):.4f}")
    return float(np.mean(vals))

def mag_feats(V):
    """[Re;Im] (n, 2K) -> |F| (n, K): phase-insensitive spectral power."""
    return np.sqrt(V[:, :K] ** 2 + V[:, K:] ** 2)

def tstr(Vg, yg, tag):
    from sklearn.linear_model import LogisticRegression
    acc = LogisticRegression(max_iter=2000).fit(Vg, yg).score(Vte, yte)
    accm = (LogisticRegression(max_iter=2000)
            .fit(mag_feats(Vg), yg).score(mag_feats(Vte), yte))
    print(f"TSTR [{tag}]: acc={acc:.3f} mag={accm:.3f}")
    return float(acc), float(accm)

results = {}
# references
results["mmd_realT_vs_E"] = eval_mmd(Vtr, ytr, "real T vs E (floor)")
results["tstr_realT"] = tstr(Vtr, ytr, "real T (upper ref)")

for name, prior in [("informative", InformativePrior(Vtr_c)), ("haar", HaarPrior())]:
    # prior-only baseline (no transport)
    Vp = np.concatenate([prior.sample(c, N_GEN) for c in range(N_CLASSES)])
    yp = np.concatenate([np.full(N_GEN, c) for c in range(N_CLASSES)])
    results[f"mmd_prioronly_{name}"] = eval_mmd(Vp, yp, f"prior-only {name}")
    results[f"tstr_prioronly_{name}"] = tstr(Vp, yp, f"prior-only {name}")

    t0 = time.time()
    model = CQFM()
    hist = train(model, prior, name)
    Vg, yg = model.generate(prior, N_GEN)
    results[f"mmd_cqfm_{name}"] = eval_mmd(Vg, yg, f"CQFM {name}")
    results[f"tstr_cqfm_{name}"] = tstr(Vg, yg, f"CQFM {name}")
    results[f"train_seconds_{name}"] = round(time.time() - t0, 1)
    results[f"loss_hist_{name}"] = hist
    np.save(f"{OUT}/cqfm_mvp_gen_{name}.npy", Vg)

with open(f"{OUT}/cqfm_mvp_s01.json", "w") as f:
    json.dump(results, f, indent=2)
print("\n=== SUMMARY (S01, K=32, 6 qubits, L=6, T=10) ===")
for k, v in results.items():
    if not k.startswith("loss_hist"):
        print(f"{k:28s} {v}")
