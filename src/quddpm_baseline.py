"""QuDDPM baseline via the OFFICIAL implementation (Francis-Hsu/QuantGenMdl,
torch backend), adapted to classical spectral vectors.

Faithful to the paper/notebooks: forward diffusion with random scrambling
circuits (diff_hs = linspace(1, 4, T)), per-step backward training with
naturalDistance loss and Adam(lr=5e-4). One unconditional model per class
(the official code has no class conditioning) — this grants QuDDPM 4x
models and ~2.6x parameters vs the single conditional CQFM circuit,
i.e. the comparison favors the baseline.

Decode: generated states are complex with arbitrary global phase; align
phase phi* = arg(sum_j psi_j^2)/2 (maximizes real energy), take the real
part, renormalize. The discarded imaginary energy fraction is reported.
"""
import numpy as np
import torch
import tf_stub  # noqa: F401  (must precede tensorcircuit import)
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "external", "QuantGenMdl", "src"))
import QDDPM_torch as Q

N_CLASSES = 4


def _train_one_class(states, n, na, T, L, epochs, n_gen, seed, verbose=False):
    """states: (N, 2^n) complex64 target ensemble of one class."""
    torch.manual_seed(seed); np.random.seed(seed)
    Ndata = len(states)
    diff = Q.DiffusionModel(n=n, T=T, Ndata=Ndata)
    diff_hs = torch.from_numpy(np.linspace(1.0, 4.0, T))

    # forward diffusion set: states_diff[t] = ensemble after t scrambling steps
    states_diff = np.zeros((T + 1, Ndata, 2 ** n), dtype=np.complex64)
    states_diff[0] = states.numpy()
    for t in range(1, T + 1):
        states_diff[t] = diff.set_diffusionData_t(t, states, diff_hs[:t], seed=seed + t).numpy()

    model = Q.QDDPM(n=n, na=na, T=T, L=L)
    model.set_diffusionSet(states_diff)
    inputs_T = diff.HaarSampleGeneration(Ndata, seed=seed + 999)

    # backward training, step by step (official Training_t, made explicit)
    params_tot = np.zeros((T, 2 * (n + na) * L), dtype=np.float32)
    for t in range(T - 1, -1, -1):
        input_tplus1 = model.prepareInput_t(inputs_T, params_tot, t, Ndata)
        params_t = torch.tensor(np.random.normal(size=2 * (n + na) * L),
                                requires_grad=True)
        opt = torch.optim.Adam([params_t], lr=5e-4)
        for step in range(epochs):
            idx = np.random.choice(states_diff.shape[1], size=Ndata, replace=False)
            true_data = model.states_diff[t, idx]
            out_t = model.backwardOutput_t(input_tplus1, params_t)
            loss = Q.naturalDistance(out_t, true_data)
            opt.zero_grad(); loss.backward(); opt.step()
        params_tot[t] = params_t.detach().numpy()
        if verbose:
            print(f"  quddpm t={t} final loss {float(loss):.4f}", flush=True)

    # generation from fresh Haar samples
    gen_T = Q.DiffusionModel(n=n, T=T, Ndata=n_gen).HaarSampleGeneration(n_gen, seed=seed + 555)
    states_gen = model.backDataGeneration(gen_T, params_tot, n_gen)
    return states_gen[0, :, :2 ** n]  # t=0, data qubits


def decode_states(psi):
    """(N, 2^n) complex -> real unit vectors + mean imaginary energy dropped."""
    psi = psi.numpy() if torch.is_tensor(psi) else psi
    z = (psi ** 2).sum(-1)
    psi = psi * np.exp(-0.5j * np.angle(z))[:, None]
    re = psi.real
    imag_energy = float((np.abs(psi.imag) ** 2).sum(-1).mean())
    return re / np.linalg.norm(re, axis=-1, keepdims=True), imag_energy


def train_quddpm_generate(V, y, n_gen_per_class, T=10, L=6, epochs=400,
                          seed=0, verbose=False):
    """V: (N, 2K) real unit spectral vectors of the labeled subset."""
    n = int(np.log2(V.shape[1]))
    outs, labels, imag = [], [], []
    for c in range(N_CLASSES):
        states = torch.from_numpy(V[y == c]).cfloat()
        gen = _train_one_class(states, n=n, na=1, T=T, L=L, epochs=epochs,
                               n_gen=n_gen_per_class, seed=seed * 17 + c,
                               verbose=verbose)
        Vg, ie = decode_states(gen)
        outs.append(Vg); labels.append(np.full(n_gen_per_class, c)); imag.append(ie)
    return np.concatenate(outs), np.concatenate(labels), float(np.mean(imag))
