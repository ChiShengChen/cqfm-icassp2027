# CQFM — Conditional Quantum Flow Matching

Code and results for **"Conditional Quantum Flow Matching for Data-Scarce
Physiological Signal Augmentation"** (ICASSP 2027 submission).

Existing quantum generative models for classical signals start their
transport from uninformative noise. Quantum flow matching (QFM) can
interpolate between *arbitrary* density matrices, so CQFM starts the flow
at a compact class-conditional prior built from the few labelled trials
instead. A single measurement-conditioned variational circuit — 306
parameters, conditioned on both flow time and class label — carries every
transport step of every class.

<p align="center">
  <img src="paper/fig_samples.pdf" width="720" alt="generated samples">
</p>

## What the experiments show

| | result |
|---|---|
| vs. no augmentation | **+2.5** accuracy points, 9/9 subjects (`p`=.004) |
| vs. official QuDDPM (noise-initialized) | **+5.1** points, 9/9 subjects |
| vs. tuned classical generators, operating point | **on par** — the prior, not the quantum circuit, does the work |
| class-agnostic prior (α=1), 306 params | **+8.5 / +5.3** TSTR points over tuned classical FM at 198 / 332 params |
| circuit depth `L` ∈ {2,4,6,8} | fidelity **flat**; 2-layer CQFM beats 8-layer QuDDPM at 17× lower cost |
| finite shots | 1024 shots indistinguishable from exact readout |

We claim **no quantum computational advantage**: at 6+1 qubits every flow
step is a stochastic mixture of two 64×64 orthogonal maps and is classically
simulable. The contribution is the model design, the encoding/readout
co-design, and the controlled evidence about *where* generation quality
comes from. See §4 of the paper.

## Install

```bash
git clone https://github.com/ChiShengChen/cqfm-icassp2027.git
cd cqfm-icassp2027
pip install -r requirements.txt
bash setup_external.sh          # clones the official QuDDPM implementation
```

`setup_external.sh` clones [Francis-Hsu/QuantGenMdl](https://github.com/Francis-Hsu/QuantGenMdl)
into `external/`, which we use unmodified as the QuDDPM baseline. It is not
vendored here so that it keeps its own history and licence.

## Data

The paper uses **BCI Competition IV dataset 2a** (9 subjects, 4-class motor
imagery). It is free for research use with citation but is **not
redistributable**, so it is not in this repository. Obtain it from
<https://www.bbci.de/competition/iv/> (or via [MOABB](https://neurotechx.github.io/moabb/)
as `BNCI2014-001`) and arrange it as

```
data/BCICIV_2a_mat/
  BCIC_S01_T.mat  BCIC_S01_E.mat
  ...             ...
  BCIC_S09_T.mat  BCIC_S09_E.mat
```

Each `.mat` holds `x_train`/`y_train` (session T) or `x_test`/`y_test`
(session E), shaped `(288, 22, 562)`. Point elsewhere with
`export CQFM_DATA=/your/path`.

> The `.mat` files we used were pre-epoched by a third party (562 samples at
> 250 Hz). If you epoch the raw GDF yourself the absolute numbers will shift
> slightly; every comparison in the paper is within-pipeline, so the
> conclusions do not depend on this.

## Reproducing the paper

**Figures and tables, without re-running anything.** All summary results
(`results/*.csv`, `results/*.json`, per-configuration JSON) are committed,
so the three figures regenerate in under a minute:

```bash
cd src
python make_figures.py        # Fig. 2  -> paper/fig_results.pdf
python make_fig_samples.py    # Fig. 3  -> paper/fig_samples.pdf
python make_fig_prior.py      # Fig. 4  -> paper/fig_prior.pdf
python analyze_bracket.py     # the 198/306/332 bracket numbers
```

Then `cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main`.

**From scratch.** Requires the data. Wall-clock is for 14 worker processes
on a 24-core CPU; everything is CPU-only.

| step | command | what it produces | time |
|---|---|---|---|
| encoding sanity | `python e1_encoding_sanity.py`, `python e1b_csp_sanity.py` | choice of encoding | minutes |
| main grid | `python run_e2e3_v2.py --workers 14` | Table 1 quantum rows, Fig. 2a | ~4 h |
| depth sweep | `python run_e4.py --workers 14` | Fig. 2b | ~2 h |
| classical baselines | `python run_classical.py --workers 14` | Table 1 classical rows | ~1 h |
| tuned classical | `python run_cfm_tuned.py` | Table 1 tuned cFM rows | ~1 h |
| prior sensitivity | `python run_prior_sens.py --workers 14` | Fig. 4a | ~25 min |
| classical FM sweep | `python run_cfm_sweep.py --workers 14` | Fig. 4b | ~45 min |
| 198-param bracket | `python run_cfm_h1.py --workers 14` | Fig. 4b lower bracket | ~10 min |
| MLP re-evaluation | `python reeval_mlp.py` | Table 1 accuracies | minutes |
| shots / readout noise | `python e5_shots.py` | §3 "Finite shots" | minutes |

Every runner writes one JSON per configuration and skips finished ones, so
an interrupted run resumes by re-issuing the same command.

## Layout

```
src/
  config.py              all paths; override with CQFM_DATA / CQFM_RESULTS
  cqfm_core.py           encoder, priors, the CQFM model, metrics
  quddpm_baseline.py     adapter around the official QuDDPM
  tf_stub.py             see "TensorFlow stub" below
  run_*.py               experiment runners
  make_fig_*.py          figure generation
  reeval_mlp.py, e5_shots.py, analyze_bracket.py
  cqfm_mvp.py            early variant: unitary-only transport (a paper "failed variant")
  cqfm_mvp2.py           early variant: + ancilla measurement layer
results/                 committed summaries; large .npz are not (see below)
paper/                   LaTeX sources and compiled figures
```

`cqfm_mvp.py` and `cqfm_mvp2.py` are kept because they are the two negative
results reported in §2.3: a fixed CNOT ring destroys the near-identity
initialization small-step flows need, and a unitary-only transport preserves
pairwise overlaps and cannot reshape the ensemble at all.

## What is not in the repository

- **Generated-sample archives.** `run_e2e3_v2.py` writes one ~800 KB `.npz`
  per configuration (146 MB in total). Only `results/e2e3_v2/gen_s9_n25_seed0.npz`
  is committed, which is what `make_fig_samples.py` needs. Re-running the
  main grid recreates the rest.
- **The dataset** (see above).
- **`external/QuantGenMdl`** — cloned by `setup_external.sh`.

## TensorFlow stub

`tensorcircuit` imports TensorFlow eagerly even when only the PyTorch backend
is used. On our machine that TensorFlow install was broken (a protobuf
conflict), so `tf_stub.py` installs a `MagicMock` under `sys.modules`
*before* `tensorcircuit` is imported. This is safe here because the QuDDPM
baseline only ever touches the PyTorch backend. If your TensorFlow works,
importing `tf_stub` is a harmless no-op — delete the import if you prefer.

## Licence

Code in `src/` is MIT (see `LICENSE`). `paper/spconf.sty` and
`paper/IEEEbib.bst` are IEEE Signal Processing Society files distributed with
the ICASSP author kit and are not covered by that licence. The dataset has
its own terms.

## Citation

```bibtex
@inproceedings{cqfm2027,
  title     = {Conditional Quantum Flow Matching for Data-Scarce
               Physiological Signal Augmentation},
  booktitle = {Proc. IEEE Int. Conf. Acoustics, Speech and Signal
               Processing (ICASSP)},
  year      = {2027},
  note      = {under review}
}
```

Please also cite the two works this builds directly on: quantum flow
matching (Cui, Zhang & Tang, *PRX Intelligence*, arXiv:2508.12413) and
QuDDPM (Zhang, Xu, Chen & Zhuang, *Phys. Rev. Lett.* 132, 100602, 2024).
