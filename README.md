<div align="center">

# CQFM — Conditional Quantum Flow Matching

**A conditional quantum flow-matching model — and it starts the flow at a
class-conditional prior, not at noise.**

Code, results, and paper sources for
*"Conditional Quantum Flow Matching for Data-Scarce Physiological Signal Augmentation"*

[![Python](https://img.shields.io/badge/python-3.9-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PennyLane](https://img.shields.io/badge/PennyLane-0.38-01AFA1)](https://pennylane.ai/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.7-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-MIT-3DA639)](LICENSE)
[![Venue](https://img.shields.io/badge/ICASSP%202027-under%20review-6C7A89)](https://2027.ieeeicassp.org/)
[![Qubits](https://img.shields.io/badge/qubits-6%2B1-8E44AD)]()
[![Params](https://img.shields.io/badge/parameters-306-8E44AD)]()

</div>

---

## The point, in one animation

![where the flow starts decides where it ends](assets/manifold.gif)

Quantum flow matching interpolates between *arbitrary* density matrices,
but as published it is unconditional — one trained circuit carries one
ensemble to one target, so labelled data would need a model per class. We
add conditioning, and then spend the "arbitrary source" freedom that
noise-initialized quantum generative models leave on the table: the flow
starts somewhere that already knows something.

**(a) is the idea, (b) is the measurement**, animated together.

The cartoon on the left is the intuition: a data manifold with the four
(heavily overlapping) classes on it, a Haar-noise region far away carrying
no class information, and the class-conditional prior sitting on the
manifold's edge. On the right is the same story in the actual data — a 2-D
PCA view of the 64-dim encoding, real held-out trials in grey, both
generators' samples moving with fading trajectory tails.

**QuDDPM starts at a Haar-random state, 4.8σ away, and ten steps of violent
motion never close the gap** — the orange tangle is its trajectory tails.
**CQFM starts 0.6σ from the real centroid**, already inside the cloud, and
stays. The cartoon is drawn to match those numbers, not to flatter: the
orange token wanders and never arrives because its measured net
displacement over ten steps equals a single step's.

> ⚠️ The first two components carry only 27% of the variance, so (b) is a
> projection, not a faithful metric embedding. It is fair for the claim it
> makes — on-manifold vs off-manifold, a 4.8σ gap, backed by C2ST 1.000 vs
> 0.81 in the full 64 dimensions. It is **not** fair for reading off class
> structure: the four class centroids sit only 0.62σ apart here, so the
> classes overlap heavily in 2-D. See [`flow.gif`](#watch-the-transport-run)
> for that.

### What that looks like in signal space

![what the models generate](assets/fig_samples.png)

Every model that starts from an informative prior — quantum or classical —
reproduces the CSP spectral envelope and keeps the four classes apart.
Noise-initialized QuDDPM produces flat, structureless spectra. That visible
gap is the same thing the C2ST score measures (0.80 vs 0.98) — how well a
classifier can tell generated data from real, where 0.5 means it cannot and
1.0 means it always can, so lower is better. It is defined properly
[further down](#motion-is-not-progress).

## How it works

![method](assets/fig_method.png)

A trial becomes a **nonnegative amplitude vector**: CSP spatial filters, then
the 16 most class-discriminative rFFT bins per component, giving 64 numbers
on 6 qubits. Because the amplitudes stay nonnegative and the circuit is
real-orthogonal, generated states are read out from plain computational-basis
samples — **no tomography**.

One circuit does everything. Its rotation angles are
`θ + w·t + e_c`, so the flow time `t` and the class label `c` enter the
*same* 306 parameters; there is no per-class or per-step model. Each step is
a channel, not a unitary: an ancilla is measured and the outcome conditions
an `R_y` correction on the system. Training regresses the OT-paired
interpolant path with a branch-averaged fidelity loss, which stays
differentiable without sampling.

### How that differs from noise-initialized quantum diffusion

Panel (c) above is the short version. The full contrast:

![CQFM vs QuDDPM](assets/fig_compare.png)

The official QuDDPM we compare against trains a **fresh parameter set for
every one of the `T` steps**, and a whole separate model **per class** —
4 × 10 × 84 = 3360 parameters against CQFM's 306. Its entanglers are fixed
brickwork `CZ` gates, so none of that budget buys adaptive coupling. It also
starts every chain at a Haar-random state, and its output is complex, so
generation ends with a global-phase alignment that discards ~42% of the
state's energy. CQFM's real-orthogonal circuit with nonnegative amplitudes
has nothing to discard: `v_j = √p_j` straight off the counts.

This is the parameter-efficiency claim in one picture, and it is why the
depth sweep matters — a 2-layer CQFM still beats an 8-layer QuDDPM.

#### Motion is not progress

![QuDDPM vs CQFM generation](assets/compare.gif)

**How to read it.** All three rows take ten steps to the same target, and
the counter at the top is the step. *Left panels* — eight individual
generated trials of class 1 (colour) drawn over fourteen real held-out
trials (grey). The x-axis is the 64-dim encoding, four CSP components of 16
frequency bins each; the y-axis is amplitude. A model is doing well when its
coloured traces sit inside the grey band. *Right panels* — the C2ST score
after each step, with the 0.5 line marked. QuDDPM's chain is replayed from
`t=T` (noise) down to `t=0` and CQFM's runs `t=0 → T`, so "step k" means k
steps of generation done in every row.

The rows differ only in **how much the starting point already knows**, and
the first two are deliberately matched: neither QuDDPM's Haar state nor
CQFM's α=1 prior carries any class information, so both models have to build
class structure themselves. That pairing is the fair comparison. The third
row is the deployed setting, where the prior already knows the class.

<details>
<summary><b>What C2ST actually measures</b></summary>

<br>

**Classifier two-sample test.** Pool the generated samples with an equal
number of real ones, label each by which set it came from, and train a
classifier to tell the two apart — here logistic regression scored by
5-fold cross-validation, computed per class and averaged
([`cqfm_core.py`](src/cqfm_core.py), `c2st`). The reported number is that
classifier's accuracy:

| C2ST | what it means |
|---|---|
| **0.5** | chance — nothing distinguishes generated from real. The ideal. |
| **0.8** | separable, but the two sets genuinely overlap |
| **1.0** | trivially separable — every generated sample is identifiably fake |

**Lower is better.** It is a stricter test than comparing summary
statistics: a generator can match every class mean and still score 1.0, if
it gets the correlations between the 64 dimensions wrong. That is why a
model whose average spectrum looks plausible can still be caught.

</details>

| | movement per step | coherence | C2ST |
|---|---|---|---|
| QuDDPM (Haar) | 0.853 | **1.0** / 10 | 1.000 → 1.000 |
| CQFM (α=1) | 0.006 | **9.9** / 10 | 0.764 → **0.794** |
| CQFM (α=0) | 0.001 | **9.2** / 10 | 0.807 → 0.813 |

**Big motion is not progress.** QuDDPM's samples move `0.85` per step — on
unit-norm vectors, where the maximum possible distance is 2, that is close
to being resampled from scratch each time. But its *net* displacement after
all ten steps is also `0.85`: the steps cancel. That is the coherence
column — net displacement divided by mean per-step displacement, which
would be 10 if every step pushed the same way and 1 for a random walk that
goes nowhere. QuDDPM scores **1.0**. Ten steps of violent churn, zero net
progress, and C2ST pinned at `1.000` the whole way: a logistic regression
separates its output from real data perfectly at every single step.

**CQFM moves little, but every step agrees.** It scores **9.2–9.9 out of
10** on coherence — near-perfectly directed transport, just small. Given the
same handicap as QuDDPM (α=1, no class information at the start), it walks
C2ST from `0.764` to `0.794` while QuDDPM never leaves `1.000`. That middle
row is the only one where you can watch the circuit do work, and it is the
one that answers whether the quantum transport does anything at all.

**The bottom row is the honest caveat.** With a good prior the transport is
close to a no-op (`0.807 → 0.813`) — **the prior did the work**, which the
paper states plainly. The claim here is not "our transport beats theirs"; it
is that starting 0.85 away from the data and starting on top of it are not
the same problem, and that when CQFM *is* put at the same disadvantage, its
steps still go somewhere.

Regenerating this one needs the dataset and ~15 min to retrain QuDDPM
(`python make_anim_compare.py`); the trajectory is then cached.

### Watch the transport run

![flow animation](assets/flow.gif)

Ten steps, the same 306-parameter circuit, two different starting points.
One panel per class: solid is what the model generates, dotted is the real
held-out class it is aiming at.

**What the panels plot is the class *deviation*** — each class mean minus
the mean over all four classes — not the raw spectrum. All four classes
share a strong spectral envelope (peak amplitude ~0.31) while the part that
actually distinguishes them is at most ~0.09, so on a raw-amplitude axis the
four panels look identical and nothing appears to move. Subtracting the
shared envelope leaves the only thing the animation is about. For raw
spectra with the envelope, see the first figure above.

**Top row — the honest case.** With an informative prior each class already
sits on its target at step 0, and the ten steps barely move the separation
line. This is exactly why a plain class-conditional Gaussian ties CQFM at
the operating point, and why the paper says so out loud.

**Bottom row — where the circuit earns its keep.** Strip the class
information out of the prior and every class starts from the same
distribution: all four deviation curves start flat on zero and separation
starts near chance. The circuit then grows them toward their targets step
by step, purely through the class embedding `e_c` baked into its rotation
angles. A same-size classical velocity field (198 or 332 parameters) cannot
do this; it takes about twice the parameters to catch up. It also does not
get all the way back — compare the recovered curves against the α=0 row
above, and see the TSTR numbers in the table below.

<details>
<summary><b>Two variants that did not work</b> (kept in the repo as <code>cqfm_mvp*.py</code>)</summary>

<br>

- **A fixed CNOT ring** is a basis permutation. It destroys the
  near-identity initialization that small-step flows need — the per-step
  fidelity starts at ~0.02 instead of ~0.99 and training never recovers.
- **A unitary-only transport** preserves pairwise overlaps, so it provably
  cannot contract a spread ensemble into the narrow cone where real spectra
  live, and the MMD was unchanged after training. We originally read this as
  showing the ancilla measurement is essential. **It is not** — see the
  ablation below, which deletes the measurement and loses nothing. What the
  CNOT result above shows is real; what this one shows is narrower than we
  first claimed.

</details>

## What the experiments say

BCI Competition IV-2a, 9 subjects, 4-class motor imagery, `N` labelled
trials per class. Statistics are paired Wilcoxon with **subjects** as the
unit of analysis (`n`=9).

| comparison | result |
|---|---|
| vs. no augmentation | **+2.5** accuracy points, 9/9 subjects, `p`=.004 |
| vs. official QuDDPM (noise-initialized) | **+5.1** points, 9/9 subjects |
| vs. Haar-prior ablation (identical circuit) | **+5.4** points, 9/9 subjects |
| vs. tuned classical generators, operating point | **tie** — the prior does the work, and we say so |
| class-agnostic prior, 306 params vs 198 / 332 | **+8.5** / **+5.3** TSTR points |
| prior transferred from other subjects | **+7.2** TSTR over that prior alone, 9/9 |
| ...the same, vs size-matched classical FM | **+3.5** accuracy (9/9), **+4.4** TSTR (8/9) |
| ...but classical FM wins C2ST / LSD there | classical better in **8/9** and **9/9** — see below |
| circuit depth `L` ∈ {2,4,6,8} | **flat**; 2 layers beat an 8-layer QuDDPM at 17× lower cost |
| finite shots | 1024 shots indistinguishable from exact readout |

<table>
<tr>
<td width="50%"><img src="assets/fig_results.png" alt="fidelity vs labels and depth"></td>
<td width="50%"><img src="assets/fig_prior.png" alt="prior sensitivity and parameter sweep"></td>
</tr>
<tr>
<td><b>Left.</b> Informative-prior transport approaches the data distribution
as labels grow; noise-initialized transport stays almost perfectly
distinguishable. Fidelity does not move with circuit depth — capacity is not
the bottleneck, the starting point is.</td>
<td><b>Right.</b> Strip the class information out of the prior and the prior
alone collapses to chance. CQFM recovers it through its conditioning, beating
tuned classical FM at <i>both</i> parameter budgets that bracket its 306
(198 and 332). Classical catches up at about twice the size.</td>
</tr>
</table>

### The transferred-prior experiment

The α sweep above degrades the prior with a synthetic knob. The real
version: build the class prior from the **other eight subjects'** trials,
pushed through the target subject's own encoder. That prior is genuinely
misspecified — displaced by 1.3× the target's own between-class distance —
and it is what you would actually have for a new subject with 25 labelled
trials.

| | TSTR | accuracy | C2ST | LSD |
|---|---|---|---|---|
| the subject's own prior | .411 | .406 | .799 | 1.43 |
| transferred prior alone | .299 | .365 | .921 | 2.59 |
| + classical FM (332 params) | .327 | .360 | **.762** | **1.67** |
| + CQFM (306 params) | **.370** | **.396** | .851 | 2.24 |

CQFM recovers most of what the transfer costs: downstream accuracy lands
within **1.1 points** of having the subject's own prior, and that gap is not
significant (`p`=.098). Against the size-matched classical field it gains
+3.5 accuracy points (9/9 subjects) and +4.4 TSTR (8/9).

**But classical FM wins C2ST and LSD, in 8/9 and 9/9 subjects.** That is not
noise, and it needs an explanation rather than a footnote. Measuring class
separation scaled by within-class spread:

| | real | transferred prior | + classical FM | + CQFM |
|---|---|---|---|---|
| class separation ratio | 2.95 | 1.37 | 1.62 | **2.22** |

The classical field barely touches the class structure (1.37 → 1.62) — it
polishes the *marginal* appearance of the samples, which is exactly what
C2ST and LSD reward. CQFM pulls the classes apart (1.37 → 2.22, higher in
**9/9** subjects, `p`=.004), which costs some marginal fidelity and buys the
downstream accuracy. Reproduce with `run_crosssubj.py` then
`xs_class_separation.py`.

### The measured ancilla does nothing measurable

CQFM is a real-orthogonal circuit with a measured ancilla. Its edge over an
MLP velocity field could come from the **channel** (the genuinely quantum
part) or from the **parameterization** (`R_y` + ring-`CR_y`, near-identity
init, shared `θ + w·t + e_c` angles). Those are different claims, so we
tested them apart.

`run_ortho.py` deletes the ancilla and its measurement and changes nothing
else, leaving a class-conditional orthogonal flow. 135 configurations, 9
subjects × 5 seeds:

| α=1 (class-agnostic prior) | params | TSTR |
|---|---|---|
| prior only, no transport | — | .241 |
| classical MLP flow | 198 | .261 |
| classical MLP flow | 332 | .293 |
| **ablated flow, no measurement** | **252** | **.338** |
| **ablated flow, no measurement** | **336** | **.343** |
| CQFM, with the channel | 306 | .346 |

| transferred prior | params | TSTR |
|---|---|---|
| prior only | — | .299 |
| classical MLP flow | 332 | .327 |
| **ablated flow, no measurement** | **252** | **.369** |
| CQFM | 306 | .370 |

**The measurement buys nothing.** Every comparison against CQFM is within
noise — all four metrics, both regimes, both depths, win rates 4–6 of 9,
`p` ≥ .13 — and the ablated flow does it with *fewer* parameters (252 vs
306). The ancilla plus its 12 outcome-conditioned angles cost 54 parameters
for no measurable return.

**The parameterization is what pays.** That same ablated flow still beats
the tuned MLP field by **+7.7** TSTR at 198 params (9/9, `p`=.004) and
**+4.5** at 332 (7/9, `p`=.020). So the gain is an inductive bias that
happens to be expressible as a quantum circuit — not an effect of
measurement, and not a quantum advantage.

We ran this because a reader asked the right question: at 6+1 qubits CQFM
is classically simulable, so "quantum vs classical" is really "orthogonal
near-identity vs MLP". It was a fair question and the answer went against
the framing we had.

## Scope — what this repo does *not* claim

At 6+1 qubits every flow step is a stochastic mixture of two 64×64 orthogonal
maps, so the model is **classically simulable** and we claim **no quantum
computational advantage**. Results are simulation-based; the noise study
covers measurement shots and readout depolarization but not gate-level noise.
Downstream accuracies live in the 64-dim feature space and sit well below
full raw-signal EEG pipelines. The encoding is *not* invertible to raw EEG —
this is feature-space augmentation.

What the work does contribute: the model design, the encoding/readout
co-design, and controlled evidence about *where* generation quality actually
comes from.

## Quick start

```bash
git clone https://github.com/ChiShengChen/cqfm-icassp2027.git
cd cqfm-icassp2027
pip install -r requirements.txt
bash setup_external.sh          # clones the official QuDDPM baseline
```

**Every figure regenerates in under a minute, with no dataset and no
retraining** — all summary results are committed:

```bash
cd src
python make_figures.py        # Fig. 2  -> paper/fig_results.pdf
python make_fig_samples.py    # Fig. 3  -> paper/fig_samples.pdf
python make_fig_prior.py      # Fig. 4  -> paper/fig_prior.pdf
python analyze_bracket.py     # the 198 / 306 / 332 bracket numbers
```

Rebuild the paper with
`cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main`.

## Data

**BCI Competition IV dataset 2a** is free for research use with citation but
is **not redistributable**, so it is not in this repository. Get it from
[bbci.de](https://www.bbci.de/competition/iv/) (or via
[MOABB](https://neurotechx.github.io/moabb/) as `BNCI2014-001`) and lay it out as

```
data/BCICIV_2a_mat/
  BCIC_S01_T.mat   BCIC_S01_E.mat      # session T = train, E = held out
  ...
  BCIC_S09_T.mat   BCIC_S09_E.mat
```

Each file holds `x_train`/`y_train` or `x_test`/`y_test`, shaped
`(288, 22, 562)`. Elsewhere? `export CQFM_DATA=/your/path`.

> Our `.mat` files were pre-epoched by a third party (562 samples at 250 Hz).
> Epoching the raw GDF yourself shifts the absolute numbers slightly. Every
> comparison in the paper is within-pipeline, so the conclusions do not
> depend on it.

<details>
<summary><b>Running the experiments from scratch</b> (needs the dataset)</summary>

<br>

Wall-clock for 14 worker processes on a 24-core CPU. Everything is CPU-only.
Each runner writes one JSON per configuration and skips finished ones, so an
interrupted run resumes by re-issuing the same command.

| step | command | produces | time |
|---|---|---|---|
| encoding sanity | `python e1_encoding_sanity.py`<br>`python e1b_csp_sanity.py` | choice of encoding | minutes |
| main grid | `python run_e2e3_v2.py --workers 14` | Table 1 quantum rows, Fig. 2a | ~4 h |
| depth sweep | `python run_e4.py --workers 14` | Fig. 2b | ~2 h |
| classical baselines | `python run_classical.py --workers 14` | Table 1 classical rows | ~1 h |
| tuned classical | `python run_cfm_tuned.py` | Table 1 tuned cFM rows | ~1 h |
| prior sensitivity | `python run_prior_sens.py --workers 14` | Fig. 4a | ~25 min |
| classical FM sweep | `python run_cfm_sweep.py --workers 14` | Fig. 4b | ~45 min |
| 198-param bracket | `python run_cfm_h1.py --workers 14` | Fig. 4b lower bracket | ~10 min |
| MLP re-evaluation | `python reeval_mlp.py` | Table 1 accuracies | minutes |
| other classifiers | `python reeval_classifiers.py` | shrinkage LDA / RBF-SVM / linear SVM / logistic regression on the same samples (review response) | minutes |
| shots / readout noise | `python e5_shots.py` | §3 "Finite shots" | minutes |
| transferred prior | `python run_crosssubj.py --workers 3` | §3 "Transferred priors" | ~2 h |
| its class geometry | `python xs_class_separation.py --workers 3` | the 2.95 / 1.37 / 1.62 / 2.22 figures | ~40 min |
| measurement ablation | `python run_ortho.py --workers 3` | §3 "What the quantum channel contributes" | ~2.5 h |

The last three default to 3 workers, not 14: they were run on a shared
machine under `nice -n 19`. Raise it only if the box is idle.

</details>

## Layout

```
src/
  config.py              all paths; override with CQFM_DATA / CQFM_RESULTS
  cqfm_core.py           encoder, priors, the CQFM model, metrics
  quddpm_baseline.py     adapter around the official QuDDPM
  tf_stub.py             see note below
  run_*.py               experiment runners
  make_fig_*.py          figure generation
  make_anim_flow.py      flow.gif     (needs the dataset)
  make_anim_compare.py   compare.gif  (needs the dataset + ~15 min QuDDPM)
  make_anim_manifold.py  manifold.gif (reuses the two caches above)
  cqfm_mvp*.py           the two failed variants described above
results/                 committed summaries — enough to redraw everything
paper/                   LaTeX sources and generated figures
assets/                  PNGs and GIFs used by this README
```

<details>
<summary><b>Why <code>tf_stub.py</code> exists</b></summary>

<br>

`tensorcircuit` imports TensorFlow eagerly even when only its PyTorch backend
is used. On our machine that TensorFlow install was broken (a protobuf
conflict), so `tf_stub.py` puts a `MagicMock` in `sys.modules` *before*
`tensorcircuit` is imported. It is safe here because the QuDDPM baseline only
ever touches the PyTorch backend. If your TensorFlow works, importing it is a
harmless no-op — drop the import if you prefer.

</details>

## Not included

- **Generated-sample archives.** `run_e2e3_v2.py` writes one ~800 KB `.npz`
  per configuration (146 MB total). Only `results/e2e3_v2/gen_s9_n25_seed0.npz`
  is committed — the one `make_fig_samples.py` needs. Re-running the main grid
  recreates the rest.
- **The dataset** (above).
- **`external/QuantGenMdl`** — cloned by `setup_external.sh` so it keeps its
  own history and licence.

## Licence

Code in `src/` is MIT (see [LICENSE](LICENSE)). `paper/spconf.sty` and
`paper/IEEEbib.bst` are IEEE Signal Processing Society files from the ICASSP
author kit and are not covered by it. The dataset has its own terms.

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

Please also cite the two works this builds directly on:
**quantum flow matching** (Cui, Zhang & Tang, *PRX Intelligence*,
[arXiv:2508.12413](https://arxiv.org/abs/2508.12413)) and
**QuDDPM** (Zhang, Xu, Chen & Zhuang, *Phys. Rev. Lett.* **132**, 100602, 2024).
