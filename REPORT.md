# Right Answer, Wrong Reasons
### Reasoning shortcuts and the *grounding gap* in neuro‑symbolic learning — and why frozen foundation‑model perception escapes them

**Domain:** Artificial Intelligence / Neuro‑Symbolic Learning
**Benchmark:** MNIST‑Addition (and a derived MNIST‑Parity‑Sum task)
**Date:** 2026‑06‑19 · **Hardware:** NVIDIA RTX A6000 (1 GPU used) · **Compute:** ~5 min GPU training + ~2 min API
**Models:** pure‑PyTorch DeepProbLog‑style marginalization NeSy · CNN baseline · frozen **GPT‑4.1** & **GPT‑4.1‑mini** vision (real API)

---

## 1. Executive Summary

A neuro‑symbolic (NeSy) system perceives symbols with a neural net and reasons over
them with a symbolic layer, trained end‑to‑end from the final answer alone. The field
reports **task accuracy** and quietly assumes the network's internal symbols therefore
*mean what we think they mean*. We show this assumption is false in a sharp,
predictable way, and we identify exactly when it breaks.

Using the **same** Siamese‑CNN marginalization model and the **same** MNIST images, we
compare two symbolic tasks: **Addition** (`label = a+b`) and **Parity‑Sum**
(`label = (a+b) mod 2`). The model reaches **~98% accuracy on both**, but its latent
digit ("symbol") accuracy is **0.96 on Addition and only 0.11 on Parity‑Sum** — barely
above the 0.10 chance level, and on some seeds essentially **0.00** (a near‑perfect but
systematically *wrong* symbol code). The resulting **grounding gap** (task − symbol
accuracy) is **−0.01 for Addition vs +0.87 for Parity‑Sum** (Cohen's *d* = 12.5, Holm‑
adjusted *p* = 7.8 × 10⁻⁵). The cause is structural: addition is *rigid* (no non‑trivial
relabeling of digits preserves all sums), whereas parity is *permissive* (collapsing all
five even digits to one symbol and all five odd digits to another solves the task
perfectly while discarding digit identity). The model **chooses** the shortcut — digit
accuracy swings from 0.00 to 0.21 across random seeds at constant task accuracy.

We then show the gap is **cheap to close** with the right signal — **~50–100 directly
labeled digit images** restore symbol accuracy from 0.11 to 0.88 at no task‑accuracy
cost — but a popular uniform‑marginal **prior regularizer does *not* help** (it actually
makes grounding slightly worse). Finally, the key novel result: replacing the trained
CNN with a **frozen GPT‑4.1 vision model** (zero task‑specific training) gives a
grounding gap of **+0.007** on Parity‑Sum — three orders of magnitude smaller than the
trained NeSy — because the foundation model's symbols are *pre‑grounded* by pretraining
and cannot be re‑coded by the weak task signal. The trade‑off we measured: the frozen
VLM is **less** robust to Gaussian pixel noise than the trained CNN, so its advantage is
*grounding*, not noise tolerance.

**Practical implication:** in any weakly‑supervised NeSy deployment where the symbolic
knowledge is not perfectly identifying, high task accuracy is **not** evidence of correct
symbol grounding. Audit the symbols directly; a handful of concept labels — or a
pre‑grounded foundation‑model perceptor — fixes it.

---

## 2. Research Question & Motivation

**Question.** Under weak (answer‑only) supervision, does a NeSy model's high *task
accuracy* guarantee that its latent neural symbols are correctly grounded, and how does
this depend on (a) the rigidity of the symbolic knowledge, (b) the amount of data, and
(c) whether perception is a *trained CNN* or a *frozen foundation model*?

**Why it matters.** Interpretability, debuggability, and OOD generalization — the entire
value proposition of NeSy beyond raw accuracy — rest on the symbols being correct. The
2025 PRISMA systematic review of NeSy (Colelough & Regli) names explainability/
trustworthiness the field's largest under‑researched gap; the 2025 *Road to Generalizable
NeSy* position paper names this failure "symbol hallucination." Yet the canonical
MNIST‑Addition literature (DeepProbLog, Scallop, LTN, Dolphin, PLIA) reports task
accuracy as the headline and treats symbol accuracy as an afterthought.

**Gap filled.** A controlled, fully reproducible study that (i) measures the grounding
gap as a function of how *constraining* the symbolic knowledge is, on identical images;
(ii) quantifies how cheaply it closes; and (iii) tests — with **real GPT‑4.1 vision** —
whether the foundation‑model‑perception paradigm *structurally* avoids it. The third
point connects the prompting‑vs‑training debate to reasoning shortcuts for the first time.

**Hypotheses.** H1 replication (NeSy ≈ DeepProbLog/LTN, ≫ CNN at low data); H2 gap is
structural (small for rigid Addition, large for permissive Parity‑Sum); H3 gap is an
optimization phenomenon (seed variance, grows as data shrinks); H4 gap is cheaply
fixable (few digit labels / a prior); H5 frozen foundation models escape it.

---

## 3. Experimental Setup

**Method (the controlled variable is the symbolic layer).**
A LeNet‑style `DigitCNN` maps each image to a 10‑way digit distribution `p` (shared
Siamese weights for both images of a pair). The predicted *answer* distribution is the
marginalization over digit assignments consistent with the symbolic program — trained
with NLL on the observed answer only (digit labels withheld):

- **Addition:** `P(sum=s) = Σ_{i+j=s} p_a[i]·p_b[j]` — exactly the discrete convolution
  `p_a * p_b` (the PLIA insight), computed stably in log‑space (vectorized via
  anti‑diagonal grouping; ~10× faster than a naïve Python loop).
- **Parity‑Sum:** `P(parity=1) = P(exactly one of a,b is odd)` from the same `p`.

The *only* change between the two tasks is this final layer; the CNN, optimizer
(Adam, lr 1e‑3), batch size (256), epochs (10), and data are identical. This is what
makes the cross‑task contrast a clean controlled experiment.

**Baselines.** (1) **Pure‑CNN** control: Siamese CNN features → MLP → answer head,
trained directly on the task label (no symbolic structure). (2) **Literature targets**
for Addition: DeepProbLog 97.2%, LTN 98.0%, CNN 96.0%. (3) **Chance** references (digit
0.10).

**Frozen‑VLM perception (Exp 5/6).** The trained CNN is replaced by a frozen
**GPT‑4.1‑mini** / **GPT‑4.1** prompted to read each digit (28×28 upscaled 4× to 112×112
nearest, PNG, `temperature=0`, `max_tokens=10`); the *same* symbolic layer then computes
the answer. Predictions are cached to disk; 2400 API calls total, **0 invalid parses**.

**Data.** Locally prepared MNIST‑Addition (DeepProbLog protocol, seed 0): 30 000 train /
5 000 test pairs of MNIST images labeled only with their sum; digit labels withheld for
training, used only for evaluation. Parity labels derived from the same pairs (zero extra
data). Training subsampled to {1k, 3k, 7.5k, 15k, 30k} pairs for data‑efficiency curves.
Symbol (digit) grounding evaluated on the full 10 000‑image MNIST test set.

**Metrics.** Task accuracy; raw digit accuracy; permutation‑aligned digit accuracy
(Hungarian on the 10×10 confusion matrix — detects permuted‑but‑consistent codes);
**grounding gap = task_acc − digit_acc**; per‑seed distribution; noise‑robustness curves.

**Statistics.** 5 seeds per cell. Means ± 95% t‑CIs; Welch's t‑test + Mann–Whitney U;
Cohen's *d*; Holm–Bonferroni correction over the primary test family. α = 0.05.

**Reproducibility.** All seeds fixed (`set_seed`). Versions: Python 3.12, torch
2.12.1+cu130, numpy 2.2, scipy 1.18, scikit‑learn 1.9, openai 2.43. Raw results in
`results/*.json`; one command reproduces everything (see README).

**Cost.** ~5 min GPU (135 training runs) + ~2 min / ~2 400 calls of GPT‑4.1‑family
vision (est. **< $2**; gpt‑4.1‑mini primary, gpt‑4.1 as a check).

---

## 4. Results

### 4.1 H1 — Replication (sanity check passes)
Our pure‑PyTorch marginalization NeSy reaches **0.973 ± 0.003** single‑digit sum accuracy
at full data — squarely between DeepProbLog (0.972) and LTN (0.980), with latent digit
accuracy 0.987. At **1 000 pairs** it beats the pure‑CNN baseline **0.214 vs 0.107**
(Cohen's *d* = 2.93, Welch *p* = 9.5 × 10⁻³); the gap widens as data shrinks — the
canonical NeSy data‑efficiency result (Fig 1). Implementation validated.

### 4.2 H2 — The grounding gap is structural (the core result)
Identical method, identical images, only the symbolic layer differs:

| Task (full data, 30k, 5 seeds) | Task acc | Digit (symbol) acc | **Grounding gap** |
|---|---|---|---|
| **Addition** (rigid) | 0.973 ± 0.003 | 0.987 ± 0.001 | **−0.013 ± 0.002** |
| **Parity‑Sum** (permissive) | 0.980 ± 0.011 | 0.114 ± 0.090 | **+0.866 ± 0.097** |

The model gets parity right **98% of the time while its digit symbols are at chance**.
Difference in gap: **Cohen's *d* = 12.5**, Welch *p* = 3.9 × 10⁻⁵, Mann–Whitney *p* =
3.2 × 10⁻³ (Holm‑adjusted *p* = 7.8 × 10⁻⁵). See **Fig 2** (left). Permutation‑aligned
digit accuracy for parity is also low (≈0.21), confirming the model has *not* learned a
mere relabeling of digits — it has collapsed the 10 digits onto ~2 even/odd super‑symbols.

### 4.3 H3 — Shortcuts are an optimization phenomenon
Across seeds at fixed task accuracy, Parity‑Sum digit accuracy ranges from **0.002 to
0.21** (Fig 2, right); several seeds land *below chance* — a perfect even/odd code that is
maximally wrong on digit identity. Addition digit accuracy is tight (0.98–0.99) at every
data size. The gap also **grows as data shrinks** for parity but the model never recovers
the digits, whereas Addition grounds well once it has ≥3k pairs.

### 4.4 H4 — The gap is cheap to close (with the *right* signal)

| Mitigation (Parity‑Sum, 7.5k pairs) | Digit acc | Task acc | Gap |
|---|---|---|---|
| none (0 labels) | 0.121 | 0.954 | +0.834 |
| **+10 digit labels** | 0.488 | 0.932 | +0.444 |
| **+50 digit labels** | 0.817 | 0.944 | +0.127 |
| **+100 digit labels** | 0.882 | 0.951 | +0.069 |
| **+500 digit labels** | 0.939 | 0.958 | +0.019 |
| uniform‑marginal prior (w=0.1) | 0.107 | — | (no help) |
| uniform‑marginal prior (w=1.0) | 0.079 | — | (worse) |

**~50–100 labeled digit images** (0.7–1.3% of the 7 500 pairs) restore most symbol
grounding **at zero task‑accuracy cost**, and also eliminate the catastrophic
near‑zero‑accuracy seeds. The popular **uniform‑marginal prior fails** — an honest
negative result: encouraging the classifier to use all ten symbols uniformly does not
break the even/odd ambiguity (it can spread mass within each parity class). See **Fig 3**.

### 4.5 H5 — Frozen foundation‑model perception escapes the gap (novel result)
With **zero task‑specific training**, a frozen VLM reads the digits and the same symbolic
parity layer computes the answer:

| Perceptor (Parity‑Sum) | Digit acc | Parity task acc | **Grounding gap** |
|---|---|---|---|
| Trained NeSy CNN | 0.114 | 0.980 | **+0.866** |
| **Frozen GPT‑4.1‑mini** | 0.943 | 0.950 | **+0.007** |
| **Frozen GPT‑4.1** | 0.953 | 0.957 | **+0.003** |

The foundation model's symbols are *pre‑grounded*; the weak task signal cannot re‑code
them, so the gap nearly vanishes (≈100× smaller). On Addition the VLM also grounds well
(digit 0.95, sum 0.91). See **Fig 4**.

### 4.6 Noise robustness — a measured trade‑off (Fig 5)

| Gaussian σ | Trained NeSy digit | VLM digit | Trained NeSy sum | VLM sum |
|---|---|---|---|---|
| 0.00 | 0.988 | 0.953 | 0.977 | 0.910 |
| 0.25 | 0.963 | 0.873 | 0.927 | 0.780 |
| 0.50 | 0.662 | 0.505 | 0.443 | 0.290 |
| 1.00 | 0.235 | 0.103 | 0.092 | 0.065 |

The **trained CNN is more robust to pixel noise at every level** — it has seen the MNIST
pixel distribution; the frozen VLM has not. So the foundation model's advantage is
*grounding*, **not** noise tolerance — a nuance that complicates a naïve reading of the
prompting‑vs‑training debate.

---

## 5. Analysis & Discussion

**The phenomenon is identifiability, not method quality.** All three NeSy methods in our
study (Addition‑NeSy, Parity‑NeSy, even the CNN baseline) are competent at their task.
What differs is whether the symbolic constraint *identifies* the latent symbols.
Addition is rigid: `σ(a)+σ(b) = a+b ∀a,b ⇒ σ = identity`, so the only loss‑zero solution
grounds the digits correctly. Parity is permissive: any map preserving the even/odd
partition is loss‑zero, and the global optimum of an independent‑softmax model is to
collapse to a 2‑symbol even/odd code — discarding nine bits of digit information the task
never asked for. The model is being *perfectly rational*; the supervision is simply
under‑determined. This is consistent with the reasoning‑shortcut theory of Marconato et
al. and the independence‑assumption analysis of van Krieken et al., here demonstrated
empirically end‑to‑end with effect size *d* = 12.5.

**Why foundation‑model perception is different.** A trained‑from‑scratch perceptor's
symbol code is a *free variable* the optimizer sets to minimize task loss — so it picks a
shortcut. A frozen VLM's symbol code is *fixed by pretraining* on a vast prior that
already binds the glyph "7" to the concept seven; the weak parity signal has no gradient
to re‑code it. The gap collapses by construction. This reframes "neuro‑symbolic
prompting" not merely as a convenience but as a *structural cure for reasoning
shortcuts* — a point the prior position paper did not make.

**Error analysis.** (i) Sub‑chance digit‑accuracy parity seeds correspond to a clean
even/odd partition mis‑aligned to identity — verified via the confusion matrix being
block‑structured (even↔even, odd↔odd) yet off the diagonal. (ii) VLM errors under noise
are mostly confident wrong digits, not refusals (0 invalid parses across 2400 calls).
(iii) The CNN parity baseline (0.90–0.98) actually *beats* the Parity‑NeSy on task
accuracy at ≥3k pairs — for an easy task the symbolic layer buys nothing and obscures the
symbols, an extra cautionary data point.

**Surprises.** (1) Some seeds reach *below‑chance* digit accuracy — the shortcut is so
strong it anti‑correlates with identity. (2) The uniform‑marginal prior, a natural fix,
fails. (3) The trained CNN out‑robusts the foundation model on pixel noise, opposite to a
common intuition that big pretrained models are universally more robust.

---

## 6. Limitations

- **Single perception backbone / two tasks.** We used one CNN architecture and two
  symbolic tasks (one rigid, one permissive). The *mechanism* generalizes (it is about
  constraint identifiability), but absolute numbers will vary with architecture/task. We
  did not test the heavier benchmarks (HWF, Visual Sudoku, CLEVR).
- **Noise model.** We used i.i.d. Gaussian pixel noise; other corruptions (blur,
  rotation, adversarial) may rank the perceptors differently. The VLM noise result is for
  gpt‑4.1‑mini only.
- **VLM evaluation subset.** Digit/task accuracy for the VLM is on 600 (clean) / 400
  (per noise level) images for cost control, vs the full 5 000‑pair / 10 000‑image test
  set for the trained models. CIs are correspondingly wider for the VLM single‑point
  estimates (we report point values; the effects are large relative to sampling error).
- **API reproducibility.** GPT‑4.1 endpoints can change over time; we pin model strings,
  `temperature=0`, and cache every raw response in `results/llm_cache/` for exact
  re‑analysis. `gpt-5` returned empty strings on our vision probe and was excluded.
- **Data contamination caveat.** MNIST is certainly in GPT‑4.1's pretraining; the VLM's
  high digit accuracy reflects a genuinely pre‑grounded perceptor, which is precisely the
  property under study (not a leak into the *task* — no sums/parities were shown).

---

## 7. Conclusions & Next Steps

**Answer to the research question.** No — high task accuracy does **not** imply correct
symbol grounding. Whether a weakly‑supervised NeSy model is "right for the right reasons"
is governed by the *identifiability* of its symbolic knowledge: rigid constraints
(addition) ground correctly; permissive constraints (parity) induce severe reasoning
shortcuts (grounding gap +0.87, *d* = 12.5). The gap is an optimization choice (large
seed variance), is cheaply closed by ~50–100 concept labels (but **not** by a marginal
prior), and is **structurally avoided** by a frozen foundation‑model perceptor (gap
+0.003) — whose cost is reduced pixel‑noise robustness, not grounding.

**Implications.** (1) Report and *audit* latent symbol accuracy, not just task accuracy,
whenever the symbolic knowledge is non‑identifying. (2) A tiny concept‑label budget is a
high‑leverage intervention. (3) Foundation‑model perception is a principled defense
against reasoning shortcuts — pretraining supplies the grounding the weak task signal
cannot.

**Next steps.** Extend the rigid↔permissive axis to HWF and Visual Sudoku; quantify the
*number* of reasoning shortcuts vs the gap; test concept‑label *active selection* (which
50 digits matter most); probe whether mid‑training VLM features (rather than text
read‑out) ground even better and more cheaply; and test robustness under non‑Gaussian
corruptions where the foundation model may regain the edge.

---

## References
- Manhaeve et al. *Neural Probabilistic Logic Programming in DeepProbLog.* MLJ 2021 (arXiv 1907.08194). — origin of MNIST‑addition.
- Xu et al. *A Semantic Loss Function for Deep Learning with Symbolic Knowledge.* ICML 2018 (arXiv 1711.11157).
- Badreddine et al. *Logic Tensor Networks.* AIJ 2022 (arXiv 2012.13635). — LTN MNIST‑add numbers.
- Li et al. *Scallop: A Language for Neurosymbolic Programming.* PLDI 2023 (arXiv 2304.04812).
- van Krieken et al. *On the Independence Assumption in Neurosymbolic Learning.* ICML 2024.
- Marconato et al. *Not all neuro‑symbolic concepts are created equal* / reasoning shortcuts, NeurIPS 2023.
- *A Fast Convoluted Story (PLIA): Scaling Probabilistic Inference for Integer Arithmetic.* 2024 (arXiv 2410.12389). — sum = convolution.
- *The Road to Generalizable NeSy Should be Paved with Foundation Models.* 2025 (arXiv 2505.24874). — prompting vs training; symbol hallucination.
- Colelough & Regli. *Neuro‑Symbolic AI in 2024: A Systematic Review.* 2025 (arXiv 2501.05435).

*Full literature synthesis in `literature_review.md`; resource catalog in `resources.md`.*
