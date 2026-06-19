# Research Plan — *Right Answer, Wrong Reasons*

**Neural-Symbolic Learning: Reasoning Shortcuts and the Grounding Gap, and Why
Frozen Foundation-Model Perception Escapes Them**

Date: 2026-06-19 · Domain: Artificial Intelligence (Neuro-Symbolic)

---

## Motivation & Novelty Assessment

### Why This Research Matters
Neuro-symbolic (NeSy) systems are sold on a promise: a neural network *perceives*
symbols, a symbolic layer *reasons* over them, and training end-to-end from the
final answer alone (weak supervision) yields a model that is both accurate **and
interpretable** — its internal symbols mean what we think they mean. If that second
property fails — if the model gets the right answer for the *wrong reasons* — then
the interpretability, debuggability, and out-of-distribution promises of NeSy
evaporate while the headline accuracy looks fine. This failure mode ("reasoning
shortcuts" / "symbol hallucination") is exactly what the 2025 systematic review
(Colelough & Regli) flags as the field's biggest under-researched gap
(explainability/trustworthiness), and what the 2025 *Road to Generalizable NeSy*
position paper names "symbol hallucination."

### Gap in Existing Work
The standard MNIST-addition literature (DeepProbLog, Scallop, LTN, Dolphin, PLIA)
reports **task accuracy** (and sometimes latent digit accuracy) but treats the two
as interchangeable proxies for "the method works." Almost no reproducible,
side-by-side study (a) **measures the grounding gap directly** as a function of how
*constraining* the symbolic knowledge is, (b) shows how cheaply it can be closed,
and (c) asks whether the *foundation-model perception* paradigm — using a frozen,
pre-grounded VLM instead of a trained CNN — **structurally avoids** the gap. The
*Road to Generalizable* paper raises the prompting-vs-training question but does not
connect it to reasoning shortcuts. We close that loop with **real GPT-4.1 vision**.

### Our Novel Contribution
A controlled, fully-reproducible demonstration that **"right answer, wrong reasons"
in NeSy is governed by how rigid the symbolic knowledge is**, not by the method
quality — contrasting two tasks built from the *same* MNIST images:
1. **MNIST-Addition** (`label = a + b`, 0..18): addition is *rigid* (no non-trivial
   label relabeling preserves all sums) ⇒ small grounding gap, good symbol grounding.
2. **MNIST-Parity-Sum** (`label = (a + b) mod 2`): parity is *permissive* (any
   even↔even / odd↔odd relabeling preserves all labels; collapsing all 5 evens→one
   symbol and 5 odds→another is a perfect-task, near-chance-digit solution) ⇒ a
   **guaranteed, severe** reasoning shortcut.

We then show (i) the gap **widens as supervision shrinks** and **varies across
seeds** (optimization *chooses* shortcuts); (ii) **a handful of digit labels or a
marginal-distribution prior closes it** at negligible task-accuracy cost; and
(iii) a **frozen GPT-4.1 vision perception module has a near-zero grounding gap on
both tasks** because its symbols are pre-grounded by pretraining — and we test the
*Road to Generalizable* robustness claim under input noise with real models.

### Experiment Justification
- **Exp 1 — Data-efficiency replication (sanity / grounding the study in the lit).**
  Needed to confirm our pure-PyTorch marginalization NeSy reproduces the canonical
  DeepProbLog/LTN result (~97–98% sum acc, large NeSy≫CNN gap at low data) before we
  make any novel claim. Establishes that our implementation is correct.
- **Exp 2 — The grounding gap across tasks (the core phenomenon).** Needed to show
  the central claim: identical method + images, but Addition grounds and Parity-Sum
  does not. This is the experiment that demonstrates "right answer, wrong reasons"
  is real and predictable from the symbolic structure.
- **Exp 3 — Seed variance & data dependence of the gap.** Needed to show shortcuts
  are an *optimization/identifiability* phenomenon (different seeds → different
  groundings at equal task accuracy), not a fluke.
- **Exp 4 — Mitigations.** Needed to show the gap is *actionable*: minimal digit
  supervision and/or a concept prior restores grounding. Quantifies "how cheap."
- **Exp 5 — Frozen foundation-model perception (real GPT-4.1).** Needed to test the
  novel structural claim: a pre-grounded VLM perception module avoids the gap by
  construction, on both tasks, with zero task-specific training.
- **Exp 6 — Noise robustness (trained NeSy vs frozen VLM).** Needed to test the
  *Road to Generalizable* claim with real models: which perception degrades more
  gracefully under input corruption.

---

## Research Question
Under weak (answer-only) supervision, does a neuro-symbolic model's high **task
accuracy** guarantee that its latent neural symbols are correctly **grounded**, and
how does this depend on (a) the rigidity of the symbolic knowledge, (b) the amount
of data/supervision, and (c) whether the perception module is a *trained CNN* versus
a *frozen foundation model*?

## Hypothesis Decomposition
- **H1 (replication).** Pure-PyTorch marginalization NeSy ≈ DeepProbLog/LTN on
  MNIST-Addition (~97–98% sum acc at full data) and ≫ pure-CNN baseline at low data.
- **H2 (gap exists & is structural).** Grounding gap (task_acc − digit_acc) is
  *small* for Addition (rigid) but *large* for Parity-Sum (permissive), for the
  identical method — high parity accuracy with near-chance digit accuracy.
- **H3 (gap is an optimization phenomenon).** On Parity-Sum, digit accuracy varies
  substantially across random seeds at near-constant task accuracy; the gap grows as
  training data shrinks.
- **H4 (gap is cheaply fixable).** Adding *k* labeled digits (small k) or a uniform
  marginal-distribution prior on the digit classifier restores digit accuracy with
  little/no task-accuracy loss; we report the minimal k.
- **H5 (foundation models escape it).** A frozen GPT-4.1 vision perception module
  has a near-zero grounding gap on *both* tasks (high digit AND task accuracy) with
  zero task training, and degrades more gracefully than trained NeSy under noise.

## Proposed Methodology

### Approach
Reimplement the DeepProbLog marginalization objective in pure PyTorch (no
PySDD/Rust/clingo): a Siamese CNN maps each image to a 10-way digit distribution
`p`, and the predicted answer distribution is obtained by marginalizing over digit
assignments consistent with the symbolic program. For addition this is exactly the
**discrete convolution** `P(sum) = p_a * p_b` (the PLIA insight); for parity-sum it
is `P(parity=1) = Σ_{i+j odd} p_a[i] p_b[j]`. Train with NLL on the observed answer.
The *same* CNN + the *same* training recipe is used for both tasks — only the
symbolic marginalization layer changes — which is what makes the cross-task contrast
a clean controlled experiment.

For Exp 5/6 we replace the trained CNN with a **frozen GPT-4.1 / GPT-4.1-mini vision
model** prompted to read each digit; the *same* symbolic layer then computes the
answer (this is "neuro-symbolic prompting").

### Experimental Steps
1. Data pipeline: load MNIST + the prepared index-based addition pairs; derive
   parity-sum labels from the same pairs (zero extra data). Subsample train pairs to
   {1k, 3k, 7.5k, 15k, 30k} for data-efficiency curves.
2. Models: `DigitCNN` (LeNet-style); `MarginalizationNeSy` (Siamese CNN + conv/parity
   marginalize); `CNNSumBaseline` (Siamese CNN features → MLP → 19-way / 2-way head).
3. Train + evaluate: report **task accuracy**, **raw digit accuracy**,
   **permutation-aligned digit accuracy** (Hungarian on the 10×10 confusion matrix),
   and **grounding gap**. Multiple seeds.
4. Mitigations (Parity-Sum): (a) k∈{0,10,50,100,500} labeled digits added to the
   loss; (b) marginal-prior regularizer (KL of batch-mean prediction to uniform).
5. Frozen-VLM perception: classify a fixed random subset of N test images once
   (cached to disk), compute digit accuracy + task accuracy on pairs drawn from that
   subset, for both tasks, for gpt-4.1-mini and gpt-4.1.
6. Noise robustness: add Gaussian noise σ∈{0,0.25,0.5,1.0} to test images; compare
   sum-accuracy degradation of trained NeSy vs frozen VLM.

### Baselines
- **Pure-CNN sum/parity classifier** (the non-symbolic control).
- **DeepProbLog / LTN literature numbers** for Addition (external reference targets).
- **Permutation-aligned digit accuracy** and **chance** (10% digit; majority-class
  task) as references for the grounding analysis.

### Evaluation Metrics
- *Task accuracy* (sum 0..18 / parity) — primary task metric.
- *Digit accuracy* (raw and permutation-aligned) — latent symbol grounding.
- *Grounding gap* = task_acc − raw digit_acc — the headline quantity.
- *Per-seed distribution* of digit accuracy (variance = shortcut signature).
- *Noise-robustness curve* (task acc vs σ).
- *Cost*: API tokens/$ for the VLM conditions.

### Statistical Analysis Plan
- ≥5 seeds per cell; report mean ± std and 95% CIs (t-based).
- Welch's t-test (and non-parametric Mann–Whitney U as robustness check) for
  Addition-vs-Parity grounding gap and for NeSy-vs-baseline task accuracy.
- Cohen's d effect sizes for the key contrasts.
- Significance level α = 0.05; note multiple-comparison context (Holm correction on
  the family of primary tests).

## Expected Outcomes
H1: NeSy reaches ~97–98% sum acc, dominates CNN at 1k pairs. H2: Addition gap ≈
a few %, Parity-Sum gap ≈ 40–50% (parity ~95%+, digit ~20–55%). H3: Parity-Sum
digit accuracy std across seeds ≫ Addition's; gap grows as data shrinks. H4: ~50–100
digit labels (or the prior) restore most digit accuracy. H5: VLM digit acc 0.85–0.97
with ≈0 gap on both tasks; more graceful noise degradation than trained NeSy in some
regime. Refutation: if Parity-Sum also grounds well, or VLM shows a large gap, H2/H5
are wrong.

## Timeline and Milestones
- Setup + data EDA: 15 min · Implementation (models/train/eval): 45 min ·
  Exp 1–4 (GPU training, all seeds): 45 min · Exp 5–6 (VLM, cached): 30 min ·
  Analysis + figures: 30 min · REPORT/README: 25 min. Buffer ~25%.

## Potential Challenges
- *Shortcuts may not appear in Addition* — expected and desired (it's the rigid
  control). The contrast is the point.
- *Optimization instability* (LTN reports ~1/5 stuck runs) — mitigated by ≥5 seeds
  and reporting the full distribution rather than best run.
- *VLM cost/latency* — bounded by classifying a fixed subset once, cached to disk;
  concurrency via thread pool; cheap `gpt-4.1-mini` as primary, `gpt-4.1` as a check.
- *Digit-label permutation symmetry* — handled by Hungarian alignment.
- *gpt-5 returned empty in a vision probe* → use gpt-4.1 family (verified working).

## Success Criteria
- H1 replication within a few points of literature numbers.
- A statistically significant, large grounding-gap difference between Addition and
  Parity-Sum (the core result).
- A demonstrated mitigation that restores grounding.
- A real-VLM perception result quantifying its grounding gap and noise robustness.
- Reproducible code, saved raw results, and figures; honest reporting of any
  hypothesis that fails.
