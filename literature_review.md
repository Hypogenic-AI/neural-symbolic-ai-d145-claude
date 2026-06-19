# Literature Review: Neural-Symbolic Learning

**Research hypothesis.** Investigate novel approaches to neural-symbolic learning
that combine neural networks with symbolic reasoning to achieve improved
performance or capabilities.

**Scope of this review.** 14 papers (9 core methods, 5 surveys/position papers),
selected to converge on a *tractable, reproducible* experimental target. All core
methods are evaluated — directly or by close analogue — on the **MNIST-addition**
benchmark, the canonical neuro-symbolic (NeSy) task introduced by DeepProbLog and
reused across the field.

---

## 1. Research Area Overview

Neural-symbolic (or *neuro-symbolic*, NeSy) learning seeks to combine the
sub-symbolic, data-driven strengths of deep neural networks (robust perception,
gradient-based learning) with the high-level strengths of symbolic AI (compositional
reasoning, the ability to enforce hard logical constraints, interpretability, and
data efficiency). Garcez & Lamb frame the current surge as the *"3rd wave"* of AI,
and a 2025 PRISMA systematic review (Colelough & Regli) found NeSy publications grew
from 53 (2020) to 236 (2023), with 63% of work concentrated in **"Learning and
Inference"** — the category MNIST-addition belongs to.

The dominant technical pattern across the field is:

> **a neural *perception* module produces a probability distribution over symbols →
> a *differentiable symbolic reasoning* layer consumes those distributions →
> the whole pipeline is trained end-to-end from weak/distant supervision on the
> final answer only (no intermediate symbol labels).**

The methods differ mainly in **how reasoning is made differentiable** and **how
inference is kept tractable**:

| Family | Representative | Reasoning mechanism | Inference |
|---|---|---|---|
| Probabilistic logic programming | DeepProbLog, Scallop | weighted model counting over (Prob)Log/Datalog | exact (SDD) / provenance semirings (top-k) |
| Answer-set programming | NeurASP | stable-model enumeration in ASP | CLINGO solver |
| Fuzzy / real-valued logic | Logic Tensor Networks | differentiable first-order fuzzy logic ("Real Logic") | t-norm aggregation |
| Constraint-as-loss | Semantic Loss | propositional constraint → arithmetic circuit loss | WMC via compiled circuit |
| Differentiable solvers | SATNet | low-rank SDP relaxation of MAXSAT | mixing method (block coord. descent) |
| Differentiable forward-chaining | Neural Logic Machines | MLP-approximated AND/OR/NOT + quantifiers | tensorised predicates |
| GPU-scalable provenance | Dolphin, PLIA (Fast Convoluted Story) | vectorised semirings / FFT convolution | tensor ops on GPU |

A central, recurring empirical lesson: **the bottleneck of an end-to-end NeSy system
is the neural perception module's accuracy**, and the symbolic component's main
payoff is **data efficiency** — large gains over pure-neural baselines when labels
are scarce (see §4).

---

## 2. Key Papers

### Core methods

#### DeepProbLog — *Neural Probabilistic Logic Programming in DeepProbLog* (Manhaeve et al., MLJ 2021; arXiv 1907.08194)
- **Contribution.** Introduces the **neural predicate**: a ProbLog probabilistic
  fact whose probability is produced by a neural network. First framework to
  integrate general-purpose NNs with expressive probabilistic-logic programming,
  trainable end-to-end. **Origin of the MNIST-addition benchmark.**
- **Method.** A CNN outputs `P(digit=d|image)`; the ProbLog program
  `addition(X,Y,Z) :- digit(X,A), digit(Y,B), Z is A+B` marginalizes over all digit
  pairs consistent with the observed sum. Exact differentiable inference via
  Sentential Decision Diagram (SDD) compilation / weighted model counting.
- **Results.** Single-digit addition **97.20 ± 0.45%**; multi-digit (two-digit)
  **95.16 ± 1.70%**. Converges faster and to higher accuracy than a pure-CNN
  baseline, and is robust to label noise.
- **Limitation.** SDD compilation does not scale: an epoch of 4-digit addition can
  take ~40 days (per Scallop's measurement). PySDD is a non-trivial dependency.
- **Code.** github.com/ML-KULeuven/deepproblog (cloned: `code/deepproblog/`).

#### A Semantic Loss Function for Deep Learning with Symbolic Knowledge (Xu et al., ICML 2018; arXiv 1711.11157)
- **Contribution.** A single differentiable **semantic loss** term measuring how far
  a network's output probabilities are from satisfying an arbitrary propositional
  constraint; derived axiomatically as the unique such function.
- **Method.** `L_s ∝ −log Σ_{models ⊨ α} Π p_i` — the probability of sampling a
  satisfying assignment. For complex constraints this is Weighted Model Counting,
  computed by compiling the constraint into a decomposable arithmetic circuit
  (AND→×, OR→+); one upward pass gives the loss, one downward pass the gradient,
  both linear in circuit size. Added as `existing_loss + w·L_s`.
- **Results.** Semi-supervised MNIST: **98.38%** with only 100 labels (vs 78.46%
  supervised MLP); ~17–20% gains in low-label regimes; competitive with Ladder
  Networks. Structured tasks (grid paths, preferences): large gains in
  constraint-satisfaction and coherent-output accuracy.
- **Relevance.** Foundational; the exactly-one/one-hot form is a trivial-to-port
  regularizer for the digit classifier. Does **not** itself run MNIST-addition.
- **Code.** github.com/UCLA-StarAI/Semantic-Loss (cloned: `code/semantic_loss/`).

#### Scallop — *A Language for Neurosymbolic Programming* (Li et al., PLDI 2023; arXiv 2304.04812)
- **Contribution.** A Datalog-based language with a **configurable differentiable
  reasoning engine over provenance semirings**, supporting recursion, negation,
  aggregation; integrates with PyTorch as an `nn.Module` (`scallopy`).
- **Method.** NN outputs become probabilistic facts; queries compile to a relational
  IR; gradients propagate through 18 provenance structures. Key differentiable one:
  **differentiable top-k proofs (`dtkp`)** — generalizes DeepProbLog (k→2ⁿ is exact;
  k=3 is the recommended speed/accuracy balance).
- **Results.** On the **MNIST-R** suite (sum2 30K, sum3 20K, sum4 15K pairs) Scallop
  *matches DeepProbLog accuracy* while being **orders of magnitude faster**: sum4
  epoch in minutes vs DeepProbLog's ~40 days; sum2 per-epoch 72s (dtkp-3) vs
  21,430s. Programs are 2 lines. CLUTRR +25% over GPT-3-FT; graceful data-efficiency
  degradation on HWF.
- **Limitation.** CPU-only reasoning engine; `dtkp` blows up exponentially with k.
- **Code.** github.com/scallop-lang/scallop (cloned: `code/scallop/`).

#### NeurASP — *Embracing Neural Networks into Answer Set Programming* (Yang, Ishay, Lee, IJCAI 2020; arXiv 2307.07700)
- **Contribution.** Treats NN softmax outputs as probabilities of **"neural atoms"**
  in an Answer Set Program; supports rich ASP constructs (defaults, aggregates,
  weak constraints). Reasoning can both *correct* perception and *supervise* training.
- **Method.** Probability of a stable model = product of its neural-atom
  probabilities; gradient of `log P(observation)` w.r.t. NN outputs has a closed form
  (Prop. 1), backpropagated into the network. CLINGO enumerates stable models.
- **Results.** MNIST single-digit addition: converges nearly as fast as DeepProbLog
  to comparable accuracy, with **lower per-epoch time** (no SDD per instance).
  Dramatic data efficiency elsewhere (Sudoku-from-image solved with 15–25 examples).
- **Limitation.** Prototype "not highly scalable" — naive stable-model enumeration.
- **Code.** github.com/azreasoners/NeurASP (cloned: `code/neurasp/`,
  `examples/mnistAdd/`).

#### Logic Tensor Networks (Badreddine et al., AIJ 2022; arXiv 2012.13635)
- **Contribution.** **Real Logic**: a fully differentiable first-order *fuzzy* logic;
  learning = maximizing satisfiability of a knowledge base. A uniform language for
  classification, regression, clustering, relational learning, etc.
- **Method.** Domains/variables/predicates grounded onto tensors; connectives are
  t-norms (Stable Product configuration), quantifiers are generalized-mean
  aggregators. MNIST addition: a softmax-CNN `digit(x,d)` predicate + guarded
  existential over `d1+d2=n` with diagonal quantification.
- **Results (key comparison table).** Test accuracy on the DeepProbLog protocol:

  | Setting | LTN | DeepProbLog | CNN baseline |
  |---|---|---|---|
  | Single-digit, 30,000 ex | **98.04 ± 0.13** | 97.20 ± 0.45 | 95.95 ± 0.27 |
  | Single-digit, 3,000 ex | **93.49 ± 0.28** | 92.18 ± 1.57 | 70.59 ± 1.45 |
  | Multi-digit, 15,000 ex | **95.37 ± 0.29** | 95.16 ± 1.70 | 47.19 ± 0.69 |
  | Multi-digit, 1,500 ex | **88.21 ± 0.63** | 87.21 ± 1.92 | **2.07 ± 0.12** |

  The 88% vs 2% multi-digit/low-data contrast is the field's clearest motivation.
- **Limitation.** Non-convex satisfiability optimization gets stuck ~1/5 runs;
  aggregator exponent `p` needs a schedule. TensorFlow 2 (not PyTorch).
- **Code.** github.com/logictensornetworks/logictensornetworks (cloned: `code/logictensornetworks/`).

#### Neural Logic Machines (Dong et al., ICLR 2019; arXiv 1904.11694)
- **Contribution.** A differentiable architecture realizing **forward-chaining of
  Horn clauses** — MLPs approximate AND/OR/NOT; Expand/Reduce realize ∃/∀.
- **Method.** Predicates are probabilistic tensors grouped by arity; a shared MLP per
  group gives lifted (object-count-independent) rules. RL tasks use REINFORCE +
  curriculum.
- **Results.** **100%** on many relational tasks (family tree, graph connectivity,
  BlocksWorld, sorting, path-finding) with perfect generalization to far larger
  instances; beats Memo Networks and ∂ILP. MNIST extension (LeNet+NLM,
  `AdjacentToNumber0`): 99.4%.
- **Relevance.** Not a direct MNIST-addition baseline, but the canonical example of
  *systematic generalization* and the perception-front-end + logic-reasoner pattern.

#### SATNet (Wang et al., ICML 2019; arXiv 1905.12149)
- **Contribution.** A **differentiable MAXSAT layer** (low-rank SDP relaxation) that
  learns logical structure from input-output bits, embeddable in a deep net.
- **Method.** Variables relaxed to unit vectors; forward pass = mixing method
  (block coordinate descent); backward pass = analytic differentiation through the
  SDP fixed point. GPU CUDA implementation.
- **Results.** Learns parity (LSTM fails), 9×9 Sudoku 98.3% test (ConvNet ~0%).
  **Visual Sudoku** (LeNet digits + SATNet) 63.2% test — ~85% of the 74.7%
  theoretical ceiling set by per-digit MNIST accuracy, illustrating the
  perception-bottleneck lesson directly.
- **Relevance.** Same NeSy pattern as MNIST-addition (perception + differentiable
  symbolic layer, weak supervision); a standard architectural baseline.

#### Dolphin — *A Programmable Framework for Scalable Neurosymbolic Learning* (2024; arXiv 2410.03348)
- **Contribution.** PyTorch-native NeSy framework that **vectorises probabilistic
  reasoning on the GPU** (CPU for discrete symbol manipulation), via a `Distribution`
  abstraction + primitives (Apply, Filter, Union, GetProbs) and pluggable
  vectorised provenances (**DAMP**, **DTKP-AM**).
- **Results.** **MNIST Sum-N** (SumN-5/10/15) is a central benchmark. Up to 47× faster
  than Scallop, 62× vs ISED, 1.72× vs LTN (avg 13.95×); reaches SOTA where baselines
  time out / OOM. Design note: on Sum-N the *simpler* DAMP provenance beats top-k
  DTKP-AM by ~72 points (top-k can't cover all digit-sum combinations).
- **Relevance.** Most modern/scalable option; cleanest path if a GPU is available.
  Concrete sizes & hyperparameters given (3-layer CNN, batch 64, lr 1e-3).
- **Code.** github.com/Dolphin-NeSy/Dolphin (cloned: `code/dolphin/`).

#### A Fast Convoluted Story — *Scaling Probabilistic Inference for Integer Arithmetic* (2024; arXiv 2410.12389)
- **Contribution.** **PLIA_t**: exact, differentiable, hyperparameter-free inference
  over bounded integer RVs by recognizing that *the sum of two integer RVs is a
  convolution* → compute it with the **FFT** in O(N log N) (vs O(N²) joint
  enumeration). A "fast log-conv-exp" trick keeps it numerically stable.
- **Results.** MNIST addition: scales to **N=50 digits** (43% acc) where DeepProbLog
  times out at N≥4, Scallop at N≥15, A-NeSI at N=50. ~10⁵× faster inference, ~10²×
  faster learning; trains N=2 in ~2 minutes. N=2: 95.88, N=4: 91.60, N=15: 79.09.
- **Relevance.** The FFT-convolution-of-softmax idea is a directly implementable,
  highly efficient exact baseline/building block for any MNIST-addition study.

#### The Neuro-Symbolic Concept Learner (Mao et al., ICLR 2019; arXiv 1904.12584)
- **Contribution.** NS-CL learns visual concepts, words, and semantic parses **from
  question-answer supervision only** (no concept/parse labels) by executing
  symbolic programs over an object-based latent scene representation; curriculum
  learning. Strong on CLEVR VQA with good data efficiency and compositional
  generalization. *Context paper* — heavier (CLEVR) than the MNIST-addition target.

### Surveys & position papers (context)

- **Neurosymbolic AI: The 3rd Wave** (Garcez & Lamb, 2023; arXiv 2012.05876) —
  agenda-setting survey; distributed-vs-localist representation tension; principled
  integration of learning and reasoning. *(Note: this PDF's text layer has a
  glyph-encoding quirk that garbles automated text extraction; the document itself is
  the correct survey, confirmed by its outline.)*
- **Neuro-Symbolic AI in 2024: A Systematic Review** (Colelough & Regli, 2025; arXiv
  2501.05435) — PRISMA review of 167 code-backed papers; taxonomy (Learning &
  Inference 63%, KR 44%, Logic & Reasoning 35%, Explainability 28%, Meta-Cognition
  5%); flags explainability/trustworthiness and meta-cognition as the major gaps.
- **The Road to Generalizable NeSy Learning Should be Paved with Foundation Models**
  (2025; arXiv 2505.24874) — position paper: replace the *trained* perception module
  with a *prompted* frozen foundation model ("neuro-symbolic prompting"). Its primary
  benchmark **Sum5** is MNIST-addition over five digits. NeSy training beats prompting
  by only +0.11 on Sum5, and that edge collapses under 3% Gaussian noise; also exposes
  "symbol hallucination" in trained NeSy systems. Suggests evaluation axes beyond
  accuracy (noise robustness, intermediate-symbol correctness).
- **Interpretable Neural-Symbolic Concept Reasoning (Deep Concept Reasoner)**
  (Barbiero et al., ICML 2023; arXiv 2304.14068) — builds interpretable logic rules
  from concept embeddings; +up to 25% over interpretable concept-based baselines;
  discovers ground-truth rules without concept supervision. Relevant to the
  *interpretability* dimension rather than MNIST-addition.

---

## 3. Common Methodologies
- **Marginalize over symbol assignments consistent with the answer** (DeepProbLog,
  Scallop, NeurASP, PLIA): `P(sum=s) = Σ_{a+b=s} P(a)·P(b)`. This is the single most
  reusable idea and needs *no special library* for single-digit addition.
- **Constraint-as-differentiable-loss** (Semantic Loss, LTN): turn logical knowledge
  into a satisfaction objective added to the training loss.
- **Differentiable solver layers** (SATNet): embed an optimization solver with
  analytic gradients.
- **Provenance semirings for scalable differentiable reasoning** (Scallop, Dolphin):
  configurable top-k / add-mult tags; GPU-vectorisable (Dolphin).
- **Algebraic shortcuts for tractability** (PLIA: FFT convolution).

## 4. Standard Baselines
- **Pure-neural baseline** — a CNN (often Siamese) that maps the image pair directly
  to the sum class (19 classes single-digit, 199 two-digit). This is the control the
  NeSy method must beat, *especially in low-data regimes* (multi-digit @1,500 ex:
  CNN 2.07% vs NeSy ~88%).
- **DeepProbLog** — the reference NeSy baseline (exact inference).
- **Scallop / NeurASP / LTN / Dolphin / A-NeSI / ISED / IndeCateR+** — successive
  baselines emphasizing speed/scalability at matched accuracy.

## 5. Evaluation Metrics
- **Sum (task) accuracy** — fraction of pairs whose predicted sum is correct (primary).
- **Digit accuracy** — accuracy of the *latent* digit classifier vs withheld labels
  (secondary; measures whether the right answer came via the right symbols).
- **Data efficiency** — accuracy vs number of training examples (the headline result).
- **Wall-clock / per-epoch training time** and **scaling** (max #digits before
  timeout) — the modern differentiator (Scallop, Dolphin, PLIA).
- **Robustness** (accuracy drop under input noise) and **symbol-hallucination**
  (Road-to-Generalizable) — richer axes than final accuracy.

## 6. Datasets in the Literature
- **MNIST-addition** (single- and multi-digit) — the shared benchmark, used by
  DeepProbLog, Scallop (MNIST-R: sum2/3/4), NeurASP, LTN, Dolphin (Sum-N), PLIA,
  Road-to-Generalizable (Sum5). **Prepared locally** (`datasets/mnist_addition/`).
- HWF (handwritten formula evaluation), Visual Sudoku, CLUTRR (kinship from text),
  Pathfinder, CLEVR — heavier benchmarks used by the same methods.

## 7. Gaps and Opportunities
- **Tractable exact inference does not scale** (DeepProbLog/SDD); approximate
  (Scallop top-k) trades accuracy; GPU vectorisation (Dolphin) and algebraic tricks
  (PLIA-FFT) are the active frontier. *Opportunity:* a clean PyTorch implementation
  of exact single-digit marginalization is both tractable and competitive.
- **Perception is the bottleneck** — symbolic gains are largest under weak/low-data
  supervision; this is precisely where to demonstrate value.
- **Provenance choice is task-dependent** (Dolphin: DAMP ≫ top-k on Sum-N) — an
  under-explored design axis.
- **Explainability / trustworthiness / meta-cognition under-researched** (2025 review).
- **Foundation-model prompting vs training** is an open, timely comparison
  (Road-to-Generalizable) — but trained NeSy still wins on robustness.

## 8. Recommendations for Our Experiment
- **Recommended dataset:** `datasets/mnist_addition/` (single-digit; 30k train / 5k
  test). Sub-sample to 3k/1.5k/1k to expose the data-efficiency advantage; optionally
  extend to multi-digit / Sum-N for a scaling axis.
- **Recommended method (tractable, no heavy deps):** reimplement the DeepProbLog
  marginalization objective in **pure PyTorch** — CNN → per-image digit distribution
  → `P(sum=s)=Σ_{a+b=s}P(a)P(b)` → cross-entropy on the sum. This reproduces the
  DeepProbLog/LTN result without PySDD/Rust/clingo. Optionally add a semantic-loss
  one-hot regularizer.
- **Recommended baselines:** (1) pure-CNN sum-classifier (the control); (2) the
  marginalization model (our NeSy method); optionally (3) an off-the-shelf system
  from `code/neurasp/examples/mnistAdd` or `code/dolphin/experiments/mnist`.
- **Recommended metrics:** sum accuracy + latent digit accuracy, reported as a
  **data-efficiency curve** (accuracy vs #training pairs), plus per-epoch time.
- **Methodological considerations:** expect ~97–98% single-digit sum accuracy at full
  data and a large NeSy>CNN gap as data shrinks (the headline result to replicate);
  watch optimization instability (LTN reports ~1/5 runs stuck — use several seeds);
  the digit classifier is identifiable only up to the symmetry that addition is
  commutative, so the latent digit assignment may be permuted — evaluate digit
  accuracy up to a fixed label permutation if needed.
