# Cloned Repositories

Six reference implementations for neuro-symbolic learning. All implement the
**MNIST-addition** benchmark (or a close variant), making them directly usable as
baselines/starting points for the experiment runner.

---

## 1. DeepProbLog — `code/deepproblog/` (62 MB)
- **URL**: https://github.com/ML-KULeuven/deepproblog
- **Purpose**: Probabilistic logic programming (ProbLog) + neural predicates; the
  reference implementation of the MNIST-addition benchmark.
- **Key files**:
  - `src/deepproblog/examples/MNIST/addition.py` — single/multi-digit addition experiment (entry point)
  - `src/deepproblog/examples/MNIST/models/addition.pl` — the symbolic program (`digit/2`, `addition/3`)
  - `src/deepproblog/examples/MNIST/network.py` — the `MNIST_Net` CNN perceptor
  - `src/deepproblog/examples/MNIST/neural_baseline/` — pure-neural baselines (for comparison)
- **Requirements**: Python>3.9, `problog`, `PySDD`, `torch`, `torchvision`.
  Exact inference uses SDD compilation; approximate inference needs SWI-Prolog + PySwip.
- **Install**: `pip install deepproblog` (or `pip install -e code/deepproblog`).
- **Notes**: PySDD can be finicky to build; for the experiment runner, the **clean
  reusable artifact is the symbolic program + CNN + the addition task definition**.
  A from-scratch reimplementation of the loss (marginalize over digit pairs that sum
  to the target) is straightforward and avoids the SDD dependency.

## 2. Scallop — `code/scallop/` (19 MB)
- **URL**: https://github.com/scallop-lang/scallop
- **Purpose**: Datalog-based differentiable reasoning language over provenance
  semirings; Python binding `scallopy` integrates with PyTorch.
- **Key files**: `readme.md`, `etc/scallopy` (Python package), `examples/`, `experiments/`.
- **Requirements**: Rust toolchain to build the core; `scallopy` is the Python
  interface (`pip install scallopy` when available).
- **Notes**: The Rust core is heavy to compile. For a tractable experiment prefer the
  pip `scallopy` package; the repo is the canonical reference for the language and the
  MNIST-addition example.

## 3. Logic Tensor Networks — `code/logictensornetworks/` (4 MB)
- **URL**: https://github.com/logictensornetworks/logictensornetworks
- **Purpose**: Differentiable fuzzy first-order logic ("Real Logic"); constraints
  become satisfaction objectives optimized by gradient descent.
- **Key files**: `ltn/` (library), `examples/`, `tutorials/`, `requirements.txt`.
- **Requirements**: TensorFlow 2 (note: not PyTorch). `pip install -r requirements.txt`.
- **Notes**: Cleanest API for "knowledge as a differentiable constraint." Good source
  for the semantic-loss-style objective even if reimplemented in PyTorch.

## 4. Semantic Loss — `code/semantic_loss/` (441 KB)
- **URL**: https://github.com/UCLA-StarAI/Semantic-Loss
- **Purpose**: Reference code for the semantic loss function (constraint-satisfaction
  loss compiled from a Boolean formula).
- **Key files**: `semi_supervised/`, `complex_constraints/`, `README.md`.
- **Requirements**: older TensorFlow; the **loss formulation** is the reusable idea
  — for one-hot/exactly-one constraints it has a simple closed form, easy to port to PyTorch.

## 5. NeurASP — `code/neurasp/` (81 MB)
- **URL**: https://github.com/azreasoners/NeurASP
- **Purpose**: Answer Set Programming + neural networks; NN softmax outputs are
  probabilities of ASP atoms.
- **Key files**:
  - `neurasp.py`, `mvpp.py` — core engine
  - `examples/mnistAdd/` — the MNIST-addition experiment
  - other examples: `sudoku`, `shortest_path`, `most_reliable_path`, etc.
- **Requirements**: `clingo` (ASP solver), `torch`. `pip install clingo torch`.
- **Notes**: Large because of bundled data. The `mnistAdd` example is a compact,
  readable second baseline.

## 6. Dolphin — `code/dolphin/` (537 KB)
- **URL**: https://github.com/Dolphin-NeSy/Dolphin
- **Purpose**: GPU-accelerated, vectorized neuro-symbolic learning in PyTorch;
  scales probabilistic reasoning to larger programs.
- **Key files**:
  - `dolphin/` (package), `pyproject.toml`
  - `experiments/mnist/sum_n.py` — MNIST Sum-N (multi-operand addition), `sum_2.py`, `prod_n.py`
  - other experiments: `hwf`, `clutrr`, `pathfinder`, `mugen`
- **Requirements**: `pip install -e code/dolphin`; CUDA strongly recommended
  (`--device cuda`). Experiment data via the Drive link in its README.
- **Notes**: Most modern/scalable option; cleanest path if a GPU is available and the
  experiment wants multi-digit / Sum-N scaling.

---

## Recommendation for the experiment runner
- **Fastest tractable baseline (no heavy deps)**: reimplement the DeepProbLog
  MNIST-addition objective in pure PyTorch — a CNN outputs a digit distribution per
  image, and the loss marginalizes over all `(a,b)` pairs with `a+b = target`
  (`P(sum=s) = Σ_{a+b=s} P(a)·P(b)`). This is the semantic-loss / DeepProbLog idea
  with no PySDD/Rust/clingo dependency, and it reproduces the headline result.
- **Off-the-shelf baselines**: `code/neurasp/examples/mnistAdd` and
  `code/dolphin/experiments/mnist` are the most self-contained to run directly.
- **Neural-only control**: `code/deepproblog/.../MNIST/neural_baseline/` provides the
  pure-CNN baseline that the symbolic methods are meant to beat in data efficiency.
