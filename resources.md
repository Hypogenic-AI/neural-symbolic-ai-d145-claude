# Resources Catalog

## Summary
Resources gathered for the research project **"Neural-Symbolic Learning"** —
investigating approaches that combine neural networks with symbolic reasoning for
improved performance/capabilities. The resources converge on the canonical,
tractable **MNIST-addition** neuro-symbolic benchmark, giving the experiment runner
papers, a ready dataset, and six reference implementations.

- **Papers downloaded:** 14 (`papers/`)
- **Datasets prepared:** 2 (MNIST + MNIST-addition, `datasets/`)
- **Code repositories cloned:** 6 (`code/`)

---

## Papers
Total: **14** (see `papers/README.md` for full descriptions; `literature_review.md`
for extracted notes with quantitative results).

| Title | Authors | Year | File | Key info |
|-------|---------|------|------|----------|
| Neural Probabilistic Logic Programming in DeepProbLog | Manhaeve et al. | 2021 | `deepproblog_neural_probabilistic_logic.pdf` | **Origin of MNIST-addition**; neural predicate + ProbLog/SDD. Single 97.20%, multi 95.16% |
| A Semantic Loss Function for DL with Symbolic Knowledge | Xu et al. | 2018 | `semantic_loss_symbolic_knowledge.pdf` | Constraint→circuit loss; 98.4% MNIST w/100 labels |
| Scallop: A Language for Neurosymbolic Programming | Li et al. | 2023 | `scallop_neurosymbolic_programming.pdf` | Datalog + provenance semirings; matches DPL, minutes vs days |
| NeurASP | Yang, Ishay, Lee | 2020 | `neurasp_neural_answer_set_programming.pdf` | NN outputs as ASP atoms; CLINGO; MNIST-add example |
| Logic Tensor Networks | Badreddine et al. | 2022 | `logic_tensor_networks.pdf` | Differentiable fuzzy FOL; full MNIST-add table (98.04/88.21) |
| Neural Logic Machines | Dong et al. | 2019 | `neural_logic_machines.pdf` | Differentiable forward-chaining; 100% on relational tasks |
| SATNet | Wang et al. | 2019 | `satnet_differentiable_sat.pdf` | Differentiable MAXSAT layer; visual Sudoku |
| Dolphin: Scalable Neurosymbolic Learning | — | 2024 | `dolphin_scalable_neurosymbolic.pdf` | GPU-vectorised provenance; MNIST Sum-N; ≤62× faster |
| A Fast Convoluted Story (PLIA) | — | 2024 | `fast_convoluted_story_integer_arithmetic.pdf` | FFT-convolution inference; MNIST-add to N=50 digits |
| The Neuro-Symbolic Concept Learner (NS-CL) | Mao et al. | 2019 | `ns_cl_concept_learner.pdf` | Concepts+parses from QA; CLEVR |
| Neurosymbolic AI: The 3rd Wave | Garcez & Lamb | 2023 | `neurosymbolic_ai_3rd_wave.pdf` | Field-framing survey |
| Neuro-Symbolic AI in 2024: A Systematic Review | Colelough & Regli | 2025 | `neurosymbolic_ai_2024_systematic_review.pdf` | PRISMA review, 167 papers, taxonomy & gaps |
| Road to Generalizable NeSy ← Foundation Models | — | 2025 | `road_generalizable_nesy_foundation_models.pdf` | Position: prompting vs training; Sum5; robustness/hallucination |
| Interpretable Neural-Symbolic Concept Reasoning (DCR) | Barbiero et al. | 2023 | `interpretable_nesy_concept_reasoning_dcr.pdf` | Interpretable rules from concept embeddings |

## Datasets
Total: **2** (see `datasets/README.md` for download/loading instructions and samples).

| Name | Source | Size | Task | Location | Notes |
|------|--------|------|------|----------|-------|
| MNIST | torchvision | 60k train / 10k test, 28×28 | digit perception | `datasets/mnist/` | Auto-downloaded |
| MNIST-Addition | generated (seed 0) | 30k train / 5k test pairs | weak-supervision structured prediction | `datasets/mnist_addition/` | Supervise on `sum` only; digit labels for eval. Triangular sum distribution (peak 9) |

Data files are git-ignored (`datasets/.gitignore`); regenerate with
`bash datasets/download_mnist.sh`. Sample in `datasets/mnist_addition/samples/`.

## Code Repositories
Total: **6** (see `code/README.md` for entry points, requirements, and per-repo notes).

| Name | URL | Purpose | Location | Notes |
|------|-----|---------|----------|-------|
| DeepProbLog | github.com/ML-KULeuven/deepproblog | Reference MNIST-addition impl | `code/deepproblog/` | `examples/MNIST/addition.py`, `addition.pl`; needs PySDD |
| Scallop | github.com/scallop-lang/scallop | Differentiable Datalog | `code/scallop/` | Rust core; `scallopy` PyTorch binding |
| Logic Tensor Networks | github.com/logictensornetworks/logictensornetworks | Differentiable fuzzy FOL | `code/logictensornetworks/` | TensorFlow 2 |
| Semantic Loss | github.com/UCLA-StarAI/Semantic-Loss | Constraint-as-loss | `code/semantic_loss/` | Reusable loss formulation |
| NeurASP | github.com/azreasoners/NeurASP | ASP + NN | `code/neurasp/` | `examples/mnistAdd/`; needs clingo |
| Dolphin | github.com/Dolphin-NeSy/Dolphin | GPU-scalable NeSy | `code/dolphin/` | `experiments/mnist/sum_n.py`; CUDA recommended |

---

## Resource Gathering Notes

### Search strategy
- Primary: the `paper-finder` service (`--mode diligent`) on
  "neural-symbolic learning combining neural networks with symbolic reasoning"
  (60 results) plus a targeted query for tractable benchmarks/methods
  (Scallop/DeepProbLog/MNIST-addition, 57 results). Raw results in
  `paper_search_results/`.
- Papers downloaded from arXiv via the HTTPS API (the legacy `arxiv` PyPI client
  failed on an HTTP→HTTPS 301 redirect; a direct `requests`+`feedparser` downloader
  was used instead). 7 papers initially matched wrong arXiv entries under relevance
  search and were re-fetched by exact arXiv ID / title-field query.
- Code located from each paper's stated repository; datasets prepared from
  torchvision MNIST following the DeepProbLog protocol.

### Selection criteria
- **Tractability & reproducibility:** every core method targets MNIST-addition (small,
  CPU-runnable) or a close analogue.
- **Coverage of mechanisms:** probabilistic logic (DeepProbLog, Scallop), ASP
  (NeurASP), fuzzy logic (LTN), constraint-loss (Semantic Loss), differentiable
  solvers (SATNet), forward-chaining (NLM), and scalable engines (Dolphin, PLIA).
- **Recency + foundations:** seminal works (2018–2019) plus 2023–2025 SOTA and surveys.

### Challenges encountered
- `arxiv` PyPI client broke on the export-API HTTPS redirect → replaced with a direct
  downloader. arXiv *relevance* search is noisy → switched to exact IDs / `ti:` queries.
- PDF page-rendering (`pdftoppm`/poppler) is not installed, so the `Read` tool cannot
  render PDF pages; deep reading used `pypdf` text extraction (and the parallel
  reading workflow). One PDF (`neurosymbolic_ai_3rd_wave.pdf`) has a font/glyph
  encoding quirk that garbles automated text extraction, though the document is the
  correct survey (verified via its PDF outline). This affects only that survey's
  automated notes, not the experiment.

### Gaps and workarounds
- DeepProbLog/Scallop/NeurASP have non-trivial native deps (PySDD, Rust, clingo).
  Workaround: the recommended experiment reimplements the **marginalization objective
  in pure PyTorch** (`P(sum=s)=Σ_{a+b=s}P(a)P(b)`), which is dependency-light and
  reproduces the headline DeepProbLog/LTN result.

---

## Recommendations for Experiment Design
1. **Primary dataset:** `datasets/mnist_addition/` (single-digit; sub-sample to
   1.5k/3k to demonstrate data efficiency; optionally extend to multi-digit/Sum-N).
2. **Baseline methods:** pure-CNN sum-classifier (control) vs. PyTorch
   marginalization NeSy model; optionally an off-the-shelf `code/neurasp/examples/mnistAdd`
   or `code/dolphin/experiments/mnist` run.
3. **Evaluation metrics:** sum accuracy + latent digit accuracy, reported as a
   **data-efficiency curve**; per-epoch wall-clock time. Optional: noise-robustness.
4. **Code to adapt/reuse:** DeepProbLog's `addition.pl`/`network.py` as the spec;
   re-implement its marginalization loss in PyTorch (avoids PySDD). Targets to
   replicate: ~97–98% single-digit at full data; large NeSy>CNN gap at low data
   (multi-digit @1.5k: NeSy ~87–88% vs CNN ~2%).
