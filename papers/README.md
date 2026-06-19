# Downloaded Papers

14 papers on neural-symbolic (neuro-symbolic) learning. Grouped by role. Filenames
are in `papers/`. Detailed extracted notes are in `../literature_review.md`.

## Core methods (deep-read — directly inform a tractable experiment)

1. **Neural Probabilistic Logic Programming in DeepProbLog** — Manhaeve, Dumančić, Kimmig, Demeester, De Raedt (2021, MLJ; arXiv 1907.08194)
   - `deepproblog_neural_probabilistic_logic.pdf`
   - Neural predicates inside ProbLog; exact differentiable inference via SDDs. Origin of the **MNIST-addition** benchmark. Code: github.com/ML-KULeuven/deepproblog.

2. **A Semantic Loss Function for Deep Learning with Symbolic Knowledge** — Xu, Zhang, Friedman, Liang, Van den Broeck (2018, ICML; arXiv 1711.11157)
   - `semantic_loss_symbolic_knowledge.pdf`
   - Differentiable loss measuring how well a network's outputs satisfy a Boolean constraint; strong in semi-supervised settings. Code: github.com/UCLA-StarAI/Semantic-Loss.

3. **Scallop: A Language for Neurosymbolic Programming** — Li, Huang, Naik et al. (2023, PLDI; arXiv 2304.04812)
   - `scallop_neurosymbolic_programming.pdf`
   - Datalog + provenance semirings for scalable differentiable reasoning; `scallopy` integrates with PyTorch. Code: github.com/scallop-lang/scallop.

4. **NeurASP: Embracing Neural Networks into Answer Set Programming** — Yang, Ishay, Lee (2020, IJCAI; arXiv 2307.07700)
   - `neurasp_neural_answer_set_programming.pdf`
   - Treats NN outputs as probabilities of atoms in ASP; reasoning both supervises and constrains the network. Code: github.com/azreasoners/NeurASP.

5. **Dolphin: A Programmable Framework for Scalable Neurosymbolic Learning** — (2024, arXiv 2410.03348)
   - `dolphin_scalable_neurosymbolic.pdf`
   - GPU-accelerated, vectorized probabilistic reasoning in PyTorch; scales NeSy to larger programs. Code: github.com/Dolphin-NeSy/Dolphin.

6. **Logic Tensor Networks** — Badreddine, d'Avila Garcez, Serafini, Spranger (2022, AIJ; arXiv 2012.13635)
   - `logic_tensor_networks.pdf`
   - Real Logic: differentiable fuzzy first-order logic; constraints become satisfaction objectives. Code: github.com/logictensornetworks/logictensornetworks.

7. **Neural Logic Machines** — Dong, Mao, Lin, Wang, Li, Zhou (2019, ICLR; arXiv 1904.11694)
   - `neural_logic_machines.pdf`
   - Differentiable architecture realizing forward-chaining over predicates; strong systematic generalization (sorting, path-finding).

8. **SATNet: Bridging Deep Learning and Logical Reasoning using a Differentiable Satisfiability Solver** — Wang, Donti, Wilder, Kolter (2019, ICML; arXiv 1905.12149)
   - `satnet_differentiable_sat.pdf`
   - Differentiable MAXSAT layer (low-rank SDP relaxation); learns logical rules end-to-end (e.g. Sudoku).

9. **A Fast Convoluted Story: Scaling Probabilistic Inference for Integer Arithmetic** — (2024, NeurIPS; arXiv 2410.12389)
   - `fast_convoluted_story_integer_arithmetic.pdf`
   - Casts integer-arithmetic probabilistic inference as tensor convolutions, drastically scaling multi-digit MNIST-addition. Directly relevant to scaling the core benchmark.

## Surveys & broader context (skim)

10. **Neurosymbolic AI: The 3rd Wave** — d'Avila Garcez, Lamb (2023; arXiv 2012.05876)
    - `neurosymbolic_ai_3rd_wave.pdf` — agenda-setting survey of the field.

11. **Neuro-Symbolic AI in 2024: A Systematic Review** — Colelough, Regli (2025; arXiv 2501.05435)
    - `neurosymbolic_ai_2024_systematic_review.pdf` — PRISMA review of 167 papers; maps subfields and gaps.

12. **The Road to Generalizable Neuro-Symbolic Learning Should be Paved with Foundation Models** — (2025; arXiv 2505.24874)
    - `road_generalizable_nesy_foundation_models.pdf` — argues for combining foundation models with symbolic structure.

13. **Interpretable Neural-Symbolic Concept Reasoning (Deep Concept Reasoner)** — Barbiero et al. (2023, ICML; arXiv 2304.14068)
    - `interpretable_nesy_concept_reasoning_dcr.pdf` — interpretable concept-based rules built from concept embeddings.

14. **The Neuro-Symbolic Concept Learner** — Mao, Gan, Kohli, Tenenbaum, Wu (2019, ICLR; arXiv 1904.12584)
    - `ns_cl_concept_learner.pdf` — learns visual concepts + semantic parses from QA supervision (CLEVR).

## Reading notes
- `_download_log.txt`: initial automated download log (some entries were corrected
  afterward; arXiv IDs above are authoritative).
