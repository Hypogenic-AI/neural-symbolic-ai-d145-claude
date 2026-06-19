# Right Answer, Wrong Reasons — Reasoning Shortcuts in Neuro‑Symbolic Learning

A controlled, reproducible study of the **grounding gap** in neuro‑symbolic (NeSy)
learning: when does a model that gets the right *answer* actually use the right *symbols*?
We compare a DeepProbLog‑style marginalization NeSy model, a CNN baseline, and a **frozen
GPT‑4.1 vision model** as the perception module, on MNIST‑Addition and a derived
MNIST‑Parity‑Sum task.

*(Project: "Neural-Symbolic learning", NeuriCo, 2026-06-19.)*

## Key findings
- **High task accuracy ≠ correct symbols.** Same model, same images: the NeSy model hits
  ~98% on both tasks, but latent digit accuracy is **0.99 on Addition vs 0.11 on
  Parity‑Sum** — a **grounding gap of −0.01 vs +0.87** (Cohen's *d* = 12.5, Holm *p* =
  7.8e‑5). The cause is structural: rigid constraints (addition) identify the symbols;
  permissive ones (parity) let the model take a shortcut.
- **Shortcuts are chosen by the optimizer.** Parity digit accuracy ranges 0.00–0.21
  across seeds at constant task accuracy; some seeds learn a perfect but *wrong* code.
- **The gap is cheap to close — with the right signal.** ~50–100 labeled digits restore
  symbol accuracy 0.11 → 0.88 at no task cost; a uniform‑marginal **prior fails**.
- **Frozen foundation‑model perception escapes the gap.** Zero‑training GPT‑4.1 gives a
  parity grounding gap of **+0.003** (≈100× smaller) — its symbols are pre‑grounded.
- **Trade‑off:** the trained CNN is *more* robust to pixel noise than the frozen VLM —
  the foundation model's advantage is grounding, not noise tolerance.
- **Replication:** our pure‑PyTorch NeSy reaches 0.973 sum accuracy (DeepProbLog 0.972,
  LTN 0.980) and dominates the CNN baseline at low data.

## Reproduce
```bash
uv venv && source .venv/bin/activate      # env (uv-managed; see pyproject.toml)
# datasets/mnist_addition already prepared; else: python prepare_mnist_addition.py
export CUDA_VISIBLE_DEVICES=0
python -m src.run_training_experiments     # Exp 1-4  (~5 min, GPU)  -> results/{data_efficiency,mitigation}.json
export OPENAI_API_KEY=...                   # already set in env
python -m src.run_llm_experiments          # Exp 5-6  (~2 min, cached) -> results/llm_{clean,noise}.json
python -m src.run_noise_robustness         # trained-NeSy noise curve  -> results/nesy_noise.json
python -m src.analyze                       # stats + figures -> figures/, results/summary.json
```
API calls are cached in `results/llm_cache/` (2400 calls, ~$2), so re‑runs are free and
deterministic. Add `--quick` to the training script for a fast smoke run.

## File structure
```
planning.md            # Phase 0/1: motivation, novelty, hypotheses, design (preregistered)
REPORT.md              # full research report (primary deliverable)
src/
  common.py            # seeds, data loading, DigitCNN, marginalization layers, grounding metrics
  train.py             # NeSy / baseline / mitigated training + evaluation
  run_training_experiments.py   # Exp 1-4 (data efficiency + grounding gap + mitigations)
  llm_perception.py    # frozen GPT-4.1 vision perceptor (cached, concurrent, noise)
  run_llm_experiments.py        # Exp 5-6 (VLM grounding + noise)
  run_noise_robustness.py       # trained-NeSy noise curve
  analyze.py           # statistics (CIs, Welch t, Cohen's d, Holm) + all figures
results/*.json         # raw results + summary.json + llm_cache/
figures/fig1..5*.png   # data efficiency, grounding gap, mitigation, VLM grounding, noise
```

See **REPORT.md** for the full methodology, statistics, figures, and discussion.
