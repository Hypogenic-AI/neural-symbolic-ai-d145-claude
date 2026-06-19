"""Exp 5 & 6: frozen foundation-model (GPT-4.1) perception.

Exp5: classify a fixed subset of MNIST test images with a frozen VLM (no training),
      then apply the symbolic layer. Report digit accuracy + task accuracy (addition
      AND parity-sum) + the grounding gap, for gpt-4.1-mini and gpt-4.1.
Exp6: noise robustness -- classify a subset under Gaussian noise of increasing sigma;
      compare to trained-NeSy degradation (computed in run_noise_robustness.py).
"""
import os, json, time
import numpy as np
from src.common import load_mnist_tensors
from src.llm_perception import classify_batch

RESULTS = "results"
N_CLEAN = 600     # images for clean digit/task accuracy
N_NOISE = 400     # images per noise level
NOISE_SIGMAS = [0.0, 0.25, 0.5, 1.0]
MODELS_CLEAN = ["gpt-4.1-mini", "gpt-4.1"]
MODEL_NOISE = "gpt-4.1-mini"


def task_metrics_from_preds(preds, true_digits):
    """Given per-image predicted & true digits, compute digit acc and pair-task acc
    (addition + parity) by pairing consecutive images (2i, 2i+1)."""
    preds = np.asarray(preds); true = np.asarray(true_digits)
    valid = preds >= 0
    digit_acc = float((preds[valid] == true[valid]).mean())
    n_invalid = int((~valid).sum())
    npairs = len(preds) // 2
    pa, pb = preds[0:2*npairs:2], preds[1:2*npairs:2]
    ta, tb = true[0:2*npairs:2], true[1:2*npairs:2]
    pair_valid = (pa >= 0) & (pb >= 0)
    sum_acc = float(((pa + pb) == (ta + tb))[pair_valid].mean())
    par_acc = float((((pa + pb) % 2) == ((ta + tb) % 2))[pair_valid].mean())
    return {"digit_acc": digit_acc, "addition_task_acc": sum_acc,
            "parity_task_acc": par_acc, "n_invalid": n_invalid,
            "n_pairs": int(pair_valid.sum())}


def main():
    _, _, Xte, yte = load_mnist_tensors()
    Xte_np = Xte.squeeze(1).numpy()  # [10000,28,28] in [0,1]
    yte_np = yte.numpy()
    t0 = time.time()

    # ----------------------------------------------------------- Exp5 clean
    clean_rows = []
    idx = np.arange(N_CLEAN)
    for model in MODELS_CLEAN:
        print(f"[Exp5] classifying {N_CLEAN} clean images with {model}", flush=True)
        preds = classify_batch(model, Xte_np[idx], idx, sigma=0.0)
        m = task_metrics_from_preds(preds, yte_np[idx])
        m.update({"exp": "llm_clean", "model": model, "n_images": N_CLEAN,
                  "addition_grounding_gap": m["addition_task_acc"] - m["digit_acc"],
                  "parity_grounding_gap": m["parity_task_acc"] - m["digit_acc"]})
        clean_rows.append(m)
        print(f"  -> {model}: digit={m['digit_acc']:.3f} add_task={m['addition_task_acc']:.3f} "
              f"par_task={m['parity_task_acc']:.3f} invalid={m['n_invalid']}", flush=True)
        json.dump(clean_rows, open(f"{RESULTS}/llm_clean.json", "w"), indent=2)

    # ----------------------------------------------------------- Exp6 noise
    noise_rows = []
    idx = np.arange(N_NOISE)
    for sigma in NOISE_SIGMAS:
        preds = classify_batch(MODEL_NOISE, Xte_np[idx], idx, sigma=sigma)
        m = task_metrics_from_preds(preds, yte_np[idx])
        m.update({"exp": "llm_noise", "model": MODEL_NOISE, "sigma": sigma,
                  "n_images": N_NOISE})
        noise_rows.append(m)
        print(f"[Exp6] {MODEL_NOISE} sigma={sigma}: digit={m['digit_acc']:.3f} "
              f"add_task={m['addition_task_acc']:.3f}", flush=True)
        json.dump(noise_rows, open(f"{RESULTS}/llm_noise.json", "w"), indent=2)

    print(f"\nLLM experiments done in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
