"""Run the trained-model experiments (Exp 1-4) and save raw results to results/.

Exp1/2: data-efficiency curves for NeSy vs CNN baseline on Addition AND Parity-Sum,
        reporting task accuracy, digit (symbol) grounding, and the grounding gap.
Exp3:   seed variance is captured by running multiple seeds (analysis reads the std).
Exp4:   mitigations on Parity-Sum (digit-label supervision; marginal prior).
"""
import os, json, time, argparse
import numpy as np
import torch
from src.common import (load_mnist_tensors, load_pairs, pairs_to_arrays, get_device,
                        set_seed)
from src.train import train_nesy, eval_nesy, train_baseline, eval_baseline

SEEDS = [0, 1, 2, 3, 4]
SIZES = [1000, 3000, 7500, 15000, 30000]
EPOCHS = 10
BS = 256
RESULTS = "results"


def make_task_arrays(arr, task):
    ia, ib, da, db, s = arr
    label = s if task == "addition" else ((da + db) % 2)
    return (ia, ib, da, db, label)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="fewer seeds/sizes for a smoke run")
    args = ap.parse_args()
    seeds = SEEDS[:2] if args.quick else SEEDS
    sizes = [1000, 7500, 30000] if args.quick else SIZES

    dev = get_device()
    print("device:", dev, "| torch", torch.__version__)
    Xtr, ytr, Xte, yte = load_mnist_tensors()
    Xtr = Xtr.to(dev); Xte = Xte.to(dev)
    yte_np = yte.numpy()
    tr_arr = pairs_to_arrays(load_pairs("train"))
    te_arr = pairs_to_arrays(load_pairs("test"))
    t_start = time.time()

    # ---------------------------------------------------------------- Exp 1 & 2
    rows = []
    for task in ["addition", "parity"]:
        te_t = make_task_arrays(te_arr, task)
        for size in sizes:
            for seed in seeds:
                # deterministic subsample of training pairs
                rng = np.random.default_rng(seed)
                sel = rng.choice(len(tr_arr[0]), size=size, replace=False)
                sub = tuple(a[sel] for a in tr_arr)
                tr_t = make_task_arrays(sub, task)

                t0 = time.time()
                net = train_nesy(Xtr, tr_t, task, seed=seed, epochs=EPOCHS, bs=BS, device=dev)
                r = eval_nesy(net, Xte, te_t, task, Xte, yte_np, device=dev)
                r.pop("perm", None)
                dt = time.time() - t0
                rows.append({"exp": "data_efficiency", "method": "nesy", "task": task,
                             "size": size, "seed": seed, "train_time_s": round(dt, 1), **r})

                t0 = time.time()
                bnet = train_baseline(Xtr, tr_t, task, seed=seed, epochs=EPOCHS, bs=BS, device=dev)
                rb = eval_baseline(bnet, Xte, te_t, task, device=dev)
                rows.append({"exp": "data_efficiency", "method": "baseline", "task": task,
                             "size": size, "seed": seed, "train_time_s": round(time.time()-t0, 1),
                             **rb})
                print(f"[{task} n={size} s={seed}] NeSy task={r['task_acc']:.3f} "
                      f"digit={r['digit_acc_raw']:.3f} gap={r['grounding_gap']:+.3f} | "
                      f"CNN task={rb['task_acc']:.3f} ({dt:.0f}s)")
            json.dump(rows, open(f"{RESULTS}/data_efficiency.json", "w"), indent=2)

    # ---------------------------------------------------------------- Exp 4 mitigations
    mit_rows = []
    task = "parity"; size = 7500
    te_t = make_task_arrays(te_arr, task)
    configs = ([{"n_digit_labels": k, "prior_weight": 0.0} for k in [0, 10, 50, 100, 500]] +
               [{"n_digit_labels": 0, "prior_weight": w} for w in [0.1, 1.0]])
    for cfg in configs:
        for seed in seeds:
            rng = np.random.default_rng(seed)
            sel = rng.choice(len(tr_arr[0]), size=size, replace=False)
            sub = tuple(a[sel] for a in tr_arr)
            tr_t = make_task_arrays(sub, task)
            net = train_nesy(Xtr, tr_t, task, seed=seed, epochs=EPOCHS, bs=BS, device=dev, **cfg)
            r = eval_nesy(net, Xte, te_t, task, Xte, yte_np, device=dev); r.pop("perm", None)
            mit_rows.append({"exp": "mitigation", "task": task, "size": size, "seed": seed,
                             **cfg, **r})
            print(f"[mitig labels={cfg['n_digit_labels']} prior={cfg['prior_weight']} s={seed}] "
                  f"task={r['task_acc']:.3f} digit={r['digit_acc_raw']:.3f} gap={r['grounding_gap']:+.3f}")
        json.dump(mit_rows, open(f"{RESULTS}/mitigation.json", "w"), indent=2)

    print(f"\nTOTAL training-experiment time: {(time.time()-t_start)/60:.1f} min")


if __name__ == "__main__":
    main()
