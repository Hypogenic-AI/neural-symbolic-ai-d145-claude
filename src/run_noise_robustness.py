"""Exp 6 (trained side): noise robustness of the trained NeSy perception module.

Train a full-data NeSy model (addition) per seed, then evaluate digit + sum task
accuracy on the SAME test image subset used by the VLM, under increasing Gaussian
noise. This makes the trained-CNN vs frozen-VLM degradation curves directly
comparable (same images, same sigmas)."""
import json, time
import numpy as np
import torch
import torch.nn.functional as F
from src.common import (load_mnist_tensors, load_pairs, pairs_to_arrays, get_device,
                        addition_marginal)
from src.train import train_nesy
from src.llm_perception import add_noise

RESULTS = "results"
N_NOISE = 400
NOISE_SIGMAS = [0.0, 0.25, 0.5, 1.0]
SEEDS = [0, 1, 2]


@torch.no_grad()
def eval_noisy(net, imgs_noised, true_digits, dev):
    """imgs_noised: [M,1,28,28] tensor. Returns digit acc + paired addition task acc."""
    logits = net(imgs_noised)
    preds = logits.argmax(1).cpu().numpy()
    digit_acc = float((preds == true_digits).mean())
    # pair consecutive images
    log_p = F.log_softmax(logits, 1)
    npairs = len(preds) // 2
    la, lb = log_p[0:2*npairs:2], log_p[1:2*npairs:2]
    sum_pred = addition_marginal(la, lb).argmax(1).cpu().numpy()
    ta, tb = true_digits[0:2*npairs:2], true_digits[1:2*npairs:2]
    sum_acc = float((sum_pred == (ta + tb)).mean())
    return digit_acc, sum_acc


def main():
    dev = get_device()
    Xtr, ytr, Xte, yte = load_mnist_tensors()
    Xtr = Xtr.to(dev)
    yte_np = yte.numpy()
    tr_arr = pairs_to_arrays(load_pairs("train"))
    tr_t = (tr_arr[0], tr_arr[1], tr_arr[2], tr_arr[3], tr_arr[4])  # addition labels

    idx = np.arange(N_NOISE)
    sub_imgs01 = Xte[idx].squeeze(1).numpy()  # [N,28,28]
    sub_true = yte_np[idx]

    rows = []
    for seed in SEEDS:
        net = train_nesy(Xtr, tr_t, "addition", seed=seed, epochs=10, bs=256, device=dev)
        net.eval()
        for sigma in NOISE_SIGMAS:
            noised = np.stack([add_noise(sub_imgs01[k], sigma, idx[k]) for k in range(len(idx))])
            t = torch.as_tensor(noised, dtype=torch.float32, device=dev).unsqueeze(1)
            d_acc, s_acc = eval_noisy(net, t, sub_true, dev)
            rows.append({"exp": "nesy_noise", "method": "trained_nesy", "seed": seed,
                         "sigma": sigma, "digit_acc": d_acc, "addition_task_acc": s_acc})
            print(f"[trained NeSy seed{seed} sig={sigma}] digit={d_acc:.3f} sum={s_acc:.3f}")
        json.dump(rows, open(f"{RESULTS}/nesy_noise.json", "w"), indent=2)
    print("done")


if __name__ == "__main__":
    main()
