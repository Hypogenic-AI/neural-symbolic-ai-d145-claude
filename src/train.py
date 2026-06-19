"""Training & evaluation for the NeSy marginalization model, the CNN baseline,
and the mitigated variants (digit supervision / marginal prior)."""
import numpy as np
import torch
import torch.nn.functional as F
from src.common import (DigitCNN, CNNBaseline, addition_marginal, parity_marginal,
                        grounding_report, set_seed)


def _batches(n, bs, shuffle=True, seed=0):
    idx = np.arange(n)
    if shuffle:
        rng = np.random.default_rng(seed)
        rng.shuffle(idx)
    for i in range(0, n, bs):
        yield idx[i:i + bs]


def marginal_logprob(task, log_pa, log_pb):
    return addition_marginal(log_pa, log_pb) if task == "addition" else parity_marginal(log_pa, log_pb)


def train_nesy(Xtr_imgs, pairs_arr, task, *, seed=42, epochs=10, bs=64, lr=1e-3,
               device="cuda", n_digit_labels=0, prior_weight=0.0, log_every=None):
    """Train the Siamese marginalization NeSy model.

    Xtr_imgs: [N,1,28,28] tensor of all candidate images (on device).
    pairs_arr: (ia, ib, da, db, label) arrays; label is sum (addition) or parity.
    n_digit_labels: number of (image,digit) pairs to *also* supervise directly
                    (mitigation 1). Drawn from the pair images, seeded.
    prior_weight: weight on KL(batch-mean prediction || uniform) (mitigation 2),
                  encouraging the classifier to use all 10 symbols.
    """
    set_seed(seed)
    ia, ib, da, db, label = pairs_arr
    label_t = torch.as_tensor(label, device=device)
    net = DigitCNN().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr)

    # mitigation 1: pick a few directly-labeled digit images (image idx -> true digit)
    sup_imgs = sup_lbls = None
    if n_digit_labels > 0:
        rng = np.random.default_rng(1000 + seed)
        all_img = np.concatenate([ia, ib]); all_dig = np.concatenate([da, db])
        sel = rng.choice(len(all_img), size=min(n_digit_labels, len(all_img)), replace=False)
        sup_imgs = torch.as_tensor(all_img[sel], device=device)
        sup_lbls = torch.as_tensor(all_dig[sel], device=device)

    n = len(ia)
    for ep in range(epochs):
        net.train(); tot = 0.0
        for b in _batches(n, bs, seed=seed * 100 + ep):
            xa = Xtr_imgs[ia[b]]; xb = Xtr_imgs[ib[b]]
            log_pa = F.log_softmax(net(xa), dim=1)
            log_pb = F.log_softmax(net(xb), dim=1)
            log_ans = marginal_logprob(task, log_pa, log_pb)
            loss = F.nll_loss(log_ans, label_t[b])
            if prior_weight > 0:
                mean_p = torch.cat([log_pa.exp(), log_pb.exp()], 0).mean(0).clamp_min(1e-9)
                # KL(mean || uniform) = sum mean*log(mean*10)
                loss = loss + prior_weight * (mean_p * (mean_p * 10).log()).sum()
            if sup_imgs is not None:
                log_sup = F.log_softmax(net(Xtr_imgs[sup_imgs]), dim=1)
                loss = loss + F.nll_loss(log_sup, sup_lbls)
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item()
        if log_every and (ep % log_every == 0 or ep == epochs - 1):
            print(f"    [nesy {task} seed{seed}] ep{ep} loss={tot/ (n/bs):.4f}")
    return net


def train_baseline(Xtr_imgs, pairs_arr, task, *, seed=42, epochs=10, bs=64, lr=1e-3,
                   device="cuda"):
    """Train the pure-neural CNN baseline on the task label (no symbolic layer)."""
    set_seed(seed)
    ia, ib, da, db, label = pairs_arr
    n_classes = 19 if task == "addition" else 2
    label_t = torch.as_tensor(label, device=device)
    net = CNNBaseline(n_classes).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    n = len(ia)
    for ep in range(epochs):
        net.train()
        for b in _batches(n, bs, seed=seed * 100 + ep):
            logits = net(Xtr_imgs[ia[b]], Xtr_imgs[ib[b]])
            loss = F.cross_entropy(logits, label_t[b])
            opt.zero_grad(); loss.backward(); opt.step()
    return net


@torch.no_grad()
def eval_nesy(net, Xte_imgs, te_pairs_arr, task, Xte_for_digits, te_digit_labels,
              device="cuda", bs=512):
    """Return dict with task_acc + grounding (digit) metrics.
    Xte_for_digits/te_digit_labels: individual test images + true digits (for grounding)."""
    net.eval()
    ia, ib, da, db, label = te_pairs_arr
    # task accuracy
    correct = 0; n = len(ia)
    for i in range(0, n, bs):
        xa = Xte_imgs[ia[i:i+bs]]; xb = Xte_imgs[ib[i:i+bs]]
        log_pa = F.log_softmax(net(xa), 1); log_pb = F.log_softmax(net(xb), 1)
        pred = marginal_logprob(task, log_pa, log_pb).argmax(1).cpu().numpy()
        correct += (pred == label[i:i+bs]).sum()
    task_acc = correct / n
    # digit grounding on individual images
    preds = []
    for i in range(0, len(Xte_for_digits), bs):
        logits = net(Xte_for_digits[i:i+bs])
        preds.append(logits.argmax(1).cpu().numpy())
    preds = np.concatenate(preds)
    g = grounding_report(te_digit_labels, preds)
    g["task_acc"] = float(task_acc)
    g["grounding_gap"] = float(task_acc - g["digit_acc_raw"])
    return g


@torch.no_grad()
def eval_baseline(net, Xte_imgs, te_pairs_arr, task, device="cuda", bs=512):
    net.eval()
    ia, ib, da, db, label = te_pairs_arr
    correct = 0; n = len(ia)
    for i in range(0, n, bs):
        logits = net(Xte_imgs[ia[i:i+bs]], Xte_imgs[ib[i:i+bs]])
        pred = logits.argmax(1).cpu().numpy()
        correct += (pred == label[i:i+bs]).sum()
    return {"task_acc": float(correct / n)}
