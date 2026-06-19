"""Common utilities for the 'Right Answer, Wrong Reasons' NeSy study.

Implements:
- reproducible seeding & device selection
- MNIST + index-based MNIST-addition data loading (and derived parity-sum labels)
- a LeNet-style DigitCNN shared (Siamese) across both images
- the marginalization NeSy head (addition = convolution; parity = parity-marginal)
- a pure-neural CNN baseline head
- grounding metrics: task accuracy, raw & permutation-aligned digit accuracy, gap
"""
import os, json, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

DATA_ROOT = "datasets/mnist"
PAIRS_DIR = "datasets/mnist_addition"


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------------------------------- data
def load_mnist_tensors():
    """Return (train_images[60000,1,28,28] float in [0,1], train_labels,
    test_images, test_labels) from the locally prepared torchvision MNIST."""
    import torchvision
    tr = torchvision.datasets.MNIST(root=DATA_ROOT, train=True, download=False)
    te = torchvision.datasets.MNIST(root=DATA_ROOT, train=False, download=False)
    Xtr = (tr.data.float() / 255.0).unsqueeze(1)
    Xte = (te.data.float() / 255.0).unsqueeze(1)
    return Xtr, tr.targets.clone(), Xte, te.targets.clone()


def load_pairs(split: str):
    with open(os.path.join(PAIRS_DIR, f"{split}.json")) as f:
        return json.load(f)


def pairs_to_arrays(pairs):
    """Vectorize a list of pair dicts into index/label arrays."""
    ia = np.array([p["img_a"] for p in pairs], dtype=np.int64)
    ib = np.array([p["img_b"] for p in pairs], dtype=np.int64)
    da = np.array([p["digit_a"] for p in pairs], dtype=np.int64)
    db = np.array([p["digit_b"] for p in pairs], dtype=np.int64)
    s = np.array([p["sum"] for p in pairs], dtype=np.int64)
    return ia, ib, da, db, s


# --------------------------------------------------------------------------- model
class DigitCNN(nn.Module):
    """LeNet-style CNN: image -> logits over 10 digits.
    This is the shared perception module (Siamese: same weights for both images)."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 6, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2),   # 28->14
            nn.Conv2d(6, 16, 5), nn.ReLU(), nn.MaxPool2d(2),            # 14->5
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(16 * 5 * 5, 120), nn.ReLU(),
            nn.Linear(120, 84), nn.ReLU(), nn.Linear(84, 10),
        )

    def forward(self, x):
        return self.classifier(self.features(x))  # logits [B,10]


_SUM_GID = None  # cached [100] group ids (i+j) for the vectorized conv


def addition_marginal(log_pa, log_pb):
    """Given log-probs over digits for two images, return log P(sum=s), s in 0..18,
    via the convolution P(sum) = p_a * p_b, computed stably in log-space.
    Vectorized: group the 10x10 joint by anti-diagonal (i+j) and logsumexp per group.
    log_pa,log_pb: [B,10]  ->  [B,19]."""
    global _SUM_GID
    B = log_pa.shape[0]
    dev = log_pa.device
    if _SUM_GID is None or _SUM_GID.device != dev:
        ar = torch.arange(10, device=dev)
        _SUM_GID = (ar.view(10, 1) + ar.view(1, 10)).reshape(100)  # values 0..18
    log_joint = (log_pa.unsqueeze(2) + log_pb.unsqueeze(1)).reshape(B, 100)  # [B,100]
    m = log_joint.max(dim=1, keepdim=True).values                            # [B,1] stability
    ex = (log_joint - m).exp()
    out = log_joint.new_zeros(B, 19)
    out.index_add_(1, _SUM_GID, ex)              # sum exp within each anti-diagonal
    return out.clamp_min(1e-30).log() + m        # log P(sum=s)


def parity_marginal(log_pa, log_pb):
    """Return log P(parity), parity in {0,1} where parity = (a+b) mod 2.
    (a+b) is odd iff exactly one of a,b is odd. [B,10],[B,10] -> [B,2]."""
    pa = log_pa.exp(); pb = log_pb.exp()
    odd_a = pa[:, 1::2].sum(1); even_a = pa[:, 0::2].sum(1)
    odd_b = pb[:, 1::2].sum(1); even_b = pb[:, 0::2].sum(1)
    p_odd = odd_a * even_b + even_a * odd_b          # exactly one odd
    p_even = even_a * even_b + odd_a * odd_b
    out = torch.stack([p_even, p_odd], dim=1).clamp_min(1e-12).log()
    return out  # log P(parity=k)


class CNNBaseline(nn.Module):
    """Pure-neural control: concatenated CNN features of both images -> answer head.
    No symbolic structure; trained directly on the task label."""

    def __init__(self, n_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 6, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(6, 16, 5), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(),
            nn.Linear(16 * 5 * 5, 120), nn.ReLU(),
        )
        self.head = nn.Sequential(nn.Linear(240, 128), nn.ReLU(), nn.Linear(128, n_classes))

    def forward(self, xa, xb):
        fa = self.features(xa); fb = self.features(xb)
        return self.head(torch.cat([fa, fb], dim=1))


# --------------------------------------------------------------------------- metrics
def permutation_aligned_accuracy(true_digits, pred_digits, n=10):
    """Best digit accuracy achievable by a single global relabeling of predictions.
    Uses the Hungarian algorithm on the confusion matrix. Returns (aligned_acc, perm)
    where perm[p] = assigned true label. Large (aligned - raw) gap => the model learned
    a *permuted* but internally-consistent symbol code (a structural shortcut)."""
    true_digits = np.asarray(true_digits); pred_digits = np.asarray(pred_digits)
    conf = np.zeros((n, n), dtype=np.int64)
    for t, p in zip(true_digits, pred_digits):
        conf[p, t] += 1  # rows = predicted cluster, cols = true label
    row, col = linear_sum_assignment(-conf)
    perm = {int(r): int(c) for r, c in zip(row, col)}
    aligned = sum(conf[r, c] for r, c in zip(row, col)) / conf.sum()
    return float(aligned), perm


def grounding_report(true_digits, pred_digits):
    raw = float((np.asarray(true_digits) == np.asarray(pred_digits)).mean())
    aligned, perm = permutation_aligned_accuracy(true_digits, pred_digits)
    return {"digit_acc_raw": raw, "digit_acc_aligned": aligned, "perm": perm}
