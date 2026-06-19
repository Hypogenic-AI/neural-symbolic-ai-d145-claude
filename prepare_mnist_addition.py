"""Download MNIST and generate the canonical neuro-symbolic MNIST-addition dataset.
Single-digit addition: pairs of MNIST images (a,b) labeled only with sum a+b (0..18).
Digit labels withheld -> weak/distant supervision benchmark used by DeepProbLog,
Scallop, Semantic Loss, NeurASP, Dolphin."""
import json, random, os
import torchvision
import numpy as np

random.seed(0)
root = "datasets/mnist"
os.makedirs(root, exist_ok=True)
train = torchvision.datasets.MNIST(root=root, train=True, download=True)
test  = torchvision.datasets.MNIST(root=root, train=False, download=True)
print("MNIST train", len(train), "test", len(test))

def make_pairs(ds, n_pairs, split):
    idx = list(range(len(ds)))
    random.shuffle(idx)
    pairs = []
    for i in range(n_pairs):
        a = idx[2*i]; b = idx[2*i+1]
        da = int(ds.targets[a]); db = int(ds.targets[b])
        pairs.append({"img_a": a, "img_b": b, "digit_a": da, "digit_b": db, "sum": da+db})
    out = f"datasets/mnist_addition/{split}.json"
    os.makedirs("datasets/mnist_addition", exist_ok=True)
    json.dump(pairs, open(out,"w"))
    return pairs

tr = make_pairs(train, 30000, "train")   # 30k pairs (60k imgs)
te = make_pairs(test, 5000, "test")      # 5k pairs (10k imgs)
print("train pairs", len(tr), "test pairs", len(te))

# small human-readable sample (digit labels included for documentation only)
os.makedirs("datasets/mnist_addition/samples", exist_ok=True)
json.dump(tr[:10], open("datasets/mnist_addition/samples/train_sample.json","w"), indent=2)
# sum distribution sanity check
from collections import Counter
print("sum distribution (train):", dict(sorted(Counter(p['sum'] for p in tr).items())))
print("DONE")
