# Datasets

This directory contains datasets for the neural-symbolic learning project. Raw data
files are **not** committed to git (see `.gitignore`); reproduce them with the
download instructions below. Small human-readable samples live under
`mnist_addition/samples/`.

---

## Dataset 1: MNIST (raw)

### Overview
- **Source**: `torchvision.datasets.MNIST` (downloaded automatically)
- **Size**: 60,000 train + 10,000 test grayscale 28×28 digit images
- **Format**: torchvision binary (`datasets/mnist/MNIST/raw/`)
- **Task**: digit classification (used here only as a perception component)
- **License**: MNIST is freely available for research (Creative Commons-like terms)

### Download
```bash
bash datasets/download_mnist.sh          # or: python prepare_mnist_addition.py
```

---

## Dataset 2: MNIST-Addition (the core neuro-symbolic benchmark)

This is the **canonical weak-supervision benchmark** for neuro-symbolic learning,
introduced by DeepProbLog and reused by Scallop, Semantic Loss, NeurASP, and
Dolphin. The model sees a **pair of MNIST images** `(a, b)` and is supervised
**only with their sum** `a + b ∈ {0,…,18}`. The individual digit labels are
**withheld** at training time — the system must learn to recognize digits using
only the arithmetic constraint as distant supervision. This is exactly the
setting where injecting symbolic knowledge (the `+` relation) is expected to beat
a purely neural baseline in data efficiency and accuracy.

### Overview
- **Source**: generated from MNIST by `prepare_mnist_addition.py` (seed = 0)
- **Size**: 30,000 train pairs (uses all 60k train images), 5,000 test pairs
- **Format**: JSON list of records
- **Task**: weakly-supervised structured prediction (predict sum; evaluate digit accuracy too)
- **Splits**: `train.json` (30,000), `test.json` (5,000)
- **Label distribution**: triangular over sums 0–18 (peak at 9), as expected from
  summing two uniform digits.

### Record schema
```json
{
  "img_a": 24413,    // index into the MNIST split (train for train.json)
  "img_b": 42772,    // index into the MNIST split
  "digit_a": 9,      // ground-truth digit — FOR EVALUATION ONLY, do not train on it
  "digit_b": 7,      // ground-truth digit — FOR EVALUATION ONLY
  "sum": 16          // the ONLY training label
}
```
> ⚠️ Train using only `sum`. `digit_a`/`digit_b` are provided so the experiment
> runner can report digit-level accuracy (a standard secondary metric), not for
> supervision.

### Download / regenerate
```bash
bash datasets/download_mnist.sh
```
This downloads MNIST and writes `datasets/mnist_addition/{train,test}.json`.

### Loading
```python
import json, torchvision
import torchvision.transforms as T

tf = T.Compose([T.ToTensor(), T.Normalize((0.1307,), (0.3081,))])
mnist_train = torchvision.datasets.MNIST("datasets/mnist", train=True,  download=True, transform=tf)
mnist_test  = torchvision.datasets.MNIST("datasets/mnist", train=False, download=True, transform=tf)

pairs = json.load(open("datasets/mnist_addition/train.json"))
rec = pairs[0]
img_a, _ = mnist_train[rec["img_a"]]   # tensor [1,28,28]
img_b, _ = mnist_train[rec["img_b"]]
target_sum = rec["sum"]                # the supervision signal
```

### Sample data
See `mnist_addition/samples/train_sample.json` (first 10 records).

### Notes / scaling knobs
- **Multi-digit addition** (e.g. 2-/3-/4-digit numbers) is the standard scaling
  axis (DeepProbLog, Dolphin "Sum-N"). To create it, concatenate `N` digit images
  per number; the symbolic program stays `number = Σ digit·10^k`. The current
  generator does single-digit; extend `prepare_mnist_addition.py` to vary digits
  per operand for harder settings.
- **Reduced-data regime**: subsample `train.json` to 1k/5k pairs to demonstrate
  the data-efficiency advantage of symbolic knowledge over the neural baseline.
- Reference implementations expecting this format: `code/deepproblog/.../examples/MNIST`,
  `code/dolphin/experiments/mnist`, `code/neurasp/examples/mnistAdd`.
