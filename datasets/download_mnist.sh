#!/usr/bin/env bash
# Reproduce the MNIST-addition dataset used in this project.
# Requires: torchvision, numpy (installed in the project .venv).
set -e
cd "$(dirname "$0")/.."
source .venv/bin/activate 2>/dev/null || true
python prepare_mnist_addition.py
