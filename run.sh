#!/usr/bin/env bash

set -euo pipefail

# determinstic setting
export CUBLAS_WORKSPACE_CONFIG=":4096:8"
export PYTHONHASHSEED=0
export MKL_THREADING_LAYER=GNU
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Seed for Python, NumPy, PyTorch and Open3D, read by demo.py.
SEED="${SEED:-0}"

export SEED

# export TQDM_DISABLE=1

python demo.py ...

