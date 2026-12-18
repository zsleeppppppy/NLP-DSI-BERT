#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
exec .conda-env/bin/python -u semantic/server.py
