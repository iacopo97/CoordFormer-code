#!/usr/bin/env bash
# Paper Fig. 5 (CoordFormer side): time / peak memory vs resolution and query batch, MaSS13K model, one GPU.
# Use an idle GPU: timings are meaningless on a GPU shared with other jobs.   CUDA_VISIBLE_DEVICES=0 scripts/benchmark.sh
set -e
source "$(dirname "$0")/env.sh"
"$PYTHON" tools/benchmark_mass13k.py                     # dense + SEFI, eager
"$PYTHON" tools/benchmark_mass13k.py --compile           # same, torch.compile
