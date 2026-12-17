#!/usr/bin/env bash
# Table 1 evaluations with torch.compile (results/*_compile.json), to compare with scripts/eval.sh (eager).
# Compiled kernels round differently, so expect small differences from the eager / paper numbers.
#   scripts/eval_compile.sh [num_gpus=4]
set -e
source "$(dirname "$0")/env.sh"
GPUS=${1:-4}
PORT=${PORT:-$((29500 + RANDOM % 1000))}
RUN="$PYTHON -m torch.distributed.run --nproc_per_node=$GPUS --master_port=$PORT"
mkdir -p results
$RUN tools/eval_mass13k.py --split test --mode sefi  --compile --out results/mass13k_test_sefi_compile.json
$RUN tools/eval_mass13k.py --split test --mode dense --compile --out results/mass13k_test_dense_compile.json
$RUN tools/eval_dis5k.py   --split test --mode dense --compile --out results/dis5k_test_dense_compile.json
$RUN tools/eval_kpis.py    --split test              --compile --out results/kpis_test_compile.json
