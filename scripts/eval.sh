#!/usr/bin/env bash
# Paper Table 1 with the released checkpoints (results/*.json).   scripts/eval.sh [num_gpus=4]
#   1a MaSS13K test: CoordFormer (SEFI) and CoordFormer dense, + MACs on 11-13 Mpx images (1 GPU, separate run)
#   1b DIS5K DIS-TE(1-4), dense
#   1c KPIs test, per-slide Dice (streams the 12 WSIs; the slowest part)
set -e
source "$(dirname "$0")/env.sh"
GPUS=${1:-4}
PORT=${PORT:-$((29500 + RANDOM % 1000))}
RUN="$PYTHON -m torch.distributed.run --nproc_per_node=$GPUS --master_port=$PORT"
mkdir -p results
$RUN tools/eval_mass13k.py --split test --mode sefi  --out results/mass13k_test_sefi.json
$RUN tools/eval_mass13k.py --split test --mode dense --out results/mass13k_test_dense.json
$RUN tools/eval_dis5k.py   --split test --mode dense --out results/dis5k_test_dense.json
$RUN tools/eval_kpis.py    --split test              --out results/kpis_test.json
