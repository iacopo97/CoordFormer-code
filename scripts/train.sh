#!/usr/bin/env bash
# Train CoordFormer-S.   scripts/train.sh <config> [num_gpus=4] [extra args for tools/train.py, e.g. --resume auto]
#   scripts/train.sh configs/mass13k_coordformer_s.yaml 4
#   CUDA_VISIBLE_DEVICES=0,1 scripts/train.sh configs/dis5k_coordformer_s_compile.yaml 2 --resume auto
set -e
source "$(dirname "$0")/env.sh"
CFG=$1; GPUS=${2:-4}; shift; shift || true
PORT=${PORT:-$((29500 + RANDOM % 1000))}
"$PYTHON" -m torch.distributed.run --nproc_per_node="$GPUS" --master_port="$PORT" tools/train.py --cfg "$CFG" "$@"
