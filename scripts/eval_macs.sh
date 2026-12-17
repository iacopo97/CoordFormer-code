#!/usr/bin/env bash
# MACs of CoordFormer (SEFI) averaged over the MaSS13K images of 11-13 Mpx. 1 GPU.
# The paper's 6430* G (Table 1a and the SEFI ablation) is measured on the validation set.
#   scripts/eval_macs.sh [split=val]
set -e
source "$(dirname "$0")/env.sh"
SPLIT=${1:-val}
"$PYTHON" tools/eval_mass13k.py --split "$SPLIT" --mode sefi --macs --out "results/mass13k_${SPLIT}_sefi_macs.json"
