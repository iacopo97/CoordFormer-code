"""DIS5K evaluation (paper Table 1b): F_max, F_w, MAE, S_m, E_mean, HCE (+ mIoU, mBIoU) on the binary prediction.

    torchrun --nproc_per_node 4 tools/eval_dis5k.py --split test        # DIS-TE1..4 together, dense (paper numbers)
    torchrun --nproc_per_node 4 tools/eval_dis5k.py --split TE2         # one test subset
    torchrun --nproc_per_node 4 tools/eval_dis5k.py --split val --mode sefi    # what training selects on (DIS-VD)

Defaults: configs/dis5k_coordformer_s.yaml and checkpoints/coordformer_s_dis5k.pth (or the .safetensors from Hugging Face).
"""
import argparse
import json
import os
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from coordformer.datasets import build_dataset                                     # noqa: E402
from coordformer.engine import default_checkpoint, evaluate_dis5k, format_table, load_eval_model, to_jsonable  # noqa: E402
from coordformer.utils import (FirstN, ShardSampler, cleanup_ddp, disable_transparent_hugepages, is_main,  # noqa
                               load_config, setup_ddp)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cfg', default=str(ROOT / 'configs/dis5k_coordformer_s.yaml'))
    p.add_argument('--checkpoint', default=default_checkpoint('dis5k'))
    p.add_argument('--split', default='test', help='val | test | TE1 | TE2 | TE3 | TE4')
    p.add_argument('--mode', default='dense', choices=['sefi', 'dense'])
    p.add_argument('--compile', action='store_true')
    p.add_argument('--no-amp', action='store_true')
    p.add_argument('--limit', type=int, default=None)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--pred-dir', default=None)
    p.add_argument('--out', default=None)
    args = p.parse_args()

    disable_transparent_hugepages()
    cfg = load_config(args.cfg)
    gpu = setup_ddp()
    device = torch.device('cuda', gpu)
    ds = build_dataset(cfg, args.split)
    if args.limit:
        ds = FirstN(ds, args.limit)
    loader = DataLoader(ds, batch_size=1, num_workers=args.workers, sampler=ShardSampler(ds))
    model = load_eval_model(cfg, args.checkpoint, ds.n_classes, device, compile=args.compile)
    res = evaluate_dis5k(model, loader, device, mode=args.mode, amp=not args.no_amp, pred_dir=args.pred_dir)
    if is_main():
        print(format_table(res))
        print(f"DIS5K {args.split} [{args.mode}] over {res['images']} images")
        if args.out:
            os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
            with open(args.out, 'w') as f:
                json.dump({'checkpoint': args.checkpoint, 'split': args.split, 'mode': args.mode,
                           **to_jsonable(res)}, f, indent=1)
    cleanup_ddp()


if __name__ == '__main__':
    main()
