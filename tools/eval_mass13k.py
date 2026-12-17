"""MaSS13K evaluation (paper Table 1a): mIoU, mBIoU, mBF1 at full resolution, optionally MACs on the 11-13 Mpx images.

    torchrun --nproc_per_node 4 tools/eval_mass13k.py --split test                    # CoordFormer (SEFI)
    torchrun --nproc_per_node 4 tools/eval_mass13k.py --split test --mode dense       # CoordFormer dense
    python tools/eval_mass13k.py --split val --macs                                   # GMACs ("6430*", val set)

Defaults: configs/mass13k_coordformer_s.yaml and checkpoints/coordformer_s_mass13k.pth (or the .safetensors from Hugging Face).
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
from coordformer.engine import default_checkpoint, evaluate_mass13k, format_table, load_eval_model, to_jsonable  # noqa: E402
from coordformer.utils import (FirstN, ShardSampler, cleanup_ddp, disable_transparent_hugepages, is_main,  # noqa
                               load_config, setup_ddp)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cfg', default=str(ROOT / 'configs/mass13k_coordformer_s.yaml'))
    p.add_argument('--checkpoint', default=default_checkpoint('mass13k'))
    p.add_argument('--split', default='test', choices=['val', 'test'])
    p.add_argument('--mode', default='sefi', choices=['sefi', 'dense'])
    p.add_argument('--macs', action='store_true', help='count MACs (FlopCounterMode; slower)')
    p.add_argument('--compile', action='store_true', help='torch.compile the inference forward')
    p.add_argument('--no-amp', action='store_true')
    p.add_argument('--limit', type=int, default=None, help='first N images only')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--pred-dir', default=None, help='save colour predictions here')
    p.add_argument('--out', default=None, help='write the results as JSON')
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
    res = evaluate_mass13k(model, loader, device, mode=args.mode, amp=not args.no_amp, count_macs=args.macs,
                           pred_dir=args.pred_dir)
    if is_main():
        print(format_table(res))
        line = (f"MaSS13K {args.split} [{args.mode}] mIoU {res['mIoU']:.2f}  mBIoU {res['mBIoU']:.2f}  "
                f"mBF1 {res['mBF1']:.4f}  coord usage {100 * res['coord_usage']:.1f}%  "
                f"{res['time_ms_per_image']:.0f} ms/img over {res['images']} images")
        if 'GMACs_12Mpx' in res:
            line += f"  GMACs(11-13 Mpx) {res['GMACs_12Mpx']:.0f} over {res['images_12Mpx']} images"
        print(line)
        if args.out:
            os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
            with open(args.out, 'w') as f:
                json.dump({'checkpoint': args.checkpoint, 'split': args.split, 'mode': args.mode,
                           **to_jsonable(res)}, f, indent=1)
    cleanup_ddp()


if __name__ == '__main__':
    main()
