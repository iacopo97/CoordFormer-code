"""KPIs 2024 Task 2 (WSI level) test (paper Table 1c): per-slide foreground Dice, averaged over the slides.

    torchrun --nproc_per_node 4 tools/eval_kpis.py --split test --out results/kpis_test.json

Each WSI is streamed with OpenSlide in 6144 x 6144 tiles (never loaded whole). Each tile is zero-padded to 6144 if it
is smaller, its global view is a bicubic resize to 2048, every pixel is queried, and the Dice terms are summed per slide.
Images are only divided by 255 (no ImageNet normalisation), as in training.
Slides are dealt round-robin to the ranks; per-slide results are named.
Defaults: configs/kpis_coordformer_s.yaml and checkpoints/coordformer_s_kpis.pth (or the .safetensors from Hugging Face).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import distributed as dist

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from coordformer.datasets import KPIs, kpis_pairs                       # noqa: E402
from coordformer.engine import default_checkpoint, load_eval_model, set_eval_flags  # noqa: E402
from coordformer.inference import predict_kpis_tile                     # noqa: E402
from coordformer.utils import (cleanup_ddp, disable_transparent_hugepages, get_rank, get_world_size,  # noqa: E402
                               is_main, load_config, setup_ddp)

TILE = 6144


def read_region(slide, y, x, h, w, rgb: bool) -> np.ndarray:
    arr = np.asarray(slide.read_region((x, y), 0, (w, h)))
    return arr[..., :3] if rgb else (arr[..., 0] if arr.ndim == 3 else arr)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cfg', default=str(ROOT / 'configs/kpis_coordformer_s.yaml'))
    p.add_argument('--checkpoint', default=default_checkpoint('kpis'))
    p.add_argument('--split', default='test', choices=['val', 'test'])
    p.add_argument('--slides', nargs='*', default=None, help='only slides whose name contains one of these')
    p.add_argument('--limit', type=int, default=None, help='first N slides only')
    p.add_argument('--compile', action='store_true')
    p.add_argument('--no-amp', action='store_true')
    p.add_argument('--out', default=None)
    args = p.parse_args()

    import openslide
    disable_transparent_hugepages()
    cfg = load_config(args.cfg)
    gpu = setup_ddp()
    device = torch.device('cuda', gpu)
    set_eval_flags()
    model = load_eval_model(cfg, args.checkpoint, len(KPIs.CLASSES), device, compile=args.compile)
    P = cfg['MODEL']['PATCH_SIZE']

    root = cfg['DATASET']['ROOT']
    pairs = kpis_pairs(root if os.path.isabs(root) else str(ROOT / root), args.split)
    if args.slides:
        pairs = [pp for pp in pairs if any(s in pp[1] for s in args.slides)]
    if args.limit:
        pairs = pairs[:args.limit]
    if is_main():
        print(f"KPIs {args.split}: {len(pairs)} WSIs")
    local = []
    for img_path, mask_path in pairs[get_rank()::get_world_size()]:
        name = Path(mask_path).stem.replace('_mask', '')
        img_s, mask_s = openslide.OpenSlide(img_path), openslide.OpenSlide(mask_path)
        W, H = img_s.dimensions
        t0 = time.time()
        acc = torch.zeros(3, device=device, dtype=torch.float64)
        for Y in range(0, H, TILE):
            th = min(TILE, H - Y)
            for X in range(0, W, TILE):
                tw = min(TILE, W - X)
                img = np.ascontiguousarray(read_region(img_s, Y, X, th, tw, True))
                mask = read_region(mask_s, Y, X, th, tw, False)
                if mask.max() == 255:
                    mask = mask // 255
                img = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).to(device).float().div_(255.0)
                lbl = torch.from_numpy(np.ascontiguousarray(mask.astype(np.int64))).unsqueeze(0).to(device)
                inter, ps, gs = predict_kpis_tile(model, img, lbl, patch_size=P, tile_size=TILE, amp=not args.no_amp)
                acc += torch.stack([inter, ps, gs])
                del img, lbl
        img_s.close()
        mask_s.close()
        inter, ps, gs = acc.tolist()
        dice = 1.0 if ps + gs == 0 else 2.0 * inter / (ps + gs)
        local.append({'slide': name, 'subset': Path(mask_path).parent.name, 'dice': dice, 'H': H, 'W': W,
                      'inter': inter, 'pred': ps, 'gt': gs})
        print(f"[rank{get_rank()}] {name} {H}x{W}: Dice {dice:.4f} ({time.time() - t0:.0f} s)", flush=True)

    if dist.is_initialized():
        gathered = [None] * get_world_size()
        dist.all_gather_object(gathered, local)
        results = [r for g in gathered for r in g]
    else:
        results = local
    if is_main() and results:
        results.sort(key=lambda r: r['slide'])
        mdice = float(np.mean([r['dice'] for r in results]))
        for r in results:
            print(f"  {r['subset']:>7s}  {r['slide']:<40s} {r['dice']:.6f}")
        print(f"KPIs {args.split}: per-slide mean Dice {mdice:.4f} over {len(results)} slides")
        if args.out:
            os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
            with open(args.out, 'w') as f:
                json.dump({'checkpoint': args.checkpoint, 'split': args.split, 'mDice': mdice, 'slides': results},
                          f, indent=1)
    cleanup_ddp()


if __name__ == '__main__':
    main()
