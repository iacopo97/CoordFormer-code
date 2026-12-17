"""Inference time and peak GPU memory of CoordFormer vs. image resolution and query batch (paper Fig. 5, MaSS13K model).

    CUDA_VISIBLE_DEVICES=0 python tools/benchmark_mass13k.py                     # dense + SEFI, eager
    CUDA_VISIBLE_DEVICES=0 python tools/benchmark_mass13k.py --compile           # same with torch.compile

Protocol, on one GPU, with synthetic N(0,1) images (the cost does not depend on the content):
* warm-up: 20 predictions at 1000 x 1000 with 20000 queries per call;
* for each resolution (8000x8000, 3000x4000, 2000x4000) and query batch (50000, 9000, 1000 queries per call):
  10 predictions, each after torch.cuda.empty_cache() + reset_peak_memory_stats(), timed with CUDA events.
  Reported: mean time, and the max over the 10 runs of the peak allocated / reserved memory.
* The full-res image buffer and the 2048^2 global view are prepared before timing, and the
  coordinates are moved from the CPU chunk by chunk inside the timed region.
* dense: every pixel is queried and the argmax is written into a uint8 (H, W) map.
* sefi : a timing simulation of SEFI with a fixed budget: the coarse stride-8 logits (zeros) go through the
  semantic Sobel / upsample / dilate / AND-with-image-edges steps of SEFI, then the first 14% of the pixels (raster
  order; the measured MaSS13K coordinate usage) are queried and their logits written into the fp16 (C, H, W) map.
  The coarse grid itself is not queried.
With --compile, the last query chunk is padded to the batch size so that one graph per batch size is compiled, and one
untimed prediction is made for each (resolution, batch) before timing.
"""
import argparse
import json
import os
import sys
import time
from contextlib import nullcontext
from math import ceil
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from coordformer.engine import default_checkpoint, load_eval_model  # noqa: E402
from coordformer.inference import dilate_bool, extract_patches, sobel_per_class_from_logits      # noqa: E402
from coordformer.utils import load_config                                                        # noqa: E402

SEFI_BUDGET = 0.14


def sobel_edges(img: torch.Tensor) -> torch.Tensor:
    """Image-edge mask of SEFI (Rec.709 luma, reflect-padded 3x3 Sobel, per-image max-normalised, >= 0.1)."""
    w = torch.tensor([0.2126, 0.7152, 0.0722], device=img.device, dtype=img.dtype).view(1, 3, 1, 1)
    x = F.pad((img * w).sum(dim=1, keepdim=True), (1, 1, 1, 1), mode='reflect')
    kx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]], device=img.device, dtype=img.dtype)
    ky = torch.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]], device=img.device, dtype=img.dtype)
    gx, gy = F.conv2d(x, kx.view(1, 1, 3, 3)), F.conv2d(x, ky.view(1, 1, 3, 3))
    mag = torch.sqrt(gx * gx + gy * gy + 1e-12)
    return (mag / (mag.amax(dim=(-2, -1), keepdim=True) + 1e-12)) >= 0.1


def call(model, gv, coords_cpu, i, chunk, denom, padded, P, pad_to):
    c = coords_cpu[:, i:i + chunk].to(padded.device, non_blocking=True)
    m = c.shape[1]
    if pad_to and m < pad_to:
        c = torch.cat([c, c[:, -1:].expand(1, pad_to - m, 2)], dim=1)
    patches = extract_patches(padded, c[:, :, 0], c[:, :, 1], P)
    out = model([gv], c.to(torch.float32) / denom, patches, var='norm' if i == 0 else 'fast')
    return c[:, :m], out[:, :, :m]


@torch.inference_mode()
def predict_dense(model, padded, gv, num_classes, H, W, P, chunk, amp, pad):
    device = padded.device
    yy, xx = torch.meshgrid(torch.arange(H, dtype=torch.int32), torch.arange(W, dtype=torch.int32), indexing='ij')
    coords = torch.stack([yy, xx], dim=-1).reshape(1, H * W, 2)
    denom = torch.tensor([max(H - 1, 1), max(W - 1, 1)], device=device, dtype=torch.float32)
    pred = torch.zeros((1, 1, H, W), device=device, dtype=torch.uint8)
    for i in range(0, H * W, chunk):
        with torch.autocast('cuda', dtype=torch.bfloat16) if amp else nullcontext():
            c, out = call(model, gv, coords, i, chunk, denom, padded, P, chunk if pad else 0)
            pred[:, :, c[0, :, 0], c[0, :, 1]] = out.argmax(dim=1, keepdim=True).to(pred.dtype)
    return pred


@torch.inference_mode()
def predict_sefi_sim(model, padded, gv, img_edges, num_classes, H, W, P, chunk, amp, pad):
    device = padded.device
    yy, xx = torch.meshgrid(torch.arange(H, dtype=torch.int32), torch.arange(W, dtype=torch.int32), indexing='ij')
    coords = torch.stack([yy, xx], dim=-1).reshape(1, H * W, 2)
    n = int(H * W * SEFI_BUDGET)
    denom = torch.tensor([max(H - 1, 1), max(W - 1, 1)], device=device, dtype=torch.float32)
    logits = torch.zeros((1, num_classes, H // 8, W // 8), device=device, dtype=torch.float32)
    sem = sobel_per_class_from_logits(logits).to(torch.float16).max(dim=1, keepdim=True).values.to(torch.float16)
    sem = dilate_bool(F.interpolate(sem, size=(H, W), mode='bilinear', align_corners=False) >= 0.1, radius=5)
    _refine = img_edges * sem                                   # computed (and timed) but not used
    logits = F.interpolate(logits.to(torch.float16), size=(H, W), mode='bilinear', align_corners=False)
    for i in range(0, n, chunk):
        with torch.autocast('cuda', dtype=torch.bfloat16) if amp else nullcontext():
            c, out = call(model, gv, coords, i, chunk, denom, padded, P, chunk if pad else 0)   # the last chunk may overshoot n
            logits[:, :, c[0, :, 0], c[0, :, 1]] = out.to(logits.dtype)
    return logits


def inputs(H, W, P, device):
    im = torch.randn(1, 3, H, W)
    gv = F.interpolate(im, size=(2048, 2048), mode='bilinear', align_corners=False).to(device)
    padded = torch.empty((1, 3, H + P - 1, W + P - 1), device=device)
    padded[..., :H, :W].copy_(im)
    padded = padded.contiguous(memory_format=torch.channels_last)
    return padded, gv


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cfg', default=str(ROOT / 'configs/mass13k_coordformer_s.yaml'))
    p.add_argument('--checkpoint', default=default_checkpoint('mass13k'))
    p.add_argument('--modes', nargs='+', default=['dense', 'sefi'], choices=['dense', 'sefi'])
    p.add_argument('--resolutions', nargs='+', default=['8000x8000', '3000x4000', '2000x4000'])
    p.add_argument('--chunks', nargs='+', type=int, default=[50000, 9000, 1000])
    p.add_argument('--iters', type=int, default=10)
    p.add_argument('--warmup', type=int, default=20)
    p.add_argument('--compile', action='store_true')
    p.add_argument('--no-amp', action='store_true')
    p.add_argument('--out', default=str(ROOT / 'results/benchmark'))
    args = p.parse_args()

    device = torch.device('cuda', 0)
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    cfg = load_config(args.cfg)
    model = load_eval_model(cfg, args.checkpoint, 7, device, compile=False)
    if args.compile:
        model.compile_forward(training=False, inference=True)
    P, amp, C = cfg['MODEL']['PATCH_SIZE'], not args.no_amp, 7
    tag = 'compile' if args.compile else 'eager'
    os.makedirs(args.out, exist_ok=True)
    gpu_name = torch.cuda.get_device_name(device)
    rows = []

    def run(mode, padded, gv, edges, H, W, chunk):
        if mode == 'dense':
            return predict_dense(model, padded, gv, C, H, W, P, chunk, amp, args.compile)
        return predict_sefi_sim(model, padded, gv, edges, C, H, W, P, chunk, amp, args.compile)

    for mode in args.modes:
        padded, gv = inputs(1000, 1000, P, device)
        edges = dilate_bool(sobel_edges(padded[..., :1000, :1000]), radius=5)
        t0 = time.time()
        for _ in range(args.warmup):
            run(mode, padded, gv, edges, 1000, 1000, 20000)
        torch.cuda.synchronize()
        print(f"[{mode}/{tag}] warm-up {time.time() - t0:.1f} s", flush=True)
        for res in args.resolutions:
            H, W = map(int, res.split('x'))
            padded, gv = inputs(H, W, P, device)
            edges = dilate_bool(sobel_edges(padded[..., :H, :W]), radius=5)
            for chunk in args.chunks:
                if args.compile:
                    run(mode, padded, gv, edges, H, W, chunk)
                times, alloc, reserved = [], 0.0, 0.0
                for _ in range(args.iters):
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(device)
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    start.record()
                    out = run(mode, padded, gv, edges, H, W, chunk)
                    end.record()
                    torch.cuda.synchronize()
                    times.append(start.elapsed_time(end) / 1000)
                    alloc = max(alloc, torch.cuda.max_memory_allocated(device) / 2 ** 20)
                    reserved = max(reserved, torch.cuda.max_memory_reserved(device) / 2 ** 20)
                    del out
                row = {'model': 'CoordFormer-S', 'mode': mode, 'exec': tag, 'resolution': f"{H}x{W}",
                       'queries_per_call': chunk, 'time_s': sum(times) / len(times), 'time_s_min': min(times),
                       'peak_alloc_MiB': alloc, 'peak_reserved_MiB': reserved, 'iters': args.iters, 'gpu': gpu_name}
                rows.append(row)
                print(f"[{mode}/{tag}] {H}x{W} batch {chunk}: {row['time_s']:.2f} s, peak alloc {alloc:.0f} MiB, "
                      f"reserved {reserved:.0f} MiB", flush=True)
            del padded, gv, edges

    stamp = time.strftime('%Y%m%d_%H%M%S')
    with open(os.path.join(args.out, f'coordformer_{tag}_{stamp}.json'), 'w') as f:
        json.dump(rows, f, indent=1)
    from tabulate import tabulate
    table = tabulate([[r['mode'], r['resolution'], r['queries_per_call'], r['time_s'], r['peak_alloc_MiB'],
                       r['peak_reserved_MiB']] for r in rows],
                     headers=['mode', 'resolution', 'queries/call', 'time [s]', 'peak alloc [MiB]',
                              'peak reserved [MiB]'], floatfmt='.2f', tablefmt='github')
    with open(os.path.join(args.out, f'coordformer_{tag}_{stamp}.md'), 'w') as f:
        f.write(f"CoordFormer-S ({tag}, {'bf16' if amp else 'fp32'}) on {gpu_name}\n\n{table}\n")
    print(table)


if __name__ == '__main__':
    main()
