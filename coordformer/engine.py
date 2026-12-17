"""Evaluation loops shared by tools/train.py (model selection) and the tools/eval_*.py scripts.

Batch size 1, full-resolution labels. Under DDP every rank scores its shard (ShardSampler, no repeated images) and
the metric accumulators are summed.
"""
import os
import time
from typing import Optional

import numpy as np
import torch
from torch import distributed as dist
from tqdm import tqdm

from .inference import MacCounter, predict_dense, predict_kpis_tile, predict_sefi, prepare_image
from .metrics import DIS5KMetrics, MaSS13KMetrics
from .utils import get_rank


def _unwrap(model):
    return model.module if hasattr(model, 'module') else model


def _all_reduce(*tensors):
    if dist.is_available() and dist.is_initialized():
        for t in tensors:
            dist.all_reduce(t, op=dist.ReduceOp.SUM)


def set_eval_flags():
    # as in the paper evaluation (TF32 matmuls/convs, cudnn autotuning)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True


def save_prediction(pred: torch.Tensor, palette: torch.Tensor, out_dir: str, name: str) -> None:
    """pred (H, W) class indices -> colour PNG (palette) in out_dir."""
    from PIL import Image
    os.makedirs(out_dir, exist_ok=True)
    rgb = palette.to(pred.device)[pred.long()].byte().cpu().numpy()
    Image.fromarray(rgb).save(os.path.join(out_dir, os.path.splitext(os.path.basename(name))[0] + '.png'))


@torch.inference_mode()
def evaluate_mass13k(model, loader, device, mode: str = 'sefi', amp: bool = True, count_macs: bool = False,
                     pred_dir: Optional[str] = None, step: int = 8, radius: int = 5) -> dict:
    """mIoU / mBIoU / mBF1 (paper Table 1a). mode='sefi' (CoordFormer) or 'dense' (CoordFormer dense).
    MACs (count_macs) are averaged over the 11-13 Mpx images, as in the paper ("6430*")."""
    set_eval_flags()
    model.eval()
    net = _unwrap(model)
    ds = loader.dataset
    metrics = MaSS13KMetrics(ds.n_classes, ds.ignore_label, device)
    P = net.patch_size
    stats = torch.zeros(5, device=device, dtype=torch.float64)   # macs_12mpx, n_12mpx, usage, time_ms, n
    for images, labels, names in tqdm(loader, disable=get_rank() != 0, desc=f'MaSS13K {mode}'):
        _, _, H, W = images[0].shape
        is_12mpx = 11_000_000 < H * W < 13_000_000
        padded, gv = prepare_image(images[0], P, device)
        labels = labels.to(device, non_blocking=True)
        macs = MacCounter(count_macs)
        t0 = time.perf_counter()
        if mode == 'sefi':
            logits, usage = predict_sefi(net, padded, gv, ds.n_classes, H, W, patch_size=P, step=step,
                                         radius=radius, amp=amp, macs=macs)
        else:
            logits, usage = predict_dense(net, padded, gv, ds.n_classes, H, W, patch_size=P, amp=amp,
                                          macs=macs), 1.0
        torch.cuda.synchronize()
        stats += torch.tensor([macs.macs if is_12mpx else 0., float(is_12mpx), usage,
                               (time.perf_counter() - t0) * 1000, 1.], device=device, dtype=torch.float64)
        pred = logits.argmax(1, keepdim=True)          # (1,1,H,W): free the logits before the boundary metrics
        del logits, padded, gv
        if H * W > 13_000_000:
            torch.cuda.empty_cache()                   # 25-64 Mpx images need the cached blocks back
        metrics.update(pred, labels)
        if pred_dir:
            save_prediction(pred[0, 0], ds.PALETTE, pred_dir, names[0])
        del pred
    metrics.sync()
    _all_reduce(stats)
    ious, miou = metrics.compute_iou()
    acc, macc = metrics.compute_pixel_acc()
    bf1, mbf1 = metrics.compute_bf1()
    biou, mbiou = metrics.compute_biou()
    n = stats[4].item()
    out = {'mIoU': miou, 'mBIoU': mbiou, 'mBF1': float(mbf1) / 100, 'mAcc': macc,
           'IoU': ious, 'BIoU': biou, 'BF1': bf1, 'Acc': acc, 'classes': list(ds.CLASSES),
           'coord_usage': stats[2].item() / n, 'time_ms_per_image': stats[3].item() / n, 'images': int(n)}
    if count_macs and stats[1].item() > 0:
        out['GMACs_12Mpx'] = stats[0].item() / stats[1].item() / 1e9
        out['images_12Mpx'] = int(stats[1].item())
    return out


@torch.inference_mode()
def evaluate_dis5k(model, loader, device, mode: str = 'dense', amp: bool = True, pred_dir: Optional[str] = None,
                   step: int = 8, radius: int = 5) -> dict:
    """DIS5K metrics (paper Table 1b) on the binary prediction. The paper numbers use mode='dense'; training
    selects the checkpoint on DIS-VD mBIoU with mode='sefi'."""
    set_eval_flags()
    model.eval()
    net = _unwrap(model)
    ds = loader.dataset
    metrics = DIS5KMetrics(ds.n_classes, ds.ignore_label, device)
    P = net.patch_size
    for images, labels, names in tqdm(loader, disable=get_rank() != 0, desc=f'DIS5K {mode}'):
        _, _, H, W = images[0].shape
        padded, gv = prepare_image(images[0], P, device)
        labels = labels.to(device, non_blocking=True)
        if mode == 'sefi':
            logits, _ = predict_sefi(net, padded, gv, ds.n_classes, H, W, patch_size=P, step=step, radius=radius,
                                     amp=amp)
        else:
            logits = predict_dense(net, padded, gv, ds.n_classes, H, W, patch_size=P, amp=amp)
        pred = logits.argmax(dim=1, keepdim=True)          # (1, 1, H, W)
        metrics.update(pred[0], labels)
        if pred_dir:
            save_prediction(pred[0, 0], ds.PALETTE, pred_dir, names[0])
        del logits, pred, padded, gv
    metrics.sync()
    ious, miou = metrics.compute_iou()
    biou, mbiou = metrics.compute_biou()
    e_mean, e_adp = metrics.compute_e_measure()
    f_mean, f_adp = metrics.compute_f_measure()
    return {'F_max': f_mean, 'F_adp': f_adp, 'F_w': metrics.compute_weighted_fm(), 'MAE': metrics.compute_mae(),
            'S_m': metrics.compute_s_measure(), 'E_mean': e_mean, 'E_adp': e_adp, 'HCE': metrics.compute_hce(),
            'mIoU': miou, 'IoU': ious, 'mBIoU': mbiou, 'BIoU': biou, 'images': int(metrics.num_samples.item())}


@torch.inference_mode()
def evaluate_kpis_crops(model, loader, device, amp: bool = True) -> dict:
    """Mean Dice over the KPIs validation crops (model selection during training; dense queries)."""
    set_eval_flags()
    model.eval()
    net = _unwrap(model)
    acc = torch.zeros(2, device=device, dtype=torch.float64)   # dice sum, count
    for images, labels, _ in tqdm(loader, disable=get_rank() != 0, desc='KPIs val'):
        inter, p, g = predict_kpis_tile(net, images[0].to(device), labels.to(device, non_blocking=True),
                                        patch_size=net.patch_size, amp=amp)
        denom = (p + g).item()
        acc[0] += 1.0 if denom == 0 else (2.0 * inter / (p + g)).item()
        acc[1] += 1.0
    _all_reduce(acc)
    return {'mDice': (acc[0] / acc[1]).item() if acc[1].item() > 0 else float('nan'), 'crops': int(acc[1].item())}


def format_table(res: dict) -> str:
    """Per-class table for MaSS13K / DIS5K results."""
    from tabulate import tabulate
    if 'classes' in res:
        rows = [[c, res['IoU'][i], res['BIoU'][i], res['BF1'][i], res['Acc'][i]] for i, c in enumerate(res['classes'])]
        rows.append(['Mean', res['mIoU'], res['mBIoU'], res['mBF1'] * 100, res['mAcc']])
        return tabulate(rows, headers=['Class', 'IoU', 'BIoU', 'BF1', 'Acc'], floatfmt='.2f')
    keys = ['F_max', 'F_w', 'MAE', 'S_m', 'E_mean', 'HCE', 'mIoU', 'mBIoU']
    return tabulate([[res[k] for k in keys]], headers=keys, floatfmt='.4f')


def to_jsonable(res: dict) -> dict:
    return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in res.items()}


def load_eval_model(cfg: dict, checkpoint: str, num_classes: int, device, compile: bool = False):
    """CoordFormer from a weights-only or *_checkpoint.pth file (strict), on device, eval mode.
    compile=True compiles the inference forward (fixed-size padded query chunks, see coordformer/inference.py)."""
    from .models import build_model, load_checkpoint
    model = build_model(cfg['MODEL'], num_classes, pretrained_encoder=None)
    msg = load_checkpoint(model, checkpoint, strict=True)
    if get_rank() == 0:
        print(f"CoordFormer <- {checkpoint}: {msg}")
    model = model.to(device).eval()
    if compile:
        model.compile_forward(training=False, inference=True)
    return model


def default_checkpoint(dataset: str) -> str:
    """Released CoordFormer-S weights for dataset in {mass13k, dis5k, kpis}: checkpoints/coordformer_s_<dataset>.pth, or
    checkpoints/<dataset>/coordformer_s_<dataset>.safetensors as downloaded from the Hugging Face Hub
    (huggingface-cli download iacopo97/CoordFormer --local-dir checkpoints)."""
    root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'checkpoints')
    candidates = [os.path.join(root, f'coordformer_s_{dataset}.pth'),
                  os.path.join(root, dataset, f'coordformer_s_{dataset}.safetensors')]
    return next((c for c in candidates if os.path.isfile(c)), candidates[0])
