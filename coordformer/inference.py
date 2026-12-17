"""Inference: query CoordFormer at full resolution.

* predict_sefi        SEFI (paper Sec. 3.3): query a stride-s grid (s = 8), find where the coarse labels change
                      (Sobel on the class probabilities, >= 0.1, dilated r = 5) AND where the image has edges (Sobel on
                      the luminance, >= 0.1 after max-normalisation, dilated r = 5), re-query only those pixels and
                      overwrite the bilinearly upsampled coarse logits there. "CoordFormer" in the paper tables.
* predict_dense       query every pixel ("CoordFormer dense"); used for the DIS5K numbers.
* predict_kpis_tile   dense prediction of one <= 6144 x 6144 WSI tile, accumulating the foreground Dice terms at
                      full resolution (KPIs).

The Sobel and dilation steps run inside the bf16 autocast, as for the paper numbers.

torch.compile: when the model was compiled for inference (model.compiled_eval), every model call gets a fixed
number of queries (CHUNK, the last chunk padded by repeating its last coordinate), so the graph compiles once.
Queries are independent, so padding does not change the other outputs.
"""
import math
from contextlib import nullcontext
from math import ceil
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

CHUNK = 50000           # queries per model call (as for the paper numbers)
GLOBAL_VIEW = 2048


# --------------------------------------------------------------------------------------------- helpers
def extract_patches(padded_image: torch.Tensor, ys: torch.Tensor, xs: torch.Tensor, patch_size: int) -> torch.Tensor:
    """padded_image (1, C, Hpad, Wpad); ys, xs (1, N) top-left corners -> patches (1, C, N*P, P)
    (nearest grid_sample: an exact gather for integer coordinates)."""
    assert padded_image.dim() == 4 and padded_image.size(0) == 1
    _, _, Hpad, Wpad = padded_image.shape
    P = patch_size
    N = ys.numel()
    device = padded_image.device
    grid_y = ys[0].view(N, 1, 1) + torch.arange(P, device=device).view(1, P, 1)
    grid_x = xs[0].view(N, 1, 1) + torch.arange(P, device=device).view(1, 1, P)
    norm_y = ((grid_y / (Hpad - 1)) * 2 - 1).broadcast_to(N, P, P)
    norm_x = ((grid_x / (Wpad - 1)) * 2 - 1).broadcast_to(N, P, P)
    grid = torch.stack([norm_x, norm_y], dim=3).reshape(1, N * P, P, 2).to(dtype=padded_image.dtype)
    return F.grid_sample(padded_image, grid, mode='nearest', padding_mode='zeros', align_corners=True)


@torch.no_grad()
def dilate_bool(mask: torch.Tensor, radius: int = 1, iters: int = 1) -> torch.Tensor:
    """Binary dilation with a (2r+1)^2 square (max-pool). mask (N, 1, H, W) bool/0-1 -> bool."""
    x = mask.to(torch.float16)
    k = 2 * radius + 1
    for _ in range(max(1, iters)):
        x = F.max_pool2d(x, kernel_size=k, stride=1, padding=radius)
    return x > 0


@torch.no_grad()
def sobel_mag(img: torch.Tensor, per_channel: bool = False, normalize: bool = True) -> torch.Tensor:
    """Image edge mask: Sobel magnitude of the luminance (BT.709 weights), max-normalised per image, >= 0.1."""
    device = img.device
    if not torch.is_floating_point(img):
        img = img.float()
    if (img.size(1) > 1) and not per_channel:
        weights = torch.tensor([0.2126, 0.7152, 0.0722], device=device, dtype=img.dtype).view(1, 3, 1, 1)
        x = (img * weights).sum(dim=1, keepdim=True)
        groups, Cout = 1, 1
    else:
        x = img
        groups, Cout = x.size(1), x.size(1)
    kx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]], device=device, dtype=img.dtype)
    ky = torch.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]], device=device, dtype=img.dtype)
    kx = kx.view(1, 1, 3, 3).repeat(Cout, 1, 1, 1)
    ky = ky.view(1, 1, 3, 3).repeat(Cout, 1, 1, 1)
    padded_x = F.pad(x, (1, 1, 1, 1), mode='reflect')
    gx = F.conv2d(padded_x, kx, padding=0, groups=groups)
    gy = F.conv2d(padded_x, ky, padding=0, groups=groups)
    mag = torch.sqrt(gx * gx + gy * gy + 1e-12)
    if not per_channel and mag.size(1) > 1:
        mag = mag.max(dim=1, keepdim=True).values
    if normalize:
        mag = mag / (mag.amax(dim=(-2, -1), keepdim=True) + 1e-12)
    return mag >= 0.1


@torch.no_grad()
def sobel_per_class_from_logits(logits: torch.Tensor, use_softmax: bool = True, dtype32: bool = True,
                                normalize: str = "per_map") -> torch.Tensor:
    """Semantic boundary strength: Sobel magnitude of every class probability map, max-normalised per map.
    logits (B, C, H, W) -> (B, C, H, W)."""
    x = logits
    if use_softmax:
        x = torch.softmax(x.float(), dim=1)
    elif dtype32:
        x = x.float()
    B, C, H, W = x.shape
    device, dtype = x.device, x.dtype
    kx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]], device=device, dtype=dtype).view(1, 1, 3, 3)
    ky = torch.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]], device=device, dtype=dtype).view(1, 1, 3, 3)
    kx = kx.repeat(C, 1, 1, 1)
    ky = ky.repeat(C, 1, 1, 1)
    padded_x = F.pad(x, (1, 1, 1, 1), mode='reflect')
    gx = F.conv2d(padded_x, kx, padding=0, groups=C)
    gy = F.conv2d(padded_x, ky, padding=0, groups=C)
    mag = torch.hypot(gx, gy)
    if normalize == "per_map":
        mag = mag / (mag.amax(dim=(-2, -1), keepdim=True) + 1e-12)
    elif normalize == "per_image":
        mag = mag / (mag.amax(dim=(1, 2, 3), keepdim=True) + 1e-12)
    elif normalize == "global":
        mag = mag / (mag.max() + 1e-12)
    if not use_softmax and not dtype32:
        mag = mag.to(logits.dtype)
    return mag


def amp_context(amp: bool = True):
    return torch.autocast('cuda', dtype=torch.bfloat16, enabled=True) if amp else nullcontext()


class MacCounter:
    """Optional FLOP counting (torch.utils.flop_counter). MACs = FLOPs / 2, as reported in the paper."""

    def __init__(self, enabled: bool = False):
        self.enabled = enabled
        self.flops = 0

    def __call__(self):
        return _Counted(self) if self.enabled else nullcontext()

    @property
    def macs(self) -> float:
        return self.flops / 2


class _Counted:
    def __init__(self, owner: MacCounter):
        self.owner = owner
        self.mode = FlopCounterMode(display=False)

    def __enter__(self):
        self.mode.__enter__()

    def __exit__(self, *exc):
        self.mode.__exit__(*exc)
        self.owner.flops += self.mode.get_total_flops()


def prepare_image(image: torch.Tensor, patch_size: int, device, global_view: int = GLOBAL_VIEW
                  ) -> Tuple[torch.Tensor, torch.Tensor]:
    """image (1, 3, H, W) normalised float (CPU) -> (zero-padded full-res image (1, 3, H+P-1, W+P-1) on device,
    channels_last; global view (1, 3, 2048, 2048) on device). The global view is resized on the CPU, as in the
    paper evaluation."""
    _, _, H, W = image.shape
    gv = F.interpolate(image, size=(global_view, global_view), mode='bilinear', align_corners=False).to(device)
    padded = torch.empty((1, 3, H + patch_size - 1, W + patch_size - 1), device=device, dtype=image.dtype,
                         memory_format=torch.channels_last)
    padded.zero_()
    padded[..., :H, :W].copy_(image)
    return padded, gv


def _query(model, global_view, coords: torch.Tensor, denom: torch.Tensor, padded: torch.Tensor, patch_size: int,
           first: bool) -> torch.Tensor:
    """logits (1, C, N) of the integer coordinates coords (1, N, 2) = (y, x).

    Eager: one model call (the model chunks internally by 50000).
    Compiled: fixed-size calls of CHUNK queries, the last one padded."""
    if not getattr(model, 'compiled_eval', False):
        coords_norm = coords.to(torch.float32) / denom
        patches = extract_patches(padded, coords[:, :, 0], coords[:, :, 1], patch_size)
        return model([global_view], coords_norm, patches, var='norm' if first else 'fast')
    n = coords.shape[1]
    outs = []
    for i in range(0, n, CHUNK):
        c = coords[:, i:i + CHUNK]
        m = c.shape[1]
        if m < CHUNK:
            c = torch.cat([c, c[:, -1:].expand(1, CHUNK - m, 2)], dim=1)
        coords_norm = c.to(torch.float32) / denom
        patches = extract_patches(padded, c[:, :, 0], c[:, :, 1], patch_size)
        out = model([global_view], coords_norm, patches, var='norm' if (first and i == 0) else 'fast')
        outs.append(out[:, :, :m])
    return torch.cat(outs, dim=2) if len(outs) > 1 else outs[0]


# --------------------------------------------------------------------------------------------- SEFI
@torch.inference_mode()
def predict_sefi(model, padded: torch.Tensor, global_view: torch.Tensor, num_classes: int, H: int, W: int,
                 patch_size: int = 8, step: int = 8, radius: int = 5, coord_tile_size: int = CHUNK,
                 amp: bool = True, macs: Optional[MacCounter] = None) -> Tuple[torch.Tensor, float]:
    """-> (logits (1, C, H, W) channels_last, coordinate usage = queried pixels / (H*W))."""
    device = padded.device
    macs = macs or MacCounter(False)
    th, tw = H, W
    out_dtype = torch.float32
    y = torch.arange(0, th, step=step, device='cpu', dtype=torch.int32)
    x = torch.arange(0, tw, step=step, device='cpu', dtype=torch.int32)
    yy, xx = torch.meshgrid(y, x, indexing='ij')
    coord_single = torch.stack([yy, xx], dim=-1).reshape(1, ceil(th / step) * ceil(tw / step), 2).to(device)
    denom = torch.tensor([max(th - 1, 1), max(tw - 1, 1)], device=device, dtype=out_dtype)
    with amp_context(amp):
        with macs():
            logits_tile = _query(model, global_view, coord_single, denom, padded, patch_size, first=True)
        logits_tile = logits_tile.reshape(logits_tile.shape[0], logits_tile.shape[1], y.shape[0], x.shape[0])
        need_resize = (logits_tile.shape[-2] != th) or (logits_tile.shape[-1] != tw)
        with macs():
            semantic_boundaries = sobel_per_class_from_logits(logits_tile).to(torch.float16)
        semantic_boundaries = semantic_boundaries.max(dim=1, keepdim=True).values.to(torch.float16)
        if need_resize:
            logits_tile = F.interpolate(logits_tile.to(torch.float16), size=(th, tw), mode='bilinear',
                                        align_corners=False)
            semantic_boundaries = F.interpolate(semantic_boundaries, size=(th, tw), mode='bilinear',
                                                align_corners=False)
        with macs():
            img_edge = sobel_mag(padded[:, :, :H, :W], per_channel=False, normalize=True)
        img_edge = dilate_bool(img_edge, radius=radius)
        semantic_boundaries = dilate_bool(semantic_boundaries >= 0.1, radius=radius)
        refine_mask = semantic_boundaries * img_edge
        usage = ((torch.count_nonzero(refine_mask) + ceil(th / step) * ceil(tw / step)) / (th * tw)).item()
        yb, xb = torch.where(refine_mask[0, 0] > 0.0)
        for i in range(0, yb.numel(), coord_tile_size):
            yb_chunk, xb_chunk = yb[i:i + coord_tile_size], xb[i:i + coord_tile_size]
            coord_b = torch.stack([yb_chunk, xb_chunk], dim=-1).reshape(1, -1, 2)
            with macs():
                logits_b = _query(model, global_view, coord_b, denom, padded, patch_size, first=False)
            logits_tile[0, :, yb_chunk, xb_chunk] = logits_b.to(logits_tile.dtype)
    return logits_tile[:, :, :H, :W].contiguous(memory_format=torch.channels_last), usage


# --------------------------------------------------------------------------------------------- dense
@torch.inference_mode()
def predict_dense(model, padded: torch.Tensor, global_view: torch.Tensor, num_classes: int, H: int, W: int,
                  patch_size: int = 8, coord_tile_size: int = CHUNK, amp: bool = True,
                  macs: Optional[MacCounter] = None) -> torch.Tensor:
    """Query every pixel -> logits (1, C, H, W) fp16 channels_last."""
    device = padded.device
    macs = macs or MacCounter(False)
    th, tw = H, W
    y = torch.arange(0, th, device='cpu', dtype=torch.int32)
    x = torch.arange(0, tw, device='cpu', dtype=torch.int32)
    yy, xx = torch.meshgrid(y, x, indexing='ij')
    coord_single = torch.stack([yy, xx], dim=-1).reshape(1, th * tw, 2).to(device)
    denom = torch.tensor([max(th - 1, 1), max(tw - 1, 1)], device=device, dtype=torch.float32)
    logits_tile = torch.empty((1, num_classes, th, tw), device=device, dtype=torch.float16,
                              memory_format=torch.channels_last)
    with amp_context(amp):
        for i in range(0, coord_single.shape[1], coord_tile_size):
            yb_chunk = coord_single[0, i:i + coord_tile_size, 0]
            xb_chunk = coord_single[0, i:i + coord_tile_size, 1]
            coord_b = torch.stack([yb_chunk, xb_chunk], dim=-1).reshape(1, -1, 2)
            with macs():
                logits_b = _query(model, global_view, coord_b, denom, padded, patch_size, first=(i == 0))
            logits_tile[0, :, yb_chunk, xb_chunk] = logits_b.to(logits_tile.dtype)
    return logits_tile[:, :, :H, :W].contiguous(memory_format=torch.channels_last)


# --------------------------------------------------------------------------------------------- KPIs
@torch.inference_mode()
def predict_kpis_tile(model, tile: torch.Tensor, labels: torch.Tensor, patch_size: int = 8, tile_size: int = 6144,
                      coord_tile_size: int = CHUNK, amp: bool = True, fg_class: int = 1
                      ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """tile (1, 3, H, W) in [0, 1] on device (H, W <= tile_size), labels (1, H, W) long on device.
    The tile is zero-padded to tile_size x tile_size, its global view is a bicubic resize to 2048, every pixel is
    queried, and the foreground Dice terms (intersection, predicted, ground truth) are returned (float64)."""
    device = tile.device
    _, _, H, W = tile.shape
    th = tw = tile_size
    coords = torch.stack(torch.meshgrid(torch.arange(th, dtype=torch.int32), torch.arange(tw, dtype=torch.int32),
                                        indexing='ij'), dim=-1).reshape(1, th * tw, 2).to(device)
    denom = torch.tensor([max(th - 1, 1), max(tw - 1, 1)], device=device, dtype=torch.float32)
    sh, sw = th, tw                                       # no overlap
    pad_h = (math.ceil(max(H - th, 0) / sh) * sh + th) - H if H > th else (th - H)
    pad_w = (math.ceil(max(W - tw, 0) / sw) * sw + tw) - W if W > tw else (tw - W)
    big = F.pad(tile, (0, pad_w, 0, pad_h), value=0.0)
    Hp, Wp = H + pad_h, W + pad_w
    num_rows = 1 + max(0, (Hp - th + sh - 1) // sh)
    num_cols = 1 + max(0, (Wp - tw + sw - 1) // sw)
    inter = torch.zeros((), device=device, dtype=torch.float64)
    pred_sum = torch.zeros((), device=device, dtype=torch.float64)
    gt_sum = torch.zeros((), device=device, dtype=torch.float64)
    scale_h, scale_w = labels.shape[-2] / H, labels.shape[-1] / W
    for r in range(num_rows):
        y1 = min(r * sh + th, Hp)
        y0 = y1 - th
        for c in range(num_cols):
            x1 = min(c * sw + tw, Wp)
            x0 = x1 - tw
            crop = big[:, :, y0:y1, x0:x1]
            gv = F.interpolate(crop, size=(GLOBAL_VIEW, GLOBAL_VIEW), mode='bicubic', align_corners=False)
            padded = F.pad(crop, (0, patch_size - 1, 0, patch_size - 1), value=0)
            pred = torch.empty((1, 1, th, tw), device=device, dtype=torch.uint8, memory_format=torch.channels_last)
            with amp_context(amp):
                for i in range(0, coords.shape[1], coord_tile_size):
                    yb, xb = coords[0, i:i + coord_tile_size, 0], coords[0, i:i + coord_tile_size, 1]
                    coord_b = torch.stack([yb, xb], dim=-1).reshape(1, -1, 2)
                    logits_b = _query(model, gv, coord_b, denom, padded, patch_size, first=(i == 0))
                    pred[0, :, yb, xb] = logits_b.argmax(dim=1, keepdim=True).to(pred.dtype)
            iy0, iy1, ix0, ix1 = max(y0, 0), min(y1, H), max(x0, 0), min(x1, W)
            if iy1 <= iy0 or ix1 <= ix0:
                continue
            ly0, ly1 = int(round(iy0 * scale_h)), int(round(iy1 * scale_h))
            lx0, lx1 = int(round(ix0 * scale_w)), int(round(ix1 * scale_w))
            if ly1 <= ly0 or lx1 <= lx0:
                continue
            tile_pred = pred[:, :, iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0]
            tile_pred = F.interpolate(tile_pred.float(), size=(ly1 - ly0, lx1 - lx0), mode='nearest').to(torch.long)
            p = tile_pred[0, 0] == fg_class
            g = labels[0, ly0:ly1, lx0:lx1] == fg_class
            inter += (p & g).sum().to(torch.float64)
            pred_sum += p.sum().to(torch.float64)
            gt_sum += g.sum().to(torch.float64)
    return inter, pred_sum, gt_sum
