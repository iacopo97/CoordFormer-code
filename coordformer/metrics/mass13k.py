"""MaSS13K metrics: mIoU, mean boundary IoU (BIoU) and mean boundary F1 (BF1), as reported in the paper.

Behaviour worth knowing when comparing with other implementations:
  * BIoU: boundary band of width t = round(0.001 * image diagonal) (min 1), accumulated over the dataset per class.
  * BF1: per image and class, OpenCV contour points matched with tolerance radius 2 px (strict <). The per-class
    F1 is NaN, and skipped, when the class is absent from the prediction or from the ground truth (or both), or
    when no contour point matches. The reported mBF1 is the mean over images of the per-image nan-mean over the
    classes (class 0 included).
"""
import math
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F


class MaSS13KMetrics:
    """
    Region metrics + Boundary IoU (BIoU) + Boundary F1 (BF1).
    - Region & BIoU: torch-based.
    - BF1: OpenCV contour points (CHAIN_APPROX_NONE) + L2 Distance Transform matching
      with strict '< radius^2' at pixel level.

    Notes:
      * BF1 includes class 0 (background); see the module docstring for the NaN rules.
      * Tolerance radius is in pixels.
    """

    def __init__(self,
                 num_classes: int,
                 ignore_label: int,
                 device,
                 beta: int = 1,
                 nan_to_num: Optional[float] = None,
                 dilation_ratio: float = 0.001,   # thickness via t = round(ratio * diagonal), min 1
                 tolerance_radius: int = 2        # BF1 matching tolerance in px
                 ) -> None:
        self.num_classes = num_classes
        self.ignore_label = ignore_label
        self.device = device
        self.beta = beta
        self.nan_to_num = nan_to_num
        self.dilation_ratio = float(dilation_ratio)
        self.tolerance_radius = int(tolerance_radius)

        # Region-level confusion matrix (rows = GT, cols = Pred)
        self.hist = torch.zeros((num_classes, num_classes),
                                device=device, dtype=torch.float64)

        # Boundary IoU accumulators
        self._b_inter = torch.zeros(num_classes, device=device, dtype=torch.float64)
        self._b_union = torch.zeros(num_classes, device=device, dtype=torch.float64)

        # Boundary-F1 accumulators (precision/recall with tolerance)
        self._bfscores = torch.zeros(num_classes, device=device, dtype=torch.float64)
        self.num_samples = torch.tensor(0, device=device, dtype=torch.float64)
        self.mean_bf1 = torch.tensor(0, device=device, dtype=torch.float64)
        self.num_samples_class = torch.zeros(num_classes, device=device, dtype=torch.float64)

    # ------------------------- Update -------------------------
    @torch.no_grad()
    def update(self, pred: torch.Tensor, target: torch.Tensor) -> None:
        """
        pred: (N, C, H, W) logits or probabilities
        target: (N, H, W) int labels
        """
        # Argmax predictions
        if pred.shape[1] == self.num_classes:
            pred_lbl = pred.argmax(dim=1)  # (N,H,W)
        else:
            pred_lbl = pred.squeeze(1).long()

        # Mask ignore
        valid = (target != self.ignore_label)

        # ---- region confusion matrix (vectorized) ----
        idx = (target[valid].to(torch.int64) * self.num_classes +
               pred_lbl[valid].to(torch.int64))
        self.hist += torch.bincount(
            idx, minlength=self.num_classes**2
        ).view(self.num_classes, self.num_classes)

        # ---- boundary thickness (iterations) from diagonal ----
        N, H, W = pred_lbl.shape
        t = max(1, int(round(self.dilation_ratio * math.sqrt(H*H + W*W))))

        # Zero out invalid positions to avoid spurious boundaries there
        pred_v = pred_lbl.clone(); pred_v[~valid] = 0
        gt_v   = target.clone();   gt_v[~valid]   = 0

        # One-hot (N,C,H,W) float in {0,1} and mask invalid pixels
        P = F.one_hot(pred_v.clamp(min=0), num_classes=self.num_classes
                      ).permute(0, 3, 1, 2).to(torch.float32)
        G = F.one_hot(gt_v.clamp(min=0),   num_classes=self.num_classes
                      ).permute(0, 3, 1, 2).to(torch.float32)
        valid_f = valid.unsqueeze(1).to(P.dtype)
        P *= valid_f
        G *= valid_f

        # ---------- BIoU accumulation ----------
        # one class at a time: same counts, bounded memory on 64 Mpx images
        for c in range(self.num_classes):
            Pb = self._boundary_from_region_faithful(P[:, c:c + 1], t)  # (N,1,H,W) bool
            Gb = self._boundary_from_region_faithful(G[:, c:c + 1], t)
            inter = (Pb & Gb).sum()
            union = Pb.sum() + Gb.sum() - inter
            self._b_inter[c] += inter.to(self.device, self._b_inter.dtype)
            self._b_union[c] += union.to(self.device, self._b_union.dtype)
            del Pb, Gb

        # ---------- BF1 accumulation via OpenCV DT over contour points ----------
        # For each sample and each class, collect contour points and
        # do DT-based matching in both directions to accumulate numerators/denominators.
        radius = self.tolerance_radius
        if radius < 0:
            radius = 0

        # Move once to CPU numpy for contour ops (OpenCV CPU)
        P_cpu = P.detach().cpu().numpy()  # (N,C,H,W) float {0,1}
        G_cpu = G.detach().cpu().numpy()

        # Iterate per-image, per-class
        for n in range(N):
            
            # Prepare a per-class DT cache for GT and Pred (computed on demand)

            bfscores_temp = torch.zeros(self.num_classes, device=self.device, dtype=torch.float64)
            for c in range(0, self.num_classes):  # background (class 0) included
                precision=0
                recall=0
                dt_cache_gt = {}
                dt_cache_pr = {}
                # Extract binary masks for class c
                # Build binary masks in uint8 for OpenCV (exact pixels, no thickening)
                gt_mask = (G_cpu[n, c] > 0.0).astype(np.uint8)  # (H,W) {0,1}
                pr_mask = (P_cpu[n, c] > 0.0).astype(np.uint8)

                if gt_mask.sum() == 0 and pr_mask.sum() == 0:
                    try:
                        f1 = 2 * recall * precision / (recall + precision)
                    except:
                        f1 = torch.tensor(float('nan'), dtype=torch.float64)
                    if f1.isnan():
                        self._bfscores[c] += torch.tensor(0.0, dtype=torch.float64)
                    else:
                        self._bfscores[c] += f1
                        self.num_samples_class[c] += 1
                    bfscores_temp[c] = f1
                    continue  # nothing to match in either

                # Contour point lists (CHAIN_APPROX_NONE)
                contours_gt = self._contour_points(gt_mask)
                contours_pr = self._contour_points(pr_mask)

                # Totals (denominators): number of contour points on each side
                total_pr = len(contours_pr)
                total_gt = len(contours_gt)

                # Precision: GT vs Pred (how many pred points within radius of GT)
                if total_pr > 0 and total_gt > 0:
                    # Build/reuse GT distance transform
                    if 'gt' not in dt_cache_gt:
                        dt_cache_gt['gt'] = self._distance_transform_from_points(contours_gt, (H, W))
                    top_p = self._count_hits_via_dt(dt_cache_gt['gt'], contours_pr, radius)
                    precision= self._safe_div(torch.tensor(top_p, dtype=torch.float64), torch.tensor(total_pr, dtype=torch.float64))

                    # Recall: Pred vs GT (how many GT points within radius of Pred)
                    if 'pr' not in dt_cache_pr:
                        dt_cache_pr['pr'] = self._distance_transform_from_points(contours_pr, (H, W))
                    top_g = self._count_hits_via_dt(dt_cache_pr['pr'], contours_gt, radius)
                    recall= self._safe_div(torch.tensor(top_g, dtype=torch.float64), torch.tensor(total_gt, dtype=torch.float64))
                try:
                    f1 = 2 * recall * precision / (recall + precision)
                except:
                    f1 = torch.tensor(float('nan'), dtype=torch.float64)
                if f1.isnan():
                    self._bfscores[c] += torch.tensor(0.0, dtype=torch.float64)
                else:
                    self._bfscores[c] += f1
                    self.num_samples_class[c] += 1
                bfscores_temp[c] = f1
            self.mean_bf1 += torch.tensor(bfscores_temp.nanmean().item())
            self.num_samples += 1

    # --------------------- OpenCV helpers for BF1 (DT-based) ---------------------
    @staticmethod
    def _flatten_contours(contours) -> list:
        """Flatten OpenCV contours (list of (K,1,2)) to list-of-[x,y]."""
        if not contours:
            return []
        pts = np.concatenate([c.reshape(-1, 2) for c in contours], axis=0)
        return pts.tolist()

    def _contour_points(self, mask_hw: np.ndarray) -> list:
        """Get CHAIN_APPROX_NONE contour point list-of-[x,y] from a {0,1} HxW mask."""
        # OpenCV expects 0/255 uint8; nonzero are treated as foreground
        img=mask_hw
        if int(cv2.__version__.split('.')[0]) == 3:
            _, contours, _ = cv2.findContours(img, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        else:
            contours, _ = cv2.findContours(img, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        return self._flatten_contours(contours)

    @staticmethod
    def _distance_transform_from_points(points_xy: list, shape_hw: Tuple[int, int]) -> np.ndarray:
        """Build a DT (float32) where each pixel holds L2 distance to nearest point in `points_xy`."""
        H, W = shape_hw
        if len(points_xy) == 0:
            # All ones => DT distances are large to 'nearest zero'; invert logic to keep compatibility
            return np.full((H, W), np.inf, dtype=np.float32)
        A = np.zeros((H, W), dtype=np.uint8)
        pts = np.asarray(points_xy, dtype=np.int32)
        px = np.clip(pts[:, 0], 0, W - 1)
        py = np.clip(pts[:, 1], 0, H - 1)
        A[py, px] = 1
        mask_flag = getattr(cv2, "DIST_MASK_PRECISE", cv2.DIST_MASK_5)
        # Distance to nearest A-point: DT computes distance to nearest zero, so invert A
        dt = cv2.distanceTransform(1 - A, cv2.DIST_L2, mask_flag)  # float32
        return dt

    @staticmethod
    def _count_hits_via_dt(dt: np.ndarray, points_xy: list, radius: int, eps: float = 0.0) -> int:
        """Count how many points lie within strict '< radius^2' of the set represented by DT."""
        if len(points_xy) == 0:
            return 0
        H, W = dt.shape
        pts = np.asarray(points_xy, dtype=np.int32)
        px = np.clip(pts[:, 0], 0, W - 1)
        py = np.clip(pts[:, 1], 0, H - 1)
        d2 = (dt[py, px].astype(np.float64) ** 2)
        thr2 = float(radius) * float(radius)
        hits = (d2 < (thr2 - eps))  # strict '<'
        return int(hits.sum())

    # --------------------- Boundary extraction ---------------------
    def _boundary_from_region_faithful(self, mask_nc: torch.Tensor, iters: int) -> torch.Tensor:
        """
        mask_nc: (N,C,H,W) float in {0,1}
        Returns: boundary (N,C,H,W) bool, computed as:
          pad1 -> iter erosion3x3 -> crop1 -> (orig - eroded) > 0
        """
        N, C, H, W = mask_nc.shape
        # pad 1px zeros
        xpad = F.pad(mask_nc, (1, 1, 1, 1), value=0.0)      # (N,C,H+2,W+2)
        y = xpad
        if iters > 0:
            # 3x3 ones kernel via conv2d sum==9 (binary erosion)
            weight = torch.ones((1, 1, 3, 3), device=mask_nc.device)
            # one (sample, class) mask at a time: same result, 1/(N*C) of the peak memory at 12+ Mpx
            ybc = y.reshape(N * C, 1, H + 2, W + 2)
            out = torch.empty_like(ybc)
            for i in range(N * C):
                z = ybc[i:i + 1]
                for _ in range(iters):
                    z = (F.conv2d(z, weight, padding=1) == 9).to(z.dtype)
                out[i:i + 1] = z
            y = out.reshape(N, C, H + 2, W + 2)

        # boundary on padded grid, then crop back to (H,W)
        if xpad.dtype == torch.bool or y.dtype == torch.bool:
            xpad_b = xpad.to(torch.bool)
            y_b = y.to(torch.bool)
            boundary_pad = (xpad_b & (~y_b))
        else:
            boundary_pad = (xpad - y).clamp_(0.0, 1.0) > 0
        return boundary_pad[:, :, 1:H + 1, 1:W + 1]          # (N,C,H,W) bool

    # --------------------- Morphology (for BF1 tolerance) ---------------------
    @staticmethod
    def _dilate_nc(mask_nc: torch.Tensor, radius: int) -> torch.Tensor:
        """Binary dilation on (N,C,H,W) via max-pool; returns same dtype."""
        if radius <= 0:
            return mask_nc
        N, C, H, W = mask_nc.shape
        x = mask_nc.reshape(N * C, 1, H, W).to(torch.float32)
        y = F.max_pool2d(x, kernel_size=2 * radius + 1, stride=1, padding=radius)
        return y.reshape(N, C, H, W).to(mask_nc.dtype)

    # ------------------------- Safe division -------------------------
    @staticmethod
    def _safe_div(num: torch.Tensor, den: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(num, dtype=torch.float64)
        nz = den > 0
        out[nz] = num[nz] / den[nz]
        return out

    # ------------------------- Region metrics -------------------------
    def compute_iou(self) -> Tuple[List[float], float]:
        inter = self.hist.diag()
        pred  = self.hist.sum(0)
        gt    = self.hist.sum(1)
        ious = self._safe_div(inter, pred + gt - inter)
        miou = float(ious.mean().item())
        return (ious * 100).cpu().numpy().round(2).tolist(), round(miou * 100, 2)

    def compute_f1(self) -> Tuple[List[float], float]:
        f1 = self._safe_div(2 * self.hist.diag(), self.hist.sum(0) + self.hist.sum(1))
        mf1 = float(f1.mean().item())
        return (f1 * 100).cpu().numpy().round(2).tolist(), round(mf1 * 100, 2)

    def compute_pixel_acc(self) -> Tuple[List[float], float]:
        acc = self._safe_div(self.hist.diag(), self.hist.sum(1))
        macc = float(acc.mean().item())
        return (acc * 100).cpu().numpy().round(2).tolist(), round(macc * 100, 2)

    # ------------------------- Boundary IoU -------------------------
    def compute_biou(self) -> Tuple[List[float], float]:
        biou = self._safe_div(self._b_inter, self._b_union)
        mbiou = float(biou.mean().item())
        return (biou * 100).cpu().numpy().round(2).tolist(), round(mbiou * 100, 2)

    # ------------------------- Boundary F1 -------------------------
    def compute_bf1(self) -> Tuple[List[float], float]:
        bf1=self._safe_div(self._bfscores, self.num_samples_class)
        mbf1 = (self.mean_bf1/self.num_samples).cpu().numpy()
        return (bf1*100).cpu().numpy().round(2).tolist(), round(mbf1*100, 2)
    
    # ------------------------- Optional: summary like MMSeg -------------------------
    def compute_summary(self, metrics: List[str] = ['mIoU', 'mBIoU', 'mFscore'],
                        include_per_class: bool = False) -> dict:
        allowed = {'mIoU', 'mDice', 'mFscore', 'mBIoU'}
        assert set(metrics).issubset(allowed)

        inter = self.hist.diag()
        pred  = self.hist.sum(0)
        gt    = self.hist.sum(1)
        aAcc = float((inter.sum() / gt.sum().clamp_min(1)).item())

        out = {'aAcc': round(aAcc * 100, 2)}
        pc  = {}

        if 'mIoU' in metrics:
            iou = self._safe_div(inter, pred + gt - inter)
            out['mIoU'] = round(float(iou.mean().item()) * 100, 2)
            if include_per_class: pc['IoU'] = (iou * 100).cpu().numpy().round(2).tolist()

        if 'mDice' in metrics:
            dice = self._safe_div(2 * inter, pred + gt)
            out['mDice'] = round(float(dice.mean().item()) * 100, 2)
            if include_per_class: pc['Dice'] = (dice * 100).cpu().numpy().round(2).tolist()

        if 'mFscore' in metrics:
            precision = self._safe_div(inter, pred)
            recall    = self._safe_div(inter, gt)
            denom = (self.beta ** 2) * precision + recall
            fscore = torch.zeros_like(denom, dtype=torch.float64)
            nz = denom > 0
            fscore[nz] = (1 + self.beta ** 2) * precision[nz] * recall[nz] / denom[nz]
            out['mFscore']    = round(float(fscore.mean().item()) * 100, 2)
            out['mPrecision'] = round(float(precision.mean().item()) * 100, 2)
            out['mRecall']    = round(float(recall.mean().item()) * 100, 2)
            if include_per_class:
                pc['Fscore']    = (fscore * 100).cpu().numpy().round(2).tolist()
                pc['Precision'] = (precision * 100).cpu().numpy().round(2).tolist()
                pc['Recall']    = (recall * 100).cpu().numpy().round(2).tolist()

        if 'mBIoU' in metrics:
            biou = self._safe_div(self._b_inter, self._b_union)
            out['mBIoU'] = round(float(biou.mean().item()) * 100, 2)
            if include_per_class: pc['BIoU'] = (biou * 100).cpu().numpy().round(2).tolist()

        if self.nan_to_num is not None:
            for k, v in list(out.items()):
                if isinstance(v, float) and (v != v):  # NaN
                    out[k] = float(self.nan_to_num)
            if include_per_class:
                for k, arr in pc.items():
                    pc[k] = [self.nan_to_num if (isinstance(x, float) and x != x) else x for x in arr]

        if include_per_class:
            out.update(pc)
        return out

    # ------------------------- DDP -------------------------
    def sync(self) -> None:
        """Sum every accumulator over the DDP ranks, in place."""
        if not (dist.is_available() and dist.is_initialized()):
            return
        dist.barrier()
        for t in (self.hist, self._b_inter, self._b_union, self._bfscores, self.num_samples, self.mean_bf1,
                  self.num_samples_class):
            dist.all_reduce(t, op=dist.ReduceOp.SUM)
