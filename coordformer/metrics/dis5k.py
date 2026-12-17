"""DIS5K metrics (paper Table 1b): F_beta (max/mean), weighted F_beta, MAE, S-measure, E-measure, HCE, plus IoU/BIoU.

F, E and S-measure and weighted F follow PySODMetrics (https://github.com/lartpang/PySODMetrics, MIT); HCE follows the
official DIS code (https://github.com/xuebinqin/DIS, Apache-2.0). The metrics are computed on the BINARY (argmax) prediction, averaged over images. For a binary
map the F/E-measure curves are flat, so the "changeable" (mean-over-thresholds) and max values coincide.
"""
import math
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from scipy.ndimage import convolve, distance_transform_edt as bwdist
from skimage.measure import label
from skimage.morphology import disk, skeletonize

_EPS = torch.finfo(torch.float64).eps
_TYPE = torch.float64


def _get_adaptive_threshold(matrix: torch.Tensor, max_value: float = 1) -> float:
    return min(2 * matrix.mean(), max_value)


class DIS5KMetrics:
    """
    Region metrics + Boundary IoU (BIoU) + integrated region metrics.
    'update' expects ALREADY ARGMAXED predictions with shape (N,H,W) and dtype long/int64.
    """

    def __init__(self,
                 num_classes: int,
                 ignore_label: int,
                 device,
                 beta: int = 1,
                 nan_to_num: Optional[float] = None,
                 dilation_ratio: float = 0.001,
                 tolerance_radius: int = 2) -> None:
        self.num_classes = num_classes
        self.ignore_label = ignore_label
        self.device = device
        self.beta = beta
        self.nan_to_num = nan_to_num
        self.dilation_ratio = float(dilation_ratio)
        self.tolerance_radius = int(tolerance_radius)

        # Confusion matrix
        self.hist = torch.zeros((num_classes, num_classes), device=device, dtype=torch.float64)

        # Boundary IoU accumulators
        self._b_inter = torch.zeros(num_classes, device=device, dtype=torch.float64)
        self._b_union = torch.zeros(num_classes, device=device, dtype=torch.float64)

        # Sample counter
        self.num_samples = torch.tensor(0, device=device, dtype=torch.float64)

        # Region metrics accumulators (sums to average later)
        self.mae = torch.tensor(0.0, device=device, dtype=torch.float64)

        self.hce = torch.tensor(0.0, device=device, dtype=torch.float64)
        self.changeable_ems = torch.tensor(0.0, device=device, dtype=torch.float64)  # mean of curve values
        self.adaptive_ems = torch.tensor(0.0, device=device, dtype=torch.float64)

        self.beta_f = 0.3
        self.precisions = torch.tensor(0.0, device=device, dtype=torch.float64)  # mean over thresholds
        self.recalls = torch.tensor(0.0, device=device, dtype=torch.float64)
        self.changeable_fms = torch.tensor(0.0, device=device, dtype=torch.float64)
        self.adaptive_fms = torch.tensor(0.0, device=device, dtype=torch.float64)

        self.sms = torch.tensor(0.0, device=device, dtype=torch.float64)
        self.alpha = 0.5

        self.weighted_fms = torch.tensor(0.0, device=device, dtype=torch.float64)

    # ------------------------- Update -------------------------
    @torch.no_grad()
    def update(self,
               pred: torch.Tensor,        # (N,H,W) already argmaxed labels (long)
               target: torch.Tensor) -> None:      # (N,H,W) int labels

        # Ensure shapes/types
        assert pred.dim() == 3, "pred must be (N,H,W) argmaxed labels"
        pred_lbl = pred.long()
        target = target.long()

        # Mask ignore
        valid = (target != self.ignore_label)

        # ---- Region confusion matrix ----
        idx = (target[valid] * self.num_classes + pred_lbl[valid]).to(torch.int64)
        self.hist += torch.bincount(idx, minlength=self.num_classes**2).view(self.num_classes, self.num_classes)

        # ---- Boundary IoU thickness ----
        N, H, W = pred_lbl.shape
        t = max(1, int(round(self.dilation_ratio * math.sqrt(H * H + W * W))))

        # Zero out invalid pixels
        pred_v = pred_lbl.clone(); pred_v[~valid] = 0
        gt_v   = target.clone();   gt_v[~valid]   = 0

        # One-hot (N,C,H,W) float in {0,1}
        P = F.one_hot(pred_v.clamp(min=0), num_classes=self.num_classes).permute(0, 3, 1, 2).to(torch.float32)
        G = F.one_hot(gt_v.clamp(min=0),   num_classes=self.num_classes).permute(0, 3, 1, 2).to(torch.float32)
        valid_f = valid.unsqueeze(1).to(P.dtype)
        P *= valid_f; G *= valid_f

        # ---------- BIoU ----------
        Pb = self._boundary_from_region_faithful(P, t)
        Gb = self._boundary_from_region_faithful(G, t)
        inter = (Pb & Gb).sum(dim=(0, 2, 3)).to(self._b_inter.dtype)
        union = (Pb.sum(dim=(0, 2, 3)) + Gb.sum(dim=(0, 2, 3)) - inter).to(self._b_union.dtype)
        self._b_inter += inter
        self._b_union += union

        # Count sample
        self.num_samples += 1

        # === Region-based metrics ===
        # For region metrics we need binary maps in {0,1}; use foreground "any class > 0" as typical SOD/COD setup.
        # If you need per-class versions, you can loop over channels similarly to BIoU.
        pred_bin = (pred_v > 0)
        gt_bin   = (gt_v   > 0)

        # Store sizes for EM
        self.gt_fg_numel = torch.count_nonzero(gt_bin)
        self.gt_size = torch.tensor(gt_bin.numel(), dtype=torch.float64, device=self.device)

        # --- E-measure (changeable curve mean + adaptive) ---
        em_curve = self.cal_changeable_em(pred_bin.to(torch.float32), gt_bin)
        self.changeable_ems += em_curve.mean()                          # mean of the curve
        self.adaptive_ems += self.cal_adaptive_em(pred_bin, gt_bin)

        # --- F-measure (PR curve) ---
        pr_p, pr_r, pr_f = self.cal_pr(pred_bin, gt_bin)
        self.precisions += pr_p.mean()
        self.recalls += pr_r.mean()
        self.changeable_fms += pr_f.mean()
        self.adaptive_fms += self.cal_adaptive_fm(pred_bin, gt_bin)

        # --- MAE ---
        self.mae += torch.mean((pred_bin.to(torch.float32) - gt_bin.to(torch.float32)).abs()).to(torch.float64)

        # --- Weighted F-measure (NumPy path) ---
        if torch.any(gt_bin):
            self.weighted_fms += self.cal_wfm(pred_bin.cpu().numpy().astype(np.uint8),
                                              gt_bin.cpu().numpy().astype(np.uint8)).to(self.device, torch.float64)

        # --- S-measure ---
        self.sms += self.cal_sm(pred_bin.to(torch.float32), gt_bin.to(torch.float32)).to(torch.float64)

        # --- HCE (CPU, OpenCV) ---
        gt_ske = skeletonize(gt_bin[0].cpu().numpy().astype(bool)).astype(np.uint8)
        self.hce += torch.tensor(self.cal_hce(pred_bin[0].cpu().numpy().astype(np.uint8) * 255,
                                              gt_bin[0].cpu().numpy().astype(np.uint8) * 255,
                                              gt_ske),
                                 device=self.device, dtype=torch.float64)

    # --------------------- Boundary extraction ---------------------
    def _boundary_from_region_faithful(self, mask_nc: torch.Tensor, iters: int) -> torch.Tensor:
        N, C, H, W = mask_nc.shape
        xpad = F.pad(mask_nc, (1, 1, 1, 1), value=0.0)
        y = xpad
        if iters > 0:
            weight = torch.ones((1, 1, 3, 3), device=mask_nc.device)
            ybc = y.reshape(N * C, 1, H + 2, W + 2)
            for _ in range(iters):
                s = F.conv2d(ybc, weight, padding=1)
                ybc = (s == 9).to(ybc.dtype)
            y = ybc.reshape(N, C, H + 2, W + 2)

        if xpad.dtype == torch.bool or y.dtype == torch.bool:
            boundary_pad = (xpad.to(torch.bool) & (~y.to(torch.bool)))
        else:
            boundary_pad = (xpad - y).clamp_(0.0, 1.0) > 0
        return boundary_pad[:, :, 1:H + 1, 1:W + 1]

    # --------------------- Utilities ---------------------
    @staticmethod
    def _safe_div(num: torch.Tensor, den: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(num, dtype=torch.float64)
        nz = den > 0
        out[nz] = num[nz] / (den[nz] + 0.0)
        return out

    # --------------------- E-measure helpers ---------------------
    def cal_adaptive_fm(self, pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        adaptive_threshold = _get_adaptive_threshold(pred.to(torch.float32), max_value=1)
        bin_pred = pred >= adaptive_threshold
        inter = (bin_pred & gt).sum()
        if inter == 0:
            return torch.tensor(0.0, device=pred.device, dtype=torch.float64)
        pre = inter / max(bin_pred.sum(), 1)
        rec = inter / max(gt.sum(), 1)
        fm = (1 + self.beta_f) * pre * rec / (self.beta_f * pre + rec + _EPS)
        return fm.to(torch.float64)

    def cal_pr(self, pred: torch.Tensor, gt: torch.Tensor) -> tuple:
        """
        pred, gt: bool tensors (N,H,W) or (H,W), foreground task.
        Returns precision, recall, f at 256 thresholds (averaged over batch) → each [256] float64.
        """
        p = pred.to(torch.float64)
        g = gt.to(torch.bool)

        # Quantize to uint8 bins
        p255 = (p * 255.0).round().to(torch.int64)
        fg_vals = p255[g]
        bg_vals = p255[~g]

        fg_hist = torch.bincount(fg_vals, minlength=256).to(torch.float64)
        bg_hist = torch.bincount(bg_vals, minlength=256).to(torch.float64)

        fg_w_thrs = torch.cumsum(torch.flip(fg_hist, dims=[0]), dim=0)
        bg_w_thrs = torch.cumsum(torch.flip(bg_hist, dims=[0]), dim=0)

        TPs = fg_w_thrs
        Ps = fg_w_thrs + bg_w_thrs
        Ps[Ps == 0] = 1
        T = max(g.sum().to(torch.float64), torch.tensor(1.0, device=p.device))

        precisions = TPs / Ps
        recalls = TPs / T
        numerator = (1 + self.beta_f) * precisions * recalls
        denominator = torch.where(numerator == 0, torch.tensor(1.0, device=p.device, dtype=torch.float64),
                                  self.beta_f * precisions + recalls)
        f_curve = numerator / denominator
        return precisions, recalls, f_curve

    def cal_adaptive_em(self, pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        thr = _get_adaptive_threshold(pred.to(torch.float32), max_value=1)
        return self.cal_em_with_threshold(pred, gt, threshold=thr)

    def cal_changeable_em(self, pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        return self.cal_em_with_cumsumhistogram(pred, gt)

    def cal_em_with_threshold(self, pred: torch.Tensor, gt: torch.Tensor, threshold: float) -> torch.Tensor:
        p = (pred.to(torch.float64) >= threshold)
        g = gt.to(torch.bool)

        fg_fg = (p & g).sum().to(torch.float64)
        fg_bg = (p & (~g)).sum().to(torch.float64)

        pred_fg = fg_fg + fg_bg
        pred_bg = self.gt_size - pred_fg

        if self.gt_fg_numel == 0:
            enhanced_matrix_sum = pred_bg
        elif self.gt_fg_numel == self.gt_size:
            enhanced_matrix_sum = pred_fg
        else:
            parts_numel, combinations = self.generate_parts_numel_combinations(fg_fg, fg_bg, pred_fg, pred_bg)
            results = []
            for part_numel, (a, b) in zip(parts_numel, combinations):
                align = 2 * (a * b) / (a * a + b * b + _EPS)
                enh = (align + 1) ** 2 / 4
                results.append(enh * part_numel)
            enhanced_matrix_sum = sum(results)

        em = enhanced_matrix_sum / (self.gt_size - 1 + _EPS)
        return em

    def cal_em_with_cumsumhistogram(self, pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        p = pred.to(torch.float64).clamp_(0, 1)
        g = gt.to(torch.bool)

        p255 = (p * 255.0).round().to(torch.int64)
        fg_vals = p255[g]
        bg_vals = p255[~g]

        fg_hist = torch.bincount(fg_vals, minlength=256).to(torch.float64)
        bg_hist = torch.bincount(bg_vals, minlength=256).to(torch.float64)

        fg_w = torch.cumsum(torch.flip(fg_hist, dims=[0]), dim=0)
        bg_w = torch.cumsum(torch.flip(bg_hist, dims=[0]), dim=0)

        gt_size = torch.tensor(p.numel(), dtype=torch.float64, device=p.device)
        gt_fg = g.sum().to(torch.float64)

        pred_fg = fg_w + bg_w
        pred_bg = gt_size - pred_fg

        all_bg = (gt_fg == 0)
        all_fg = (gt_fg == gt_size)

        fg_fg = fg_w
        fg_bg = bg_w
        bg_fg = gt_fg - fg_w
        bg_bg = pred_bg - bg_fg

        mean_pred = pred_fg / gt_size
        mean_gt = gt_fg / gt_size

        a_fg = 1 - mean_pred
        a_bg = 0 - mean_pred
        b_fg = 1 - mean_gt
        b_bg = 0 - mean_gt

        def enh(a, b):
            align = (2.0 * (a * b)) / (a * a + b * b + _EPS)
            return (align + 1.0).pow(2) / 4.0

        e1 = enh(a_fg, b_fg) * fg_fg
        e2 = enh(a_fg, b_bg) * fg_bg
        e3 = enh(a_bg, b_fg) * bg_fg
        e4 = enh(a_bg, b_bg) * bg_bg
        enhanced_sum_general = e1 + e2 + e3 + e4

        enhanced_sum = torch.where(all_bg, pred_bg, torch.where(all_fg, pred_fg, enhanced_sum_general))
        em = enhanced_sum / (gt_size - 1.0 + _EPS)
        return em  # [256] float64

    def generate_parts_numel_combinations(self, fg_fg_numel, fg_bg_numel, pred_fg_numel, pred_bg_numel):
        bg_fg_numel = self.gt_fg_numel - fg_fg_numel
        bg_bg_numel = pred_bg_numel - bg_fg_numel

        parts_numel = [fg_fg_numel, fg_bg_numel, bg_fg_numel, bg_bg_numel]

        mean_pred_value = pred_fg_numel / self.gt_size
        mean_gt_value = self.gt_fg_numel / self.gt_size

        demeaned_pred_fg_value = 1 - mean_pred_value
        demeaned_pred_bg_value = 0 - mean_pred_value
        demeaned_gt_fg_value = 1 - mean_gt_value
        demeaned_gt_bg_value = 0 - mean_gt_value

        combinations = [
            (demeaned_pred_fg_value, demeaned_gt_fg_value),
            (demeaned_pred_fg_value, demeaned_gt_bg_value),
            (demeaned_pred_bg_value, demeaned_gt_fg_value),
            (demeaned_pred_bg_value, demeaned_gt_bg_value)
        ]
        return parts_numel, combinations

    # --------------------- S-measure ---------------------
    def cal_sm(self, pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        y = torch.mean(gt)
        if y == 0:
            return (1 - torch.mean(pred)).to(torch.float64)
        elif y == 1:
            return torch.mean(pred).to(torch.float64)
        else:
            return (self.alpha * self.object(pred, gt) + (1 - self.alpha) * self.region(pred, gt)).clamp_min(0).to(torch.float64)

    def object(self, pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        fg = pred * gt
        bg = (1 - pred) * (1 - gt)
        u = torch.mean(gt)
        return u * self.s_object(fg, gt) + (1 - u) * self.s_object(bg, 1 - gt)

    def s_object(self, pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        x = torch.mean(pred[gt == 1])
        sigma_x = torch.std(pred[gt == 1], unbiased=True)
        score = 2 * x / (torch.pow(x, 2) + 1 + sigma_x + _EPS)
        return score

    def region(self, pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        x, y = self.centroid(gt)
        info = self.divide_with_xy(pred, gt, x, y)
        w1, w2, w3, w4 = info['weight']
        p1, p2, p3, p4 = info['pred']
        g1, g2, g3, g4 = info['gt']
        s1 = self.ssim(p1, g1); s2 = self.ssim(p2, g2); s3 = self.ssim(p3, g3); s4 = self.ssim(p4, g4)
        return w1 * s1 + w2 * s2 + w3 * s3 + w4 * s4

    def centroid(self, matrix: torch.Tensor) -> tuple:
        _,h, w = matrix.shape
        area_object = torch.count_nonzero(matrix)
        if area_object == 0:
            x = torch.round(torch.tensor(w / 2))
            y = torch.round(torch.tensor(h / 2))
        else:
            ys, xs = torch.nonzero(matrix[0], as_tuple=True)
            y = torch.round(ys.float().mean())
            x = torch.round(xs.float().mean())
        return int(x.item()) + 1, int(y.item()) + 1

    def divide_with_xy(self, pred: torch.Tensor, gt: torch.Tensor, x, y) -> dict:
        gt=gt[0]
        pred=pred[0]
        h, w = gt.shape
        area = h * w

        gt_LT = gt[0:y, 0:x]; gt_RT = gt[0:y, x:w]; gt_LB = gt[y:h, 0:x]; gt_RB = gt[y:h, x:w]
        pred_LT = pred[0:y, 0:x]; pred_RT = pred[0:y, x:w]; pred_LB = pred[y:h, 0:x]; pred_RB = pred[y:h, x:w]

        w1 = x * y / area; w2 = y * (w - x) / area; w3 = (h - y) * x / area
        w4 = 1 - w1 - w2 - w3

        return dict(gt=(gt_LT, gt_RT, gt_LB, gt_RB),
                    pred=(pred_LT, pred_RT, pred_LB, pred_RB),
                    weight=(w1, w2, w3, w4))

    def ssim(self, pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        pred[0]
        gt[0]
        h, w = pred.shape
        N = h * w
        x = torch.mean(pred); y = torch.mean(gt)
        sigma_x = torch.sum((pred - x) ** 2) / (N - 1)
        sigma_y = torch.sum((gt - y) ** 2) / (N - 1)
        sigma_xy = torch.sum((pred - x) * (gt - y)) / (N - 1)
        alpha = 4 * x * y * sigma_xy
        beta = (x ** 2 + y ** 2) * (sigma_x + sigma_y)
        if alpha != 0:
            score = alpha / (beta + _EPS)
        elif alpha == 0 and beta == 0:
            score = 1
        else:
            score = 0
        return score

    # --------------------- Weighted F-measure (NumPy path) ---------------------
    def cal_wfm(self, pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        """
        Weighted F-measure (WFM) with distance transform, NumPy/Scipy path.
        Accepts pred, gt as torch tensors of shape (H,W) or (N,H,W) with values in {0,1}.
        Returns a single torch.float64 scalar on self.device (mean over batch if N>1).
        """
        pred_np = pred
        gt_np   = gt
        # Ensure at least 2D
        if pred_np.ndim == 2:  # (H, W)
            q = self._wfm_single_np(pred_np.astype(np.float64), gt_np.astype(np.uint8))
            return torch.tensor(q, dtype=torch.float64, device=self.device)
        elif pred_np.ndim == 3:  # (N, H, W)
            scores = []
            for i in range(pred_np.shape[0]):
                q = self._wfm_single_np(
                    pred_np[i].astype(np.float64),
                    gt_np[i].astype(np.uint8)
                )
                scores.append(q)
            return torch.tensor(float(np.mean(scores)), dtype=torch.float64, device=self.device)
        else:
            raise ValueError(f"cal_wfm expects (H,W) or (N,H,W), got shape {pred_np.shape}")

    def _wfm_single_np(self, pred: np.ndarray, gt: np.ndarray) -> float:
        """
        pred: float64 (H,W) in {0,1}
        gt:   uint8   (H,W) in {0,1}
        Returns float (Python) for a single image.
        """
        # Distance transform (on background of GT)
        Dst, Idxt = bwdist(gt == 0, return_indices=True)  # Dst: (H,W), Idxt: (2,H,W)

        # |pred - gt|
        E = np.abs(pred - gt)
        Et = E.copy()

        # Pull nearest-foreground error values for background pixels
        gt0 = (gt == 0)                     # 1-D mask when used as boolean index
        rows = Idxt[0][gt0]                 # 1-D indices
        cols = Idxt[1][gt0]                 # 1-D indices
        Et[gt0] = E[rows, cols]             # RHS is 1-D -> OK for boolean assignment

        # Gaussian smoothing of Et
        K  = self.matlab_style_gauss2D((7, 7), sigma=5)
        EA = convolve(Et, weights=K, mode="constant", cval=0)

        # MIN_E_EA = E ; replace by EA where GT==1 & EA<E
        MIN_E_EA = np.where((gt == 1) & (EA < E), EA, E)

        # Pixel importance
        B = np.where(gt0, 2 - np.exp(np.log(0.5) / 5 * Dst), 1.0)
        Ew = MIN_E_EA * B

        # Weighted counts
        TPw = float(gt.sum()) - float(Ew[gt == 1].sum())
        FPw = float(Ew[gt0].sum())

        # Precision/Recall
        R = 1.0 - float(np.mean(Ew[gt == 1])) if gt.sum() > 0 else 0.0
        denom = TPw + FPw + np.finfo(np.float64).eps
        P = TPw / denom

        # Q = (1+beta^2) * R * P / (R + beta^2 * P + eps)
        beta2 = float(self.beta)
        Q = (1.0 + beta2) * R * P / (R + beta2 * P + np.finfo(np.float64).eps)
        return float(Q)

    def matlab_style_gauss2D(self, shape: tuple = (7, 7), sigma: int = 5) -> np.ndarray:
        m, n = [(ss - 1) / 2 for ss in shape]
        y, x = np.ogrid[-m: m + 1, -n: n + 1]
        h = np.exp(-(x * x + y * y) / (2 * sigma * sigma))
        h[h < np.finfo(h.dtype).eps * h.max()] = 0
        sumh = h.sum()
        if sumh != 0:
            h /= sumh
        return h

    # --------------------- HCE (NumPy/OpenCV) ---------------------
    def cal_hce(self,
            pred: np.ndarray,
            gt: np.ndarray,
            gt_ske: np.ndarray,
            relax: int = 5,
            epsilon: float = 2.0) -> float:
        """
        Only adds:
        - squeeze to 2-D if (H,W,1)
        - contiguous uint8 buffers
        - auto-upscale 0/1 masks to 0/255 to keep the exact 128-threshold behavior
        """

        def _u8_2d(x: np.ndarray) -> np.ndarray:
            # squeeze channel-last singleton if present
            if x.ndim == 3 and x.shape[-1] == 1:
                x = x[..., 0]
            elif x.ndim > 2:
                x = np.squeeze(x)
            # ensure uint8
            x = x.astype(np.uint8, copy=False)
            # if mask is 0/1, upscale to 0/255 so that (x > 128) reproduces expected binarization
            if x.max() <= 1:
                x = (x * 255).astype(np.uint8, copy=False)
            # contiguous for OpenCV
            return np.ascontiguousarray(x)

        gt   = _u8_2d(gt)
        pred = _u8_2d(pred)
        gt_ske = _u8_2d(gt_ske)

        # foreground: > 128
        gt   = (gt   > 128).astype(np.uint8)
        pred = (pred > 128).astype(np.uint8)

        Union = np.logical_or(gt, pred)
        TP = np.logical_and(gt, pred)
        FP = pred - TP
        FN = gt - TP

        # 3x3 cross
        k = disk(1).astype(np.uint8)

        # relax the Union of gt and pred
        Union_erode = Union.copy()
        Union_erode = cv2.erode(Union_erode.astype(np.uint8), k, iterations=int(relax)).astype(bool)

        # --- relaxed False Positive regions ---
        FP_ = np.logical_and(FP, Union_erode)
        for _ in range(int(relax)):
            FP_ = cv2.dilate(FP_.astype(np.uint8), k).astype(bool)
            FP_ = np.logical_and(FP_, 1 - np.logical_or(TP, FN))
        FP_ = np.logical_and(FP, FP_)

        # --- relaxed False Negative regions ---
        FN_ = np.logical_and(FN, Union_erode)
        for _ in range(int(relax)):
            FN_ = cv2.dilate(FN_.astype(np.uint8), k).astype(bool)
            FN_ = np.logical_and(FN_, 1 - np.logical_or(TP, FP))
        FN_ = np.logical_and(FN, FN_)
        FN_ = np.logical_or(FN_, np.logical_xor(gt_ske, np.logical_and(TP, gt_ske)))

        # find contours (same flags)
        ctrs_FP, _ = cv2.findContours(FP_.astype(np.uint8), cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
        bdies_FP, indep_cnt_FP = self.filter_bdy_cond(ctrs_FP, FP_.astype(np.uint8), np.logical_or(TP, FN_))

        ctrs_FN, _ = cv2.findContours(FN_.astype(np.uint8), cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
        bdies_FN, indep_cnt_FN = self.filter_bdy_cond(ctrs_FN, FN_.astype(np.uint8),
                                                    1 - np.logical_or(np.logical_or(TP, FP_), FN_))

        _, _, poly_FP_point_cnt = self.approximate_RDP(bdies_FP, epsilon=epsilon)
        _, _, poly_FN_point_cnt = self.approximate_RDP(bdies_FN, epsilon=epsilon)

        return float(poly_FP_point_cnt + indep_cnt_FP + poly_FN_point_cnt + indep_cnt_FN)

    def filter_bdy_cond(self, bdy_, mask, cond):

        cond = cv2.dilate(cond.astype(np.uint8), disk(1))
        labels = label(mask) # find the connected regions
        lbls = np.unique(labels) # the indices of the connected regions
        indep = np.ones(lbls.shape[0]) # the label of each connected regions
        indep[0] = 0 # 0 indicate the background region

        boundaries = []
        h,w = cond.shape[0:2]
        ind_map = np.zeros((h, w))
        indep_cnt = 0

        for i in range(0, len(bdy_)):
            tmp_bdies = []
            tmp_bdy = []
            for j in range(0, bdy_[i].shape[0]):
                r, c = bdy_[i][j,0,1],bdy_[i][j,0,0]

                if(np.sum(cond[r, c])==0 or ind_map[r, c]!=0):
                    if(len(tmp_bdy)>0):
                        tmp_bdies.append(tmp_bdy)
                        tmp_bdy = []
                    continue
                tmp_bdy.append([c, r])
                ind_map[r, c] =  ind_map[r, c] + 1
                indep[labels[r, c]] = 0 # indicates part of the boundary of this region needs human correction
            if(len(tmp_bdy)>0):
                tmp_bdies.append(tmp_bdy)

            # check if the first and the last boundaries are connected
            # if yes, invert the first boundary and attach it after the last boundary
            if(len(tmp_bdies)>1):
                first_x, first_y = tmp_bdies[0][0]
                last_x, last_y = tmp_bdies[-1][-1]
                if((abs(first_x-last_x)==1 and first_y==last_y) or
                (first_x==last_x and abs(first_y-last_y)==1) or
                (abs(first_x-last_x)==1 and abs(first_y-last_y)==1)
                ):
                    tmp_bdies[-1].extend(tmp_bdies[0][::-1])
                    del tmp_bdies[0]

            for k in range(0, len(tmp_bdies)):
                tmp_bdies[k] =  np.array(tmp_bdies[k])[:, np.newaxis, :]
            if(len(tmp_bdies)>0):
                boundaries.extend(tmp_bdies)

        return boundaries, np.sum(indep)

    # this function approximate each boundary by DP algorithm
    # https://en.wikipedia.org/wiki/Ramer%E2%80%93Douglas%E2%80%93Peucker_algorithm
    def approximate_RDP(self, boundaries, epsilon=1.0):

        boundaries_ = []
        boundaries_len_ = []
        pixel_cnt_ = 0

        # polygon approximate of each boundary
        for i in range(0, len(boundaries)):
            boundaries_.append(cv2.approxPolyDP(boundaries[i], epsilon, False))

        # count the control points number of each boundary and the total control points number of all the boundaries
        for i in range(0, len(boundaries_)):
            boundaries_len_.append(len(boundaries_[i]))
            pixel_cnt_ = pixel_cnt_ + len(boundaries_[i])

        return boundaries_, boundaries_len_, pixel_cnt_

    # --------------------- Summaries ---------------------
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

    def compute_e_measure(self) -> float:
        # returns (mean changeable EM, mean adaptive EM)
        return round(float(self.changeable_ems.item() / self.num_samples), 4), \
               round(float(self.adaptive_ems.item() / self.num_samples), 4)

    def compute_mae(self) -> float:
        return round(float(self.mae.item() / self.num_samples), 4)

    def compute_f_measure(self) -> float:
        # returns (mean PR-F over thresholds, mean adaptive F)
        return round(float(self.changeable_fms.item() / self.num_samples), 4), \
               round(float(self.adaptive_fms.item() / self.num_samples), 4)

    def compute_s_measure(self) -> float:
        return round(float(self.sms.item() / self.num_samples), 4)

    def compute_weighted_fm(self) -> float:
        return round(float(self.weighted_fms.item() / self.num_samples), 4)

    def compute_hce(self) -> float:
        return round(float(self.hce.item() / self.num_samples), 4)

    def compute_biou(self) -> Tuple[List[float], float]:
        biou = self._safe_div(self._b_inter, self._b_union)
        mbiou = float(biou.mean().item())
        return (biou * 100).cpu().numpy().round(2).tolist(), round(mbiou * 100, 2)

    # ------------------------- DDP -------------------------
    def sync(self) -> None:
        """Sum every accumulator over the DDP ranks, in place."""
        if not (dist.is_available() and dist.is_initialized()):
            return
        dist.barrier()
        for t in (self.hist, self._b_inter, self._b_union, self.num_samples, self.hce, self.changeable_ems,
                  self.adaptive_ems, self.adaptive_fms, self.precisions, self.recalls, self.changeable_fms, self.mae,
                  self.weighted_fms, self.sms):
            dist.all_reduce(t, op=dist.ReduceOp.SUM)
