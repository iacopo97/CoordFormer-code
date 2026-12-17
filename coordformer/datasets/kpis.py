"""KPIs 2024 Task 2 (WSI-level glomeruli segmentation): binary, whole-slide images read with OpenSlide.

root/{train,val,test}/Task2_WSI_level/{56Nx,DN,NEP25,normal}/{name}_wsi.tiff + {name}_mask.tiff   (30 / 8 / 12 WSIs)

train: each item is a random crop_size x crop_size crop (default 6144) of a random WSI; an epoch has
       samples_per_epoch items.
val  : crops_per_wsi deterministic crops per WSI (the model-selection metric during training), or the whole
       slide with full_wsi=True. The paper's test numbers come from tools/eval_kpis.py, which streams every WSI
       in 6144 x 6144 tiles instead.

Note (as in the paper run, affects training only): the crop generator is a numpy Generator created in
__init__, so the DataLoader workers of one rank start from the same state and draw the same crop sequence
(DDP ranks differ). Set `worker_seeding=True` to give every worker its own stream.
"""
import glob
import os
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, get_worker_info

from .mass13k import finish_sample

try:
    import openslide
    _HAS_OPENSLIDE = True
except ImportError:
    _HAS_OPENSLIDE = False
import tifffile


def kpis_pairs(root: str, split: str) -> list:
    """[(wsi_path, mask_path)] for a split, sorted by mask path."""
    task_dir = Path(root) / split / 'Task2_WSI_level'
    if not task_dir.is_dir():
        raise FileNotFoundError(f"Expected directory not found: {task_dir}")
    masks = sorted(str(p) for p in task_dir.glob('*/*_mask.tiff'))
    masks += sorted(str(p) for p in task_dir.glob('*/*_mask.tif'))
    pairs = []
    for m in masks:
        stem = m[:-len('_mask.tiff')] if m.endswith('_mask.tiff') else m[:-len('_mask.tif')]
        for ext in ('_wsi.tiff', '_wsi.tif'):
            if os.path.exists(stem + ext):
                pairs.append((stem + ext, m))
                break
    return pairs


class KPIs(Dataset):
    CLASSES = ['background', 'glomerulus']
    PALETTE = torch.tensor([[0, 0, 0], [255, 255, 255]])

    def __init__(self, root: str, split: str = 'train', transform=None, crop_size: int = 6144,
                 samples_per_epoch: int = 6144, crops_per_wsi: int = 10, seed: Optional[int] = None,
                 full_wsi: bool = False, worker_seeding: bool = False) -> None:
        super().__init__()
        assert split in ['train', 'val', 'test']
        self.split = split
        self.transform = transform
        self.n_classes = len(self.CLASSES)
        self.ignore_label = 2550
        self.crop_size = int(crop_size)
        self.samples_per_epoch = int(samples_per_epoch)
        self.crops_per_wsi = int(crops_per_wsi)
        self.full_wsi = bool(full_wsi) or split == 'test'
        self.rng = np.random.default_rng(seed)
        self.worker_seeding = worker_seeding
        self._rng_worker = None
        if not _HAS_OPENSLIDE:
            print("[warn] openslide not importable; falling back to tifffile.memmap.")
        self.pairs = kpis_pairs(root, split)
        self.files_gt = [m for _, m in self.pairs]
        if not self.files_gt:
            raise FileNotFoundError(f"No WSIs found in {root}/{split}/Task2_WSI_level")
        print(f"KPIs: {len(self.files_gt)} {split} WSIs.")

    def __len__(self) -> int:
        if self.split == 'train':
            return self.samples_per_epoch
        if self.full_wsi:
            return len(self.files_gt)
        return len(self.files_gt) * self.crops_per_wsi

    def _get_rng(self):
        if not self.worker_seeding:
            return self.rng
        info = get_worker_info()
        wid = info.id if info is not None else -1
        if self._rng_worker is None or self._rng_worker[0] != wid:
            self._rng_worker = (wid, np.random.default_rng(torch.initial_seed() % 2 ** 32))
        return self._rng_worker[1]

    def _open(self, path: str):
        """(handle, kind, (H, W)), cached per worker: opening a pyramidal TIFF is the dominant per-item cost."""
        cache = getattr(self, '_slide_cache', None)
        if cache is None:
            cache = self._slide_cache = {}
        if path in cache:
            return cache[path]
        if _HAS_OPENSLIDE:
            try:
                slide = openslide.OpenSlide(path)
                W, H = slide.dimensions
                cache[path] = (slide, 'openslide', (H, W))
                return cache[path]
            except Exception:
                pass
        arr = tifffile.memmap(path)
        cache[path] = (arr, 'memmap', tuple(arr.shape[:2]))
        return cache[path]

    @staticmethod
    def _read_crop(handle, kind: str, y: int, x: int, size: int) -> np.ndarray:
        if kind == 'openslide':
            return np.asarray(handle.read_region((x, y), 0, (size, size)))[..., :3]
        H, W = handle.shape[:2]
        ys, xs = max(y, 0), max(x, 0)
        ye, xe = min(y + size, H), min(x + size, W)
        patch = np.asarray(handle[ys:ye, xs:xe])
        if patch.shape[:2] != (size, size):
            pad = [(ys - y, (y + size) - ye), (xs - x, (x + size) - xe)]
            if patch.ndim == 3:
                pad.append((0, 0))
            patch = np.pad(patch, pad, mode='reflect')
        return patch

    @staticmethod
    def _read_full(handle, kind: str, H: int, W: int) -> np.ndarray:
        if kind == 'openslide':
            return np.asarray(handle.read_region((0, 0), 0, (W, H)))[..., :3]
        return np.asarray(handle[:H, :W])

    def _sample_origin(self, H: int, W: int, index: int) -> Tuple[int, int]:
        size = self.crop_size
        if H <= size or W <= size:
            return (H - size) // 2, (W - size) // 2
        if self.split == 'train':
            rng = self._get_rng()
            return int(rng.integers(0, H - size + 1)), int(rng.integers(0, W - size + 1))
        wsi_idx, crop_idx = index // self.crops_per_wsi, index % self.crops_per_wsi
        # NB: Python's str hash is randomised per process (PYTHONHASHSEED), so these val crops change between runs
        local_rng = np.random.default_rng((hash(self.files_gt[wsi_idx]) ^ crop_idx) & 0xFFFFFFFF)
        return int(local_rng.integers(0, H - size + 1)), int(local_rng.integers(0, W - size + 1))

    def _select(self, index: int) -> int:
        if self.split == 'train':
            return int(self._get_rng().integers(0, len(self.files_gt)))
        return index if self.full_wsi else index // self.crops_per_wsi

    def __getitem__(self, index: int):
        img_path, lbl_path = self.pairs[self._select(index)]
        img_h, img_kind, (H, W) = self._open(img_path)
        mask_h, mask_kind, _ = self._open(lbl_path)
        if self.full_wsi:
            y = x = 0
            img_arr = self._read_full(img_h, img_kind, H, W)
            mask_arr = self._read_full(mask_h, mask_kind, H, W)
        else:
            y, x = self._sample_origin(H, W, index)
            img_arr = self._read_crop(img_h, img_kind, y, x, self.crop_size)
            mask_arr = self._read_crop(mask_h, mask_kind, y, x, self.crop_size)
        if img_arr.ndim == 2:
            img_arr = np.repeat(img_arr[..., None], 3, axis=2)
        image = torch.from_numpy(np.ascontiguousarray(img_arr)).permute(2, 0, 1).contiguous()
        if image.shape[0] != 3:
            image = image.repeat(3, 1, 1) if image.shape[0] == 1 else image[:3]
        if mask_arr.ndim == 3:
            mask_arr = mask_arr[..., 0]
        label = torch.from_numpy(np.ascontiguousarray(mask_arr)).unsqueeze(0)
        if label.max() == 255:
            label = label // 255
        return finish_sample(self, {'img': image, 'mask': label}, f"{lbl_path}@y{y}x{x}")
