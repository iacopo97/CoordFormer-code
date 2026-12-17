"""Data transforms (structure adapted from https://github.com/InSAI-Lab/DELIVER, Apache-2.0).

A sample is a dict: 'img' (3, H, W) uint8, 'mask' (1, H, W). The training pipeline adds
  'img_dino'    (3, 2048, 2048)  the global view for the encoder (resize of the full image, no crop)
  'coords'      (N, 2) int       uniformly random (y, x) pixel coordinates over the full image
  'coords_norm' (N, 2) float     coords / (H-1, W-1)
  'patches'     (3, N*P, P)      the P x P full-resolution patch whose TOP-LEFT corner is each coordinate
                                 (zero padding beyond the right/bottom border)

The paper pipeline is identical for MaSS13K, DIS5K and KPIs except the normalisation: MaSS13K/DIS5K use the ImageNet
mean/std, KPIs only divides by 255.
"""
import random
from typing import Optional, Sequence

import torch
import torchvision.transforms.functional as TF

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
GLOBAL_VIEW = 2048     # encoder input size (2048 x 2048 -> 128 x 128 DINOv3 tokens)


class Compose:
    def __init__(self, transforms: list) -> None:
        self.transforms = transforms

    def __call__(self, sample: dict) -> dict:
        img, mask = sample['img'], sample['mask']
        assert img.shape[1:] == mask.shape[-2:], f"image {tuple(img.shape)} / mask {tuple(mask.shape)} size mismatch"
        for t in self.transforms:
            sample = t(sample)
        return sample


class RandomColorJitter:
    """With probability p: brightness, contrast and saturation factors each uniform in [0.5, 1.5] (on 'img' only)."""

    def __init__(self, p: float = 0.5) -> None:
        self.p = p

    def __call__(self, sample: dict) -> dict:
        if random.random() < self.p:
            sample['img'] = TF.adjust_brightness(sample['img'], random.uniform(0.5, 1.5))
            sample['img'] = TF.adjust_contrast(sample['img'], random.uniform(0.5, 1.5))
            sample['img'] = TF.adjust_saturation(sample['img'], random.uniform(0.5, 1.5))
        return sample


class RandomHorizontalFlip:
    def __init__(self, p: float = 0.5) -> None:
        self.p = p

    def __call__(self, sample: dict) -> dict:
        if random.random() < self.p:
            for k, v in sample.items():
                sample[k] = TF.hflip(v)
        return sample


class GlobalView:
    """'img_dino' = the whole image resized to size x size (bilinear, no crop)."""

    def __init__(self, size: int = GLOBAL_VIEW) -> None:
        self.size = size

    def __call__(self, sample: dict) -> dict:
        sample['img_dino'] = TF.resize(sample['img'].clone(), (self.size, self.size), TF.InterpolationMode.BILINEAR)
        return sample


class SampleQueries:
    """Draw num_coords uniformly random pixel coordinates and their P x P patches (was ExtractCoordPatchExt)."""

    def __init__(self, num_coords: int = 16384, patch_size: int = 8) -> None:
        self.num_coords = num_coords
        self.patch_size = patch_size

    def __call__(self, sample: dict) -> dict:
        H, W = sample['img'].shape[1:]
        xs = torch.randint(0, W, size=(self.num_coords,))
        ys = torch.randint(0, H, size=(self.num_coords,))
        sample['patches'] = self._extract_patches(sample['img'].clone(), ys, xs)
        sample['coords'] = torch.stack([ys, xs], dim=1)
        sample['coords_norm'] = torch.stack([ys / (H - 1), xs / (W - 1)], dim=1)
        return sample

    def _extract_patches(self, img: torch.Tensor, ys: torch.Tensor, xs: torch.Tensor) -> torch.Tensor:
        C, H, W = img.shape
        P = self.patch_size
        padded = torch.zeros(C, H + P, W + P, dtype=img.dtype, device=img.device)
        padded[:, :H, :W] = img
        y_idx = ys[:, None, None] + torch.arange(P)[None, :, None]
        x_idx = xs[:, None, None] + torch.arange(P)[None, None, :]
        patches = padded[:, y_idx, x_idx]                      # (C, N, P, P)
        return patches.view(C, self.num_coords * P, P)


class Normalize:
    """uint8 -> float / 255, then (x - mean) / std if mean/std are given. 'mask' is left untouched; coordinates are
    cast to float. Applies to 'img', 'img_dino' and 'patches'."""

    def __init__(self, mean: Optional[Sequence[float]] = IMAGENET_MEAN, std: Optional[Sequence[float]] = IMAGENET_STD):
        self.mean = mean
        self.std = std

    def __call__(self, sample: dict) -> dict:
        for k in list(sample.keys()):
            if k == 'mask':
                continue
            if k in ('coords', 'coords_norm'):
                sample[k] = sample[k].float()
                continue
            sample[k] = sample[k].float() / 255
            if self.mean is not None and k in ('img', 'img_dino', 'patches'):
                sample[k] = TF.normalize(sample[k], self.mean, self.std)
        return sample


def get_train_transform(num_coords: int = 16384, patch_size: int = 8, imagenet_norm: bool = True) -> Compose:
    norm = Normalize() if imagenet_norm else Normalize(None, None)
    return Compose([
        RandomColorJitter(p=0.2),
        RandomHorizontalFlip(p=0.5),
        GlobalView(GLOBAL_VIEW),
        SampleQueries(num_coords=num_coords, patch_size=patch_size),
        norm,
    ])


def get_val_transform(imagenet_norm: bool = True) -> Compose:
    return Compose([Normalize() if imagenet_norm else Normalize(None, None)])
