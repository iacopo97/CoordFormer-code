"""MaSS13K (Xie et al., CVPR 2025): 7-class matting-level semantic segmentation, ~12 Mpx images.

root/{train,val,test}/*.jpg  and  root/annotations/{train,val,test}/*.png   (11348 / 500 / 1500 images)
"""
import glob
import os
from typing import Tuple

import torch
from torch import Tensor
from torch.utils.data import Dataset
from torchvision import io


class MaSS13K(Dataset):
    CLASSES = ['background', 'person', 'building', 'tree', 'ground', 'sky', 'water']
    PALETTE = torch.tensor([[235, 116, 54], [255, 0, 0], [64, 34, 64], [0, 255, 0], [93, 64, 0], [0, 0, 255],
                            [0, 255, 255]])

    def __init__(self, root: str, split: str = 'train', transform=None) -> None:
        super().__init__()
        assert split in ['train', 'val', 'test']
        self.root = root
        self.split = split
        self.transform = transform
        self.n_classes = len(self.CLASSES)
        self.ignore_label = 255
        self.files = sorted(glob.glob(os.path.join(root, split, '*.jpg')))
        if not self.files:
            raise FileNotFoundError(f"No images found in {os.path.join(root, split)}")
        print(f"MaSS13K: {len(self.files)} {split} images.")

    def __len__(self) -> int:
        return len(self.files)

    def label_path(self, img_path: str) -> str:
        stem = os.path.splitext(os.path.basename(img_path))[0]
        return os.path.join(self.root, 'annotations', self.split, stem + '.png')

    def __getitem__(self, index: int):
        img_path = self.files[index]
        image = io.read_image(img_path)
        label = io.read_image(self.label_path(img_path))
        if image.shape[0] != 3:
            image = image.repeat(3, 1, 1)
        return finish_sample(self, {'img': image, 'mask': label}, img_path)


def finish_sample(ds, sample: dict, name: str):
    """Shared tail of __getitem__ (MaSS13K / DIS5K / KPIs).

    train: ([global_view], labels at the sampled coords (N,), name, coords_norm (N, 2), patches (3, N*P, P))
    eval : ([image (3, H, W)], label (H, W), name)
    """
    if ds.transform:
        sample = ds.transform(sample)
    label = sample.pop('mask')
    if ds.split == 'train':
        coords = sample['coords'].int().contiguous()
        indexed_label = label[:, coords[:, 0], coords[:, 1]]
        return [sample['img_dino']], indexed_label.squeeze().long(), name, sample['coords_norm'], sample['patches']
    return [sample['img']], label.squeeze().long(), name
