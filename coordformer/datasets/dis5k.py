"""DIS5K (Qin et al., ECCV 2022): binary dichotomous image segmentation.

root/DIS-TR, root/DIS-VD, root/DIS-TE{1,2,3,4}, each with im/*.jpg and gt/*.png   (3000 / 470 / 4 x 500 images)
split 'train' -> DIS-TR, 'val' -> DIS-VD, 'test' -> DIS-TE1..4 together (as in the paper's DIS-TE (1-4) column),
'TE1'..'TE4' -> one test subset.
"""
import glob
import os

import torch
from torch.utils.data import Dataset
from torchvision import io

from .mass13k import finish_sample


class DIS5K(Dataset):
    CLASSES = ['background', 'foreground']
    PALETTE = torch.tensor([[0, 0, 0], [255, 255, 255]])
    SPLITS = {'train': 'DIS-TR', 'val': 'DIS-VD', 'test': 'DIS-TE*', 'TE1': 'DIS-TE1', 'TE2': 'DIS-TE2',
              'TE3': 'DIS-TE3', 'TE4': 'DIS-TE4'}

    def __init__(self, root: str, split: str = 'train', transform=None) -> None:
        super().__init__()
        assert split in self.SPLITS
        self.split = split
        self.transform = transform
        self.n_classes = len(self.CLASSES)
        self.ignore_label = 2550           # no ignore pixels in DIS5K
        # sorted for a fixed order (the metrics are order independent)
        self.files_gt = sorted(glob.glob(os.path.join(root, self.SPLITS[split], 'gt', '*.png')))
        if not self.files_gt:
            raise FileNotFoundError(f"No masks found in {os.path.join(root, self.SPLITS[split], 'gt')}")
        print(f"DIS5K: {len(self.files_gt)} {split} images.")

    def __len__(self) -> int:
        return len(self.files_gt)

    def __getitem__(self, index: int):
        lbl_path = self.files_gt[index]
        img_path = lbl_path.replace('/gt/', '/im/').replace('.png', '.jpg')
        image = io.read_image(img_path)
        label = io.read_image(lbl_path)
        if label.max() == 255:
            label = label // 255
        if image.shape[0] != 3:
            image = image.repeat(3, 1, 1) if image.shape[0] == 1 else image[:3]
        return finish_sample(self, {'img': image, 'mask': label}, lbl_path)
