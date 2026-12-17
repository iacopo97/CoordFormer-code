import os

from ..transforms import get_train_transform, get_val_transform
from .dis5k import DIS5K
from .kpis import KPIs, kpis_pairs
from .mass13k import MaSS13K

DATASETS = {'MaSS13K': MaSS13K, 'DIS5K': DIS5K, 'KPIs': KPIs}
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
IMAGENET_NORM = {'MaSS13K': True, 'DIS5K': True, 'KPIs': False}   # KPIs: /255 only, no mean/std


def build_dataset(cfg: dict, split: str, **kwargs):
    """DATASET.NAME in {MaSS13K, DIS5K, KPIs}; the transform follows the split (train: query sampling)."""
    name = cfg['DATASET']['NAME']
    norm = IMAGENET_NORM[name]
    if split == 'train':
        transform = get_train_transform(cfg['MODEL']['N_QUERY'], cfg['MODEL']['PATCH_SIZE'], norm)
    else:
        transform = get_val_transform(norm)
    root = cfg['DATASET']['ROOT']
    if not os.path.isabs(root):      # relative to the repository root (data/ holds links to the datasets)
        root = os.path.join(REPO_ROOT, root)
    return DATASETS[name](root, split, transform, **kwargs)


__all__ = ['MaSS13K', 'DIS5K', 'KPIs', 'kpis_pairs', 'DATASETS', 'IMAGENET_NORM', 'build_dataset']
