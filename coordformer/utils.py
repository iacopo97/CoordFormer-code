"""DDP / logging / misc helpers (partly adapted from https://github.com/sithu31296/semantic-segmentation, MIT, and
https://github.com/InSAI-Lab/DELIVER, Apache-2.0)."""
import datetime
import logging
import os
import random

import numpy as np
import torch
from torch import distributed as dist
from torch.backends import cudnn
from torch.utils.data import Sampler


def fix_seeds(seed: int = 3407) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def setup_cudnn() -> None:
    cudnn.benchmark = True
    cudnn.deterministic = False


def setup_ddp() -> int:
    """Initialise NCCL from torchrun (RANK/WORLD_SIZE/LOCAL_RANK) or SLURM; returns the local GPU index."""
    if 'SLURM_PROCID' in os.environ and 'RANK' not in os.environ:
        world_size = int(os.environ['WORLD_SIZE'])
        rank = int(os.environ['SLURM_PROCID'])
        gpus_per_node = int(os.environ['SLURM_GPUS_ON_NODE'])
        gpu = rank - gpus_per_node * (rank // gpus_per_node)
        torch.cuda.set_device(gpu)
        dist.init_process_group(backend='nccl', world_size=world_size, rank=rank,
                                timeout=datetime.timedelta(seconds=7200))
    elif 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ['RANK'])
        world_size = int(os.environ['WORLD_SIZE'])
        gpu = int(os.environ['LOCAL_RANK'])
        torch.cuda.set_device(gpu)
        dist.init_process_group('nccl', init_method='env://', world_size=world_size, rank=rank,
                                timeout=datetime.timedelta(seconds=7200))
        dist.barrier()
    else:
        gpu = 0
        torch.cuda.set_device(gpu)
    return gpu


def cleanup_ddp() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()


def get_rank() -> int:
    return dist.get_rank() if dist.is_initialized() else 0


def get_world_size() -> int:
    return dist.get_world_size() if dist.is_initialized() else 1


def is_main() -> bool:
    return get_rank() == 0


class ShardSampler(Sampler):
    """Evaluation sampler: rank r gets indices r, r+W, r+2W, ... with no padding, so every image is scored exactly
    once whatever the number of GPUs (DistributedSampler pads with repeated images)."""

    def __init__(self, dataset, rank: int = None, world_size: int = None):
        self.n = len(dataset)
        self.rank = get_rank() if rank is None else rank
        self.world_size = get_world_size() if world_size is None else world_size

    def __iter__(self):
        return iter(range(self.rank, self.n, self.world_size))

    def __len__(self):
        return len(range(self.rank, self.n, self.world_size))


def get_logger(log_file=None) -> logging.Logger:
    formatter = logging.Formatter('%(asctime)s - %(levelname)s: - %(message)s', datefmt='%Y%m%d %H:%M:%S')
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    del logger.handlers[:]
    if log_file:
        fh = logging.FileHandler(log_file, mode='a')
        fh.setFormatter(formatter)
        logger.addHandler(fh)
    sh = logging.StreamHandler()
    sh.setFormatter(formatter)
    logger.addHandler(sh)
    return logger


def load_config(path: str) -> dict:
    import yaml
    with open(path) as f:
        return yaml.safe_load(f)


def disable_transparent_hugepages() -> None:
    """Opt this process (and its DataLoader workers) out of transparent hugepages: on a busy host with fragmented memory,
    large numpy/cv2 allocations (metrics, data loading) otherwise stall in hugepage compaction. No numerical effect."""
    try:
        import ctypes
        ctypes.CDLL('libc.so.6').prctl(41, 1, 0, 0, 0)     # PR_SET_THP_DISABLE
    except Exception:
        pass
    os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')


class FirstN(torch.utils.data.Dataset):
    """The first n items of a dataset (quick checks); other attributes (CLASSES, n_classes, ...) are forwarded."""

    def __init__(self, dataset, n: int):
        self.dataset, self.n = dataset, min(n, len(dataset))

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return self.dataset[i]

    def __getattr__(self, name):
        if name in ('dataset', 'n'):
            raise AttributeError(name)
        return getattr(self.dataset, name)
