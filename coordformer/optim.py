"""AdamW (no weight decay on 1-D parameters) + linear warm-up / poly decay, per iteration.

Adapted from https://github.com/sithu31296/semantic-segmentation (MIT).
"""
from torch import nn
from torch.optim import AdamW, SGD
from torch.optim.lr_scheduler import _LRScheduler


def get_optimizer(model: nn.Module, name: str, lr: float, weight_decay: float = 0.01):
    wd_params, nwd_params = [], []
    for p in model.parameters():
        if p.requires_grad:
            (nwd_params if p.dim() == 1 else wd_params).append(p)
    params = [{"params": wd_params}, {"params": nwd_params, "weight_decay": 0}]
    if name == 'adamw':
        return AdamW(params, lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=weight_decay)
    return SGD(params, lr, momentum=0.9, weight_decay=weight_decay)


class WarmupPolyLR(_LRScheduler):
    """lr = base * (warmup_ratio + (1 - warmup_ratio) * it / warmup_iter)            for it < warmup_iter
       lr = base * (1 - (it - warmup_iter) / (max_iter - warmup_iter)) ** power      afterwards"""

    def __init__(self, optimizer, power, max_iter, warmup_iter=500, warmup_ratio=5e-4, last_epoch=-1) -> None:
        self.power = power
        self.max_iter = max_iter
        self.warmup_iter = warmup_iter
        self.warmup_ratio = warmup_ratio
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        if self.last_epoch < self.warmup_iter:
            ratio = self.warmup_ratio + (1. - self.warmup_ratio) * self.last_epoch / self.warmup_iter
        else:
            alpha = (self.last_epoch - self.warmup_iter) / (self.max_iter - self.warmup_iter)
            ratio = (1 - alpha) ** self.power
        return [ratio * lr for lr in self.base_lrs]


def get_scheduler(name: str, optimizer, max_iter: int, power: float, warmup_iter: int, warmup_ratio: float):
    assert name == 'warmuppolylr', f"only 'warmuppolylr' is used by CoordFormer, got {name!r}"
    return WarmupPolyLR(optimizer, power, max_iter, warmup_iter, warmup_ratio)
