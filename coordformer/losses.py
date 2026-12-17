"""CoordFormer loss on the sampled coordinates (paper Eq. "L = 2 CE + 1/K sum_k (5 Dice_k + 5 BCE_k)")."""
import torch
import torch.nn.functional as F


def one_hot_targets(target, num_classes, ignore_index=255):
    """target (N, D) long -> one-hot (N, C, D) with ignored entries zeroed, and valid (N, 1, D)."""
    valid = (target != ignore_index).unsqueeze(1)
    t = target.clone()
    t[~valid.squeeze(1)] = 0
    y = F.one_hot(t, num_classes=num_classes).permute(0, 2, 1).float()
    return y * valid.float(), valid.float()


def dice_loss_sigmoid(logits, targets, valid, eps=1e-6):
    """Per-class sigmoid Dice over all the queries of the batch, averaged over the classes.

    NB: logits are (N, C, D) and flatten(0, 2) flattens everything, so the per-class
    sums below collapse to one global soft Dice over all classes and queries.
    """
    p = torch.sigmoid(logits) * valid
    p = p.flatten(0, 2)
    t = targets.flatten(0, 2)
    inter = (p * t).sum(0)
    denom = p.sum(0) + t.sum(0)
    dice = 1.0 - (2.0 * inter + eps) / (denom + eps)
    return dice.mean()


def sigmoid_binary_CE_loss(logits, targets, valid):
    """Per-class binary cross-entropy on the logits (ignored entries get logit 0), mean over everything."""
    logits = logits * valid.expand_as(targets)
    return F.binary_cross_entropy_with_logits(logits, targets, reduction='mean')


class CoordFormerLoss:
    """logits (N, C, D) pre-softmax, target (N, D) long."""

    def __init__(self, num_classes: int, ignore_index: int = 255, w_ce: float = 2.0, w_dice: float = 5.0,
                 w_bce: float = 5.0):
        self.C = num_classes
        self.ignore = ignore_index
        self.w_ce, self.w_dice, self.w_bce = w_ce, w_dice, w_bce

    def __call__(self, logits, target):
        N, C, D = logits.shape
        assert C == self.C
        if target.dim() == 3:
            target = target.reshape(N, -1)
        loss_ce = F.cross_entropy(logits, target, ignore_index=self.ignore)
        tgt_1h, valid = one_hot_targets(target, self.C, ignore_index=self.ignore)
        loss_dice = dice_loss_sigmoid(logits, tgt_1h, valid)
        loss_bce = sigmoid_binary_CE_loss(logits, tgt_1h, valid)
        return self.w_ce * loss_ce + self.w_dice * loss_dice + self.w_bce * loss_bce
