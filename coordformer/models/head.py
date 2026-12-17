"""Segmentation head (SH): BatchNorm over the query embeddings + linear classifier.

The BatchNorm is a SyncBatchNorm, as in training (statistics are
synchronised across the DDP ranks); in eval mode it uses the running statistics and needs no process group.
"""
from torch import Tensor, nn


class BNHead(nn.Module):
    def __init__(self, channels: int, num_classes: int) -> None:
        super().__init__()
        self.channels = channels
        self.in_channels = channels
        self.out_channels = num_classes
        self.lin_seg = nn.Linear(channels, num_classes)
        self.bn = nn.SyncBatchNorm(channels)

    def forward(self, inputs: list) -> Tensor:
        """inputs: [(B, C, N)] -> (B, N, num_classes)"""
        feats = self.bn(inputs[0])
        return self.lin_seg(feats.permute(0, 2, 1))
