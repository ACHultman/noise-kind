"""The classifier: a small depthwise-separable CNN over a 64 x 96 log-mel window."""

from __future__ import annotations

import torch
from torch import nn

from . import frontend as F
from .taxonomy import CATEGORIES


class Separable(nn.Module):
    """3x3 depthwise, 1x1 pointwise, each with batch norm and ReLU. Residual when shapes allow."""

    def __init__(self, c_in: int, c_out: int, stride: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(c_in, c_in, 3, stride, 1, groups=c_in, bias=False),
            nn.BatchNorm2d(c_in),
            nn.ReLU(inplace=True),
            nn.Conv2d(c_in, c_out, 1, bias=False),
            nn.BatchNorm2d(c_out),
        )
        self.residual = stride == 1 and c_in == c_out
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.body(x)
        return self.act(x + y if self.residual else y)


# (channels, stride) after the stem
LAYOUT = [(64, 1), (64, 2), (128, 1), (128, 2), (192, 1), (256, 2), (256, 1)]


class NoiseKindNet(nn.Module):
    """Input (N, 1, N_MELS, FRAMES) log-mel from the front end. Output (N, classes) logits."""

    def __init__(self, width: float = 1.0, classes: int = len(CATEGORIES), dropout: float = 0.2):
        super().__init__()

        def ch(c: int) -> int:
            return max(8, round(c * width / 8) * 8)

        # Input standardisation, set from the training set and exported with the model.
        self.register_buffer("mean", torch.zeros(()))
        self.register_buffer("std", torch.ones(()))
        self.stem = nn.Sequential(nn.Conv2d(1, ch(32), 3, 2, 1, bias=False), nn.BatchNorm2d(ch(32)), nn.ReLU(inplace=True))
        blocks = []
        c_in = ch(32)
        for c, s in LAYOUT:
            blocks.append(Separable(c_in, ch(c), s))
            c_in = ch(c)
        self.blocks = nn.Sequential(*blocks)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(c_in, classes)

        self.embedding = c_in

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """The pooled embedding before the classifier, after dropout."""
        x = (x - self.mean) / self.std
        x = self.blocks(self.stem(x))
        return self.dropout(nn.functional.adaptive_avg_pool2d(x, 1).flatten(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def example_input(batch: int = 1) -> torch.Tensor:
    return torch.zeros(batch, 1, F.N_MELS, F.FRAMES)


def fold_batch_norm(model: NoiseKindNet) -> NoiseKindNet:
    """A copy with every batch norm folded into the convolution before it. Same function, fewer nodes."""
    import copy

    from torch.nn.utils.fusion import fuse_conv_bn_eval

    m = copy.deepcopy(model).eval().cpu()
    m.stem = nn.Sequential(fuse_conv_bn_eval(m.stem[0], m.stem[1]), m.stem[2])
    for block in m.blocks:
        b = block.body
        block.body = nn.Sequential(fuse_conv_bn_eval(b[0], b[1]), b[2], fuse_conv_bn_eval(b[3], b[4]))
    return m
