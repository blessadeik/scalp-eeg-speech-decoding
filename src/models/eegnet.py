"""
EEGNet (Lawhern et al., 2018) — compact CNN for EEG classification.

Reference:
  Lawhern VJ et al. (2018). EEGNet: a compact convolutional neural network
  for EEG-based brain–computer interfaces. J. Neural Eng. 15(5).

Architecture:
  Block 1 : Temporal conv (F1 filters, kernel=(1, kernLength))
             BatchNorm
             Depthwise spatial conv (D*F1 filters, kernel=(C, 1))
             BatchNorm → ELU → AvgPool(1,4) → Dropout
  Block 2 : Depthwise-separable conv (F2=D*F1 filters, kernel=(1,16))
             BatchNorm → ELU → AvgPool(1,8) → Dropout
  Head    : Flatten → Linear(n_classes)

Input shape: (batch, 1, C, T)
  C = EEG channels, T = time points

R1b ablation flags (2026-08-11)
-------------------------------
`temporal_conv`, `use_bn1`, `activation`, `pool` exist for the R1b
failure-localization diagnostics and change ONE named component each. Their
defaults reproduce the original architecture exactly — parameter count and
state-dict keys are pinned by tests/test_eegnet_variants.py — so every run
logged before they existed keeps its meaning. `temporal_conv=False` replaces
conv1 with a non-learnable repeat of the input across the F1 planes, keeping
every downstream shape unchanged.
"""

import math
import torch
import torch.nn as nn


class _RepeatPlanes(nn.Module):
    """(B, 1, C, T) -> (B, F1, C, T) by repetition. No parameters.

    The identity passthrough for the temporal-conv ablation: downstream
    layers see the same tensor geometry as with conv1 present.
    """

    def __init__(self, f1: int):
        super().__init__()
        self.f1 = f1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.expand(-1, self.f1, -1, -1)

    def extra_repr(self) -> str:
        return f"f1={self.f1}"


class EEGNet(nn.Module):
    def __init__(
        self,
        n_classes: int,
        n_channels: int,
        n_times: int,
        F1: int = 8,
        D: int = 2,
        kern_length: int = 64,   # temporal kernel; set to sfreq//2 for 0.5-s window
        dropout: float = 0.5,
        temporal_conv: bool = True,   # R1b: False = identity passthrough
        use_bn1: bool = True,         # R1b: False = no BatchNorm after conv1
        activation: str = "elu",      # R1b: "elu" | "relu" | "identity"
        pool: str = "avg",            # R1b: "avg" | "max"
        dense_spatial: bool = False,  # R1b 3g: True = spatial conv groups=1
    ):
        super().__init__()
        F2 = F1 * D
        acts = {"elu": nn.ELU, "relu": nn.ReLU, "identity": nn.Identity}
        pools = {"avg": nn.AvgPool2d, "max": nn.MaxPool2d}
        if activation not in acts:
            raise ValueError(f"activation must be one of {sorted(acts)}")
        if pool not in pools:
            raise ValueError(f"pool must be one of {sorted(pools)}")
        Act, Pool = acts[activation], pools[pool]

        # ── Block 1 ──────────────────────────────────────────────────────────
        # Temporal convolution
        self.conv1 = nn.Conv2d(
            1, F1, kernel_size=(1, kern_length),
            padding=(0, kern_length // 2), bias=False,
        ) if temporal_conv else _RepeatPlanes(F1)
        self.bn1 = nn.BatchNorm2d(F1) if use_bn1 else nn.Identity()

        # Depthwise spatial convolution (learns one filter per temporal filter).
        # dense_spatial=True (R1b 3g) sets groups=1: each spatial filter may
        # mix across ALL temporal filters' outputs, as ShallowConvNet's does.
        self.conv2 = nn.Conv2d(
            F1, F1 * D, kernel_size=(n_channels, 1),
            groups=1 if dense_spatial else F1, bias=False,
        )
        self.bn2 = nn.BatchNorm2d(F1 * D)
        self.act1 = Act()
        self.pool1 = Pool(kernel_size=(1, 4))
        self.drop1 = nn.Dropout(dropout)

        # ── Block 2 ──────────────────────────────────────────────────────────
        # Depthwise-separable convolution
        self.conv3 = nn.Conv2d(
            F2, F2, kernel_size=(1, 16),
            padding=(0, 8), groups=F2, bias=False,
        )
        self.conv4 = nn.Conv2d(F2, F2, kernel_size=(1, 1), bias=False)
        self.bn3 = nn.BatchNorm2d(F2)
        self.act2 = Act()
        self.pool2 = Pool(kernel_size=(1, 8))
        self.drop2 = nn.Dropout(dropout)

        # ── Head ─────────────────────────────────────────────────────────────
        flatten = self._get_flatten_size(n_channels, n_times, F1, D, kern_length)
        self.classifier = nn.Linear(flatten, n_classes)

    def _get_flatten_size(self, n_channels, n_times, F1, D, kern_length):
        """Compute flatten dimension via a dry-run forward pass."""
        with torch.no_grad():
            x = torch.zeros(1, 1, n_channels, n_times)
            x = self.pool1(self.act1(self.bn2(self.conv2(self.bn1(self.conv1(x))))))
            x = self.pool2(self.act2(self.bn3(self.conv4(self.conv3(x)))))
            return x.numel()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, 1, C, T)
        x = self.bn1(self.conv1(x))
        x = self.drop1(self.pool1(self.act1(self.bn2(self.conv2(x)))))
        x = self.drop2(self.pool2(self.act2(self.bn3(self.conv4(self.conv3(x))))))
        x = x.flatten(1)
        return self.classifier(x)
