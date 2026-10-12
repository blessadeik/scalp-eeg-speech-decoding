"""
ShallowConvNet (Schirrmeister et al., 2017) — the band-power readout EEGNet lacks.

Reference:
  Schirrmeister RT, Springenberg JT, Fiederer LDJ, Glasstetter M, Eggensperger K,
  Tangermann M, Hutter F, Burgard W, Ball T (2017). Deep learning with
  convolutional neural networks for EEG decoding and visualization.
  Hum Brain Mapp 38:5391-5420. doi:10.1002/hbm.23730

WHY THIS MODULE EXISTS
----------------------
The S2-SYN synthetic-injection sweep found EEGNet at chance on an injected
8-30 Hz desynchronization at every effect size tested, up to k=0.8 (4.3 uV peak,
an 80% desynchronization), while a logistic regression on log band power over the
identical arrays reached 0.9807 within-subject. result_logs/synthetic_floor.md
attributed that to EEGNet's readout: ELU -> AvgPool is a near-linear operator
followed by a linear one, and the mean of a zero-mean oscillation is ~0 whatever
its amplitude, so amplitude information has to survive on the ELU's weak
compressive curvature alone.

That was an argument, not a measurement. This model is the measurement. It is
architecturally the same shape as EEGNet — temporal conv, spatial conv, pool,
linear — and differs in exactly the disputed component:

    EEGNet            ... -> BatchNorm -> ELU    -> AvgPool -> ... -> Linear
    ShallowConvNet    ... -> BatchNorm -> SQUARE -> AvgPool -> LOG  -> Linear

square -> mean-pool -> log IS a band-power estimate: the mean of the square of a
band-limited signal is its power, and the log makes multiplicative amplitude
differences additive, which is what a linear classifier can read. If this model
detects what EEGNet cannot on the same injected arrays, the ELU/AvgPool account
is demonstrated rather than asserted.

PARAMETER BUDGET
----------------
The canonical configuration is 40 temporal x 40 spatial filters. With this
dataset's 128 channels the dense spatial convolution alone is 40*40*128 = 204,800
weights — 54x EEGNet's whole parameter count, so any difference in outcome would
be confounded with capacity. `n_filters_time` therefore defaults to 7, which
holds the total under 2x EEGNet at C=128, T=321 while leaving the architecture
faithful. The filter count is a knob; the square/log readout under test is not.

`spatial_groups` additionally allows the depthwise spatial convolution EEGNet
uses (groups=n_filters_time), which makes the two models differ ONLY in the
nonlinearity/pooling readout. That is the tighter control, kept available for a
follow-up if the param-matched dense version is inconclusive.

Input shape: (batch, 1, C, T) — identical to EEGNet, so scripts/train.py's
loader and normalization path are unchanged.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class Square(nn.Module):
    """x -> x**2. The rectifying nonlinearity EEGNet's ELU is not."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * x


class SafeLog(nn.Module):
    """
    x -> log(max(x, eps)).

    Clamping rather than log1p because the input is a mean of squares and is
    therefore non-negative by construction; the floor exists only to keep the
    gradient finite when a pooled window is numerically zero, which happens on
    an all-zero padded channel and nowhere else.
    """

    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.log(torch.clamp(x, min=self.eps))

    def extra_repr(self) -> str:
        return f"eps={self.eps}"


class ShallowConvNet(nn.Module):
    def __init__(
        self,
        n_classes: int,
        n_channels: int,
        n_times: int,
        n_filters_time: int = 7,
        n_filters_spat: int | None = None,
        kern_time: int = 25,       # ~0.2 s at 128 Hz (Schirrmeister used 25 @ 250 Hz)
        pool_size: int = 75,       # mean-pool window: the "mean" of square->mean->log
        pool_stride: int = 15,
        dropout: float = 0.5,
        spatial_groups: int = 1,   # set to n_filters_time for a depthwise spatial conv
        log_eps: float = 1e-6,
    ):
        super().__init__()
        n_filters_spat = n_filters_spat or n_filters_time
        if n_filters_spat % spatial_groups or n_filters_time % spatial_groups:
            raise ValueError(
                f"spatial_groups={spatial_groups} must divide both "
                f"n_filters_time={n_filters_time} and n_filters_spat={n_filters_spat}")

        self.conv_time = nn.Conv2d(1, n_filters_time, (1, kern_time), bias=False)
        self.conv_spat = nn.Conv2d(n_filters_time, n_filters_spat,
                                   (n_channels, 1), bias=False,
                                   groups=spatial_groups)
        self.bn = nn.BatchNorm2d(n_filters_spat)

        # The three layers this model exists to test. Named attributes, not an
        # inlined lambda, so tests/test_shallow.py can assert they are present
        # and in this order.
        self.square = Square()
        self.pool = nn.AvgPool2d((1, pool_size), stride=(1, pool_stride))
        self.log = SafeLog(log_eps)

        self.drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(
            self._flatten_size(n_channels, n_times), n_classes)

    def _flatten_size(self, n_channels: int, n_times: int) -> int:
        with torch.no_grad():
            x = torch.zeros(1, 1, n_channels, n_times)
            return self._features(x, training_bn=False).numel()

    def _features(self, x: torch.Tensor, training_bn: bool = True) -> torch.Tensor:
        x = self.conv_spat(self.conv_time(x))
        # A single dry-run sample cannot produce batch statistics; the dry run
        # only needs the shape, so run BatchNorm in eval mode for it.
        if training_bn:
            x = self.bn(x)
        return self.log(self.pool(self.square(x)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, 1, C, T)
        x = self.drop(self._features(x))
        return self.classifier(x.flatten(1))
