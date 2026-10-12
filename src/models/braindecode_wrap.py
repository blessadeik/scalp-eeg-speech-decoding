"""
Two modern architectures, wrapped so this project's trainer can run them.

WHY THEY ARE HERE
-----------------
Section 5.4 of the manuscript could previously only say that no contemporary
architecture had been tried. That is a weak thing to write in a paper whose
whole claim is that a null is well-founded: a reader is entitled to ask whether
a better model would have found what band power and EEGNet did not.

    ShallowFBCSPNet   Schirrmeister et al. 2017, Hum Brain Mapp 38:5391-5420
    EEGConformer      Song et al. 2023, IEEE TNSRE 31:710-719

ShallowFBCSPNet is the one with a mechanistic reason to be here rather than a
reputational one. Its square, mean-pool, log sequence is an explicit band-power
readout, which is precisely the operation EEGNet's ELU and average-pool lack,
and the reason EEGNet cannot see an injected amplitude modulation within subject
(section 4.5). Our own `src/models/shallow.py` implements the same idea, and
running both is a check that the finding is about the architecture rather than
about our implementation of it.

EEGConformer is a convolutional front end followed by self-attention, and is
the strongest recent published result on BCIC2020-3, which is one of the three
corpora here.

A PREDICTION, RECORDED BEFORE THE RUN
--------------------------------------
Both should do WORSE within subject than band power and better under LOSO, and
the gap should be large. Section 4.8 establishes that on injected data the
LOSO-minus-within-subject difference orders exactly by parameter count: band
power at 512 parameters gives -0.159, ShallowConvNet at 6,885 gives +0.278,
EEGNet at 17,188 gives +0.404. These two models carry 208,324 and 488,132
parameters on the ds003626 shape, against about 179 training rows per
within-subject fold: roughly 1,164 and 2,727 parameters per row.

If they nonetheless decode within subject, the trial-count elimination in
section 4.8 is wrong and the paper needs rewriting. If they do not, they extend
it to two architectures neither of us wrote.

SHAPE
-----
This project's trainer feeds `(N, 1, C, T)`, the convention EEGNet uses.
Braindecode expects `(N, C, T)`. The wrapper squeezes that axis rather than
changing the trainer, so every other model keeps its exact input pipeline and
the comparison stays controlled.
"""
from __future__ import annotations

import torch
import torch.nn as nn

__all__ = ["BraindecodeWrapper", "build_braindecode", "BRAINDECODE_MODELS"]

BRAINDECODE_MODELS = ("shallowfbcsp", "conformer")


class BraindecodeWrapper(nn.Module):
    """Adapts `(N, 1, C, T)` to a braindecode model's `(N, C, T)`.

    Raises on an unexpected channel axis rather than reshaping to fit. A silent
    transpose would train a model on the transpose of the data and still return
    a number.
    """

    def __init__(self, net: nn.Module, n_channels: int, n_times: int):
        super().__init__()
        self.net = net
        self.n_channels = int(n_channels)
        self.n_times = int(n_times)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4:
            if x.shape[1] != 1:
                raise ValueError(
                    f"expected a singleton second axis, got {tuple(x.shape)}")
            x = x[:, 0]
        if x.shape[-2] != self.n_channels or x.shape[-1] != self.n_times:
            raise ValueError(
                f"expected (N, {self.n_channels}, {self.n_times}), got "
                f"{tuple(x.shape)}; refusing to reshape into agreement")
        return self.net(x)


def build_braindecode(name: str, n_classes: int, n_channels: int,
                      n_times: int, dropout: float = 0.5) -> nn.Module:
    """One wrapped braindecode model, at the paper's default hyperparameters.

    Hyperparameters are the published defaults and are NOT swept. Sweeping them
    would need a selection signal, and the only honest source of one is a
    validation split carved from training subjects, which this project's
    band-power comparator does not use either. Holding both at their defaults
    keeps the comparison controlled; the alternative is a tuned deep model
    against an untuned linear one, which answers a different question.
    """
    try:
        from braindecode.models import EEGConformer, ShallowFBCSPNet
    except Exception as exc:                            # pragma: no cover
        raise ImportError(
            "braindecode is required for the modern-architecture comparison. "
            "Install it with `pip install braindecode`, and note that its "
            "torchaudio dependency must match the installed torch: torch 2.8 "
            "needs torchaudio 2.8, and a mismatch fails at import with "
            "'WinError 127 The specified procedure could not be found'."
        ) from exc

    if name == "shallowfbcsp":
        net = ShallowFBCSPNet(n_chans=n_channels, n_outputs=n_classes,
                              n_times=n_times, final_conv_length="auto",
                              drop_prob=dropout)
    elif name == "conformer":
        net = EEGConformer(n_chans=n_channels, n_outputs=n_classes,
                           n_times=n_times, final_fc_length="auto")
    else:
        raise ValueError(f"unknown braindecode model {name!r}; "
                         f"have {BRAINDECODE_MODELS}")
    return BraindecodeWrapper(net, n_channels, n_times)