"""
EEG Transformer — channel-as-token approach.

Each EEG channel is treated as one token.  The time dimension is first
compressed by a small 1-D convolution into a d_model-dimensional embedding,
giving a sequence of C tokens of length d_model.  A learnable [CLS] token is
prepended; its final representation is used for classification.

Architecture
------------
  Input       : (batch, C, T)
  TemporalProj: Conv1d(T → d_model) per channel  →  (batch, C, d_model)
  CLS prepend : (batch, C+1, d_model)
  PosEncode   : learnable (C+1, d_model)
  TransformerEncoder: n_layers × (MultiheadSelfAttention + FFN)
  Head        : CLS token → Linear(d_model, n_classes)

Design choices for small EEG datasets
--------------------------------------
  - Compact: d_model=64, n_heads=4, n_layers=2, d_ff=128
  - Dropout in attention + FFN
  - Pre-LN (LayerNorm before attention) for stable training
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class _PreLNBlock(nn.Module):
    """Transformer encoder block with pre-LayerNorm."""
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.ln1  = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ln2  = nn.LayerNorm(d_model)
        self.ff   = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq, d_model)
        h = self.ln1(x)
        h, _ = self.attn(h, h, h)
        x = x + h
        x = x + self.ff(self.ln2(x))
        return x


class EEGTransformer(nn.Module):
    def __init__(
        self,
        n_classes: int,
        n_channels: int,
        n_times: int,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        d_ff: int = 128,
        dropout: float = 0.3,
        kern: int = 16,   # temporal conv kernel size
    ):
        super().__init__()
        # ── temporal projection ───────────────────────────────────────────────
        # Conv1d applied independently per channel:
        #   (batch*C, 1, T) → (batch*C, d_model, T') → GlobalAvgPool → d_model
        self.temporal_proj = nn.Sequential(
            nn.Conv1d(1, d_model // 2, kernel_size=kern, padding=kern // 2, bias=False),
            nn.BatchNorm1d(d_model // 2),
            nn.GELU(),
            nn.Conv1d(d_model // 2, d_model, kernel_size=kern // 2,
                      padding=kern // 4, bias=False),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),   # collapse time → (batch*C, d_model, 1)
        )

        # ── CLS token + positional encoding ──────────────────────────────────
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.pos_embed = nn.Parameter(torch.zeros(1, n_channels + 1, d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.drop = nn.Dropout(dropout)

        # ── Transformer encoder ───────────────────────────────────────────────
        self.blocks = nn.Sequential(
            *[_PreLNBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )
        self.ln_out = nn.LayerNorm(d_model)

        # ── classification head ───────────────────────────────────────────────
        self.head = nn.Linear(d_model, n_classes)

        self.n_channels = n_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, 1, C, T)  (same layout as EEGNet input)
        B, _, C, T = x.shape
        # reshape to (batch*C, 1, T) for per-channel temporal projection
        xc = x.squeeze(1).reshape(B * C, 1, T)
        tok = self.temporal_proj(xc).squeeze(-1)   # (B*C, d_model)
        tok = tok.reshape(B, C, -1)                # (B, C, d_model)

        # prepend CLS
        cls = self.cls_token.expand(B, -1, -1)     # (B, 1, d_model)
        tok = torch.cat([cls, tok], dim=1)          # (B, C+1, d_model)
        tok = self.drop(tok + self.pos_embed)

        # transformer
        tok = self.blocks(tok)
        tok = self.ln_out(tok)

        # classify from CLS token
        return self.head(tok[:, 0])
