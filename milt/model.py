"""MILT model (§3.3-§3.5): patch embedding, shared instance encoder,
calibrated attention pooling and the dual prediction path.

Equation numbers refer to the paper:
  Eq. (2)   patch embedding + learnable [CLS] + positional embeddings
  Eq. (3-6) shared Transformer instance encoder, h_i = [CLS] state
  Eq. (7)   instance representation transformation  g_i = W_t h_i + b
  Eq. (8)   attention branch  α_i = softmax_i( w2ᵀ ReLU(LN(W1 g_i)) )
  Eq. (9)   calibration branch β_i = softmax_i( w3ᵀ g_i )
  Eq. (10)  renormalised calibrated weights a_i = α_i β_i / Σ_j α_j β_j
  Eq. (11)  z_B = Σ a_i g_i (MIL path),  z_C = Σ a_i h_i ([CLS] path)
  Eq. (12)  p_B_mil = softmax(W_m z_B + b_m),  p_i = softmax(W_m g_i + b_m)
  Eq. (13)  p_B_mlp = softmax(W2h GELU(W1h z_C + b1h) + b2h)
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .config import MILTConfig


class PatchEmbed(nn.Module):
    """Eq. (2): 16×16 patches -> 64 tokens (+[CLS]) projected to d_model."""

    def __init__(self, cfg: MILTConfig):
        super().__init__()
        assert cfg.n_mels % cfg.patch_size == 0 and cfg.frames % cfg.patch_size == 0
        grid = (cfg.n_mels // cfg.patch_size) * (cfg.frames // cfg.patch_size)
        self.grid = grid                                   # N = 64 for Table 1
        self.proj = nn.Conv2d(1, cfg.d_model, kernel_size=cfg.patch_size,
                              stride=cfg.patch_size)
        self.cls = nn.Parameter(torch.zeros(1, 1, cfg.d_model))
        self.pos = nn.Parameter(torch.zeros(1, grid + 1, cfg.d_model))
        nn.init.trunc_normal_(self.cls, std=0.02)
        nn.init.trunc_normal_(self.pos, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, n_mels, frames) -> (B, 1 + N, d_model)
        t = self.proj(x).flatten(2).transpose(1, 2)        # (B, N, d)
        cls = self.cls.expand(t.shape[0], -1, -1)
        return torch.cat([cls, t], dim=1) + self.pos


class EncoderLayer(nn.Module):
    """Transformer encoder layer: MHA + FFN with residuals and layer norm."""

    def __init__(self, cfg: MILTConfig):
        super().__init__()
        d = cfg.d_model
        self.ln1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, cfg.n_heads, dropout=cfg.dropout,
                                          batch_first=True)
        self.ln2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(
            nn.Linear(d, cfg.ffn_dim), nn.GELU(),
            nn.Dropout(cfg.dropout), nn.Linear(cfg.ffn_dim, d),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x):
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, need_weights=False)
        x = x + a
        return x + self.ffn(self.ln2(x))


class InstanceEncoder(nn.Module):
    """Eqs. (3)-(6): shared across all segments of every recording."""

    def __init__(self, cfg: MILTConfig):
        super().__init__()
        self.embed = PatchEmbed(cfg)
        self.layers = nn.ModuleList(EncoderLayer(cfg) for _ in range(cfg.depth))
        self.ln = nn.LayerNorm(cfg.d_model)

    def forward(self, segments: torch.Tensor) -> torch.Tensor:
        # segments: (B, M, 1, n_mels, frames) -> h: (B, M, d)  ([CLS] states)
        b, m = segments.shape[0], segments.shape[1]
        z = self.embed(segments.reshape(-1, *segments.shape[2:]))
        for layer in self.layers:
            z = layer(z)
        z = self.ln(z)
        h = z[:, 0].reshape(b, m, -1)                      # Eq. (6): h_i
        return h


class CalibratedAttentionPooling(nn.Module):
    """Eqs. (7)-(11): g_i, α_i, β_i and the renormalised weights a_i."""

    def __init__(self, cfg: MILTConfig):
        super().__init__()
        d = cfg.d_model
        self.transform = nn.Linear(d, d)                   # Eq. (7): W_t, b
        self.w1 = nn.Linear(d, d)                          # Eq. (8) upper branch
        self.ln = nn.LayerNorm(d)
        self.w2 = nn.Linear(d, 1)
        self.w3 = nn.Linear(d, 1)                          # Eq. (9) lower branch

    def forward(self, h: torch.Tensor, mask: torch.Tensor):
        # h: (B, M, d); mask: (B, M) bool, True = real segment
        g = self.transform(h)                              # Eq. (7)
        neg = torch.finfo(h.dtype).min
        bias = (~mask).unsqueeze(-1)                       # padded segments
        alpha = torch.softmax(
            self.w2(torch.relu(self.ln(self.w1(g)))).masked_fill(bias, neg),
            dim=1)                                         # Eq. (8)
        beta = torch.softmax(
            self.w3(g).masked_fill(bias, neg), dim=1)      # Eq. (9)
        a = alpha * beta
        a = a / a.sum(dim=1, keepdim=True).clamp_min(1e-9)  # Eq. (10)
        z_b = torch.sum(a * g, dim=1)                      # Eq. (11)
        z_c = torch.sum(a * h, dim=1)
        return g, a, z_b, z_c


class MILTModel(nn.Module):
    """Full MILT network with the dual prediction path (Eqs. (12)-(13))."""

    def __init__(self, cfg: MILTConfig):
        super().__init__()
        self.cfg = cfg
        self.encoder = InstanceEncoder(cfg)
        self.pool = CalibratedAttentionPooling(cfg)
        self.mil_head = nn.Linear(cfg.d_model, cfg.num_classes)      # W_m
        self.mlp_head = nn.Sequential(                                # Eq. (13)
            nn.Linear(cfg.d_model, cfg.d_model), nn.GELU(),
            nn.Linear(cfg.d_model, cfg.num_classes),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> dict:
        # x: (B, M, 1, n_mels, frames); mask: (B, M) bool
        h = self.encoder(x)                                # (B, M, d)
        g, a, z_b, z_c = self.pool(h, mask)                # Eqs. (7)-(11)
        logits_mil = self.mil_head(z_b)                    # Eq. (12)
        logits_seg = self.mil_head(g)                      # shared W_m, p_i
        logits_mlp = self.mlp_head(z_c)                    # Eq. (13)
        return {"logits_bag_mil": logits_mil, "logits_bag_mlp": logits_mlp,
                "logits_seg": logits_seg, "attn": a, "mask": mask}
@staticmethod
def fuse(logits_bag_mil: torch.Tensor, logits_bag_mlp: torch.Tensor):
    """Fig. 2 (⊕): average of the two bag-level probability distributions."""
    return 0.5 * (
        torch.softmax(logits_bag_mil, dim=-1)
        + torch.softmax(logits_bag_mlp, dim=-1)
    )
