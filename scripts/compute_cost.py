# -*- coding: utf-8 -*-
"""Exact analytic cost of the Table-1 configuration (d=256, L=4, heads=8,
ffn=1024, patch 16x16 on 128x128, N=64 tokens, M=10 segments, C=10).

FLOPs counted as 2 x MACs (multiply-accumulate pairs).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from milt.config import MILTConfig
from milt.model import MILTModel

cfg = MILTConfig(num_classes=10)
model = MILTModel(cfg)
P = {k: v.numel() for k, v in model.named_parameters()}
groups = {
    "patch_embedding": ["encoder.embed.proj.weight", "encoder.embed.proj.bias"],
    "cls_pos": ["encoder.embed.cls", "encoder.embed.pos"],
    "encoder_layers": [k for k in P if k.startswith("encoder.layers")],
    "encoder_final_ln": [k for k in P if k.startswith("encoder.ln")],
    "aggregation": [k for k in P if k.startswith("pool.")],
    "heads": [k for k in P if k.startswith("mil_head") or k.startswith("mlp_head")],
}
tot = sum(P.values())
print(f"TOTAL params: {tot:,}  = {tot/1e6:.2f} M  (paper: 3.45 M)")
for g, keys in groups.items():
    s = sum(P[k] for k in keys)
    print(f"  {g:<18}: {s:>9,}  ({s/1e6:.3f} M)")

d, N, L, f, C = cfg.d_model, 65, cfg.depth, cfg.ffn_dim, cfg.num_classes
# per segment
patch = N // 64 * 2 * (16 * 16 * 1) * d
qkv = 2 * N * d * 3 * d
scores = 2 * N * N * d
outp = 2 * N * d * d
ffn = 2 * N * d * f + 2 * N * f * d
layer = qkv + scores + outp + ffn
enc = L * layer
heads = 2 * (d * C) + (d * (d + C))
per_seg = patch + enc + heads
print(f"\nper-layer FLOPs: {layer/1e6:.1f} M ; encoder/segment: {enc/1e6:.1f} M")
print(f"per 3-s segment : {per_seg/1e9:.3f} GFLOPs")
print(f"per 30-s clip (M=10): {10*per_seg/1e9:.2f} GFLOPs")
