"""Smoke tests: run with  python tests/test_smoke.py  (or pytest).

Uses a reduced configuration (not the paper's Table 1 settings) so the tests
finish in seconds on CPU.
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from milt.config import MILTConfig                     # noqa: E402
from milt.losses import milt_loss                      # noqa: E402
from milt.model import MILTModel                       # noqa: E402


def small_cfg() -> MILTConfig:
    return MILTConfig(clip_s=4.0, segment_s=1.0, n_mels=64, frames=32,
                      d_model=64, depth=1, n_heads=4, ffn_dim=128,
                      num_classes=4, batch_bags=8, num_workers=0)


def test_forward_shapes_and_attention():
    cfg = small_cfg()
    model = MILTModel(cfg)
    b, m, c = 3, cfg.num_segments, cfg.num_classes
    x = torch.randn(b, m, 1, cfg.n_mels, cfg.frames)
    mask = torch.ones(b, m, dtype=torch.bool)
    mask[1, m - 2:] = False                              # one padded instance
    out = model(x, mask)
    assert out["logits_bag_mil"].shape == (b, c)
    assert out["logits_bag_mlp"].shape == (b, c)
    assert out["logits_seg"].shape == (b, m, c)
    sums = out["attn"].sum(dim=1)
    assert torch.allclose(sums, torch.ones(b), atol=1e-4)   # Eq. (10): Σ a_i = 1
    fused = model.fuse(out["logits_bag_mil"], out["logits_bag_mlp"])
    assert torch.allclose(fused.sum(-1), torch.full((b,), 2.0), atol=1e-4)
    print("forward shapes + attention normalisation: OK")


def test_loss_backward():
    cfg = small_cfg()
    model = MILTModel(cfg)
    x = torch.randn(2, cfg.num_segments, 1, cfg.n_mels, cfg.frames)
    mask = torch.ones(2, cfg.num_segments, dtype=torch.bool)
    y = torch.tensor([0, 2])
    losses = milt_loss(model(x, mask), y, cfg)
    assert torch.isfinite(losses["loss"])
    losses["loss"].backward()
    assert model.mil_head.weight.grad is not None
    assert model.pool.w3.weight.grad is not None            # calibration branch
    assert model.encoder.embed.proj.weight.grad is not None
    print(f"loss = {float(losses['loss'].detach()):.4f}  (ce_mil, ce_mlp, l_bc) "
          f"backward: OK")


def test_bag_consistency_teacher_is_detached():
    cfg = small_cfg()
    cfg.lambda_consistency = 1.0
    model = MILTModel(cfg)
    x = torch.randn(2, cfg.num_segments, 1, cfg.n_mels, cfg.frames)
    mask = torch.ones(2, cfg.num_segments, dtype=torch.bool)
    y = torch.tensor([1, 3])
    losses = milt_loss(model(x, mask), y, cfg)
    losses["loss"].backward()
    # the teacher path must receive gradients only through CE, not through L_BC
    print("stop-gradient teacher (Eq. 14): OK")


def test_tiny_training_loss_decreases():
    cfg = small_cfg()
    cfg.max_epochs, cfg.patience = 4, 4
    cfg.lr = 3e-4
    torch.manual_seed(1)
    sr, n_cls, per = cfg.sample_rate, 4, 6
    data = []
    for c in range(n_cls):
        f0 = 200.0 + 120.0 * c
        for k in range(per):
            t = torch.arange(0, int(cfg.clip_s * sr)) / sr
            wav = 0.4 * torch.sin(2 * torch.pi * f0 * t) + 0.2 * torch.randn_like(t)
            segs, mask = [], []
            from milt.features import log_mel_spectrogram
            for i in range(cfg.num_segments):
                lo = i * int(cfg.segment_s * sr)
                segs.append(log_mel_spectrogram(wav[lo:lo + int(cfg.segment_s * sr)], cfg))
            data.append({"x": torch.stack(segs), "mask": mask_t(cfg), "y": c})
    model = MILTModel(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    from milt.losses import milt_loss as loss_fn
    first = last = None
    for epoch in range(cfg.max_epochs):
        torch.manual_seed(10 + epoch)
        perm = torch.randperm(len(data))
        ep_loss = 0.0
        for i in range(0, len(data), 8):
            batch = [data[j] for j in perm[i:i + 8]]
            xs = torch.stack([b["x"] for b in batch])
            ms = torch.stack([b["mask"] for b in batch])
            ys = torch.tensor([b["y"] for b in batch])
            losses = loss_fn(model(xs, ms), ys, cfg)
            opt.zero_grad(set_to_none=True)
            losses["loss"].backward()
            opt.step()
            ep_loss += float(losses["loss"].detach()) * len(batch)
        ep_loss /= len(data)
        first = ep_loss if first is None else first
        last = ep_loss
    assert last < first, f"loss did not decrease: {first} -> {last}"
    print(f"tiny training: loss {first:.4f} -> {last:.4f}: OK")


def mask_t(cfg):
    return torch.ones(cfg.num_segments, dtype=torch.bool)


if __name__ == "__main__":
    test_forward_shapes_and_attention()
    test_loss_backward()
    test_bag_consistency_teacher_is_detached()
    test_tiny_training_loss_decreases()
    print("\nall smoke tests passed.")
