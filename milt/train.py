"""Single-fold trainer (Table 1): AdamW, early stopping on val macro-F1."""
from __future__ import annotations

import json
import os
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import MILTConfig
from .losses import milt_loss
from .model import MILTModel


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def _val_macro_f1(model, loader, device) -> float:
    from .evaluate import collect_predictions, metrics
    model.eval()
    p = collect_predictions(model, loader, device)
    return metrics(p["y"], p["bag_fused"].argmax(-1))["macro_f1"]


def train_one_fold(cfg: MILTConfig, train_loader: DataLoader,
                   val_loader: DataLoader, out_dir: str, seed: int = 1,
                   input_stats: tuple | None = None, label_names=None) -> dict:
    """Train one configuration on one fold and checkpoint the best model."""
    from .evaluate import score_dataset

    device = cfg.resolved_device()
    set_seed(seed)
    os.makedirs(out_dir, exist_ok=True)

    model = MILTModel(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                            weight_decay=cfg.weight_decay)

    history, best_f1, best_epoch, bad = [], -1.0, -1, 0
    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        running = 0.0
        for x, mask, y in train_loader:
            x, mask, y = x.to(device), mask.to(device), y.to(device)
            out = model(x, mask)
            losses = milt_loss(out, y, cfg)
            opt.zero_grad(set_to_none=True)
            losses["loss"].backward()
            if cfg.grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            running += float(losses["loss"].detach())
        val_f1 = _val_macro_f1(model, val_loader, device)
        history.append({"epoch": epoch, "train_loss": running / max(len(train_loader), 1),
                        "val_macro_f1": val_f1})
        if val_f1 > best_f1:
            best_f1, best_epoch, bad = val_f1, epoch, 0
            torch.save({"state_dict": model.state_dict(), "config": vars(cfg),
                        "stats": input_stats, "label_names": label_names,
                        "seed": seed, "epoch": epoch, "val_macro_f1": val_f1},
                       os.path.join(out_dir, "best.pt"))
        else:
            bad += 1
            if bad >= cfg.patience:
                break

    # reload the best checkpoint for final scoring
    ckpt = torch.load(os.path.join(out_dir, "best.pt"), map_location=device,
                      weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    test_metrics = score_dataset(model, val_loader, device)
    with open(os.path.join(out_dir, "history.json"), "w") as f:
        json.dump({"history": history, "best_epoch": best_epoch,
                   "val_metrics": test_metrics}, f, indent=2)
    print(f"[fold] best epoch {best_epoch}  val macro-F1 {best_f1:.4f}")
    return {"best_epoch": best_epoch, "best_val_macro_f1": best_f1,
            "val_metrics": test_metrics}
