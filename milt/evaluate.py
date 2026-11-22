"""Evaluation: pooled segment-level, fused bag-level and majority voting."""
from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from .model import MILTModel


@torch.no_grad()
def collect_predictions(model: MILTModel, loader, device):
    """Run a dataset through the model.

    Returns dict of numpy arrays: y (N,), seg_probs (N, M, C),
    bag_fused (N, C), bag_mil (N, C), bag_mlp (N, C), mask (N, M).
    """
    model.eval()
    out = {"y": [], "seg_probs": [], "bag_fused": [], "bag_mil": [],
           "bag_mlp": [], "mask": []}
    for x, mask, y in loader:
        x, mask = x.to(device), mask.to(device)
        pred = model(x, mask)
        p_seg = torch.softmax(pred["logits_seg"], dim=-1)
        fused = model.fuse(pred["logits_bag_mil"], pred["logits_bag_mlp"])
        out["y"].append(y.numpy())
        out["seg_probs"].append(p_seg.cpu().numpy())
        out["bag_fused"].append(fused.cpu().numpy())
        out["bag_mil"].append(torch.softmax(pred["logits_bag_mil"], -1).cpu().numpy())
        out["bag_mlp"].append(torch.softmax(pred["logits_bag_mlp"], -1).cpu().numpy())
        out["mask"].append(mask.cpu().numpy())
    return {k: np.concatenate(v, axis=0) for k, v in out.items()}


def majority_vote(seg_probs: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Clip-level decision by majority vote over real segments (§4.2)."""
    n, _, c = seg_probs.shape
    votes = np.zeros(n, dtype=np.int64)
    for i in range(n):
        seg = seg_probs[i][mask[i]]
        if seg.shape[0] == 0:
            seg = seg_probs[i]
        votes[i] = np.bincount(seg.argmax(-1), minlength=c).argmax()
    return votes


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0)
    return {"accuracy": float(acc),
            "precision": float(prec), "recall": float(rec), "macro_f1": float(f1)}


def score_dataset(model: MILTModel, loader, device) -> dict:
    """All three evaluation levels on one dataset.

    The segment level follows the paper's pooled protocol: every real segment
    is scored against the label of its parent recording (e.g. 80,000
    segments for the FMA-Small dataset).
    """
    p = collect_predictions(model, loader, device)
    y = p["y"]
    seg_pred = np.concatenate([p["seg_probs"][i][p["mask"][i]].argmax(-1)
                               for i in range(len(y))])
    y_seg = np.concatenate([np.full(int(p["mask"][i].sum()), y[i])
                            for i in range(len(y))])
    return {
        "segment_level": metrics(y_seg, seg_pred),                  # pooled p_i
        "bag_fused": metrics(y, p["bag_fused"].argmax(-1)),         # Eq. 12 ⊕ 13
        "majority_vote": metrics(y, majority_vote(p["seg_probs"], p["mask"])),
    }


def summarize_folds(fold_metrics: list) -> dict:
    """Fold-level mean ± std for every level/metric."""
    out = {}
    for level in ("segment_level", "bag_fused", "majority_vote"):
        out[level] = {}
        for k in fold_metrics[0][level]:
            vals = np.array([f[level][k] for f in fold_metrics], float)
            out[level][k] = {"mean": float(vals.mean()), "std": float(vals.std())}
    return out
