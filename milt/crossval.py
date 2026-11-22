"""10-fold stratified clip-level cross-validation (§4.2), multi-seed.

For every fold: split at the recording level, then divide the remaining nine
folds into training and validation (a random 10% of the training clips is
held out for early stopping, stratified). Augmentation is applied only to
training segments. Feature normalisation statistics are estimated on
the training set only.
"""
from __future__ import annotations

import json
import os

import torch
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from torch.utils.data import DataLoader

from .config import MILTConfig
from .dataset import (ClipDataset, collate_bags, compute_stats, read_manifest,
                      save_config)
from .evaluate import score_dataset, summarize_folds
from .model import MILTModel
from .train import set_seed, train_one_fold


def _loaders(cfg, train_df, val_df, test_df, stats, cache_dir):
    mk = lambda df, train: DataLoader(
        ClipDataset(df, cfg, train=train, stats=stats, cache_dir=cache_dir),
        batch_size=cfg.batch_bags, shuffle=train, num_workers=cfg.num_workers,
        collate_fn=collate_bags, pin_memory=(cfg.resolved_device() == "cuda"))
    return mk(train_df, True), mk(val_df, False), mk(test_df, False)


def run_crossval(manifest_path: str, cfg: MILTConfig, out_dir: str,
                 seeds=None, cache_dir: str | None = None) -> dict:
    device = cfg.resolved_device()
    df, names = read_manifest(manifest_path)
    cfg.num_classes = len(names)
    seeds = list(seeds) if seeds else [cfg.seeds[0]]
    os.makedirs(out_dir, exist_ok=True)
    save_config(cfg, os.path.join(out_dir, "config.json"),
                {"manifest": os.path.abspath(manifest_path), "seeds": seeds,
                 "labels": names})
    print(f"{len(df)} clips / {cfg.num_classes} classes on {device}; "
          f"{cfg.n_folds}-fold CV, seeds={seeds}")

    fold_metrics = []
    for seed in seeds:
        set_seed(seed)
        skf = StratifiedKFold(n_splits=cfg.n_folds, shuffle=True,
                              random_state=seed)
        for f, (trv_idx, te_idx) in enumerate(skf.split(df, df["y"])):
            trainval, test_df = df.iloc[trv_idx], df.iloc[te_idx]
            sss = StratifiedShuffleSplit(n_splits=1, test_size=cfg.val_fraction,
                                         random_state=seed)
            tr_idx, va_idx = next(sss.split(trainval, trainval["y"]))
            train_df, val_df = trainval.iloc[tr_idx], trainval.iloc[va_idx]

            fold_dir = os.path.join(out_dir, f"seed{seed}_fold{f:02d}")
            stats = compute_stats(ClipDataset(train_df, cfg, train=False))
            tr_loader, va_loader, te_loader = _loaders(
                cfg, train_df, val_df, test_df, stats, cache_dir)

            train_one_fold(cfg, tr_loader, va_loader, fold_dir, seed=seed,
                           input_stats=stats, label_names=names)

            ckpt = torch.load(os.path.join(fold_dir, "best.pt"),
                              map_location=device, weights_only=False)
            model = MILTModel(cfg).to(device)
            model.load_state_dict(ckpt["state_dict"])
            m = score_dataset(model, te_loader, device)
            fold_metrics.append({"seed": seed, "fold": f, **m})
            print(f"  seed {seed} fold {f:02d}: "
                  f"seg {m['segment_level']['accuracy']*100:.2f}%  "
                  f"fused {m['bag_fused']['accuracy']*100:.2f}%  "
                  f"vote {m['majority_vote']['accuracy']*100:.2f}%")

    summary = summarize_folds(fold_metrics)
    with open(os.path.join(out_dir, "summary.json"), "w") as fh:
        json.dump({"folds": fold_metrics, "summary": summary}, fh, indent=2)

    print("\n=== mean ± std over folds ===")
    for level, tag in (("segment_level", "segment-level"),
                       ("bag_fused", "bag fused (⊕)"),
                       ("majority_vote", "majority voting")):
        s = summary[level]
        print(f"{tag:>16}: acc {s['accuracy']['mean']*100:.2f} ± {s['accuracy']['std']*100:.2f}  "
              f"macro-F1 {s['macro_f1']['mean']*100:.2f} ± {s['macro_f1']['std']*100:.2f}")
    return summary
