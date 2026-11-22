#!/usr/bin/env python3
"""MILT command-line interface.

    python main.py dryrun                          # end-to-end on synthetic audio
    python main.py crossval --manifest data/gtzan.csv --out runs/gtzan
    python main.py train    --manifest data/gtzan.csv --fold 0 --seed 1
    python main.py predict  --ckpt runs/gtzan/seed1_fold00/best.pt --audio clip.wav
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from milt.config import MILTConfig                      # noqa: E402


def _device_arg(args) -> str:
    cfg_dev = args.device or "auto"
    return cfg_dev


def cmd_dryrun(args) -> None:
    """Full pipeline on synthetic sine-mixture audio with a reduced config.

    This proves the repository runs end-to-end without real data. The reduced
    settings below are NOT the paper configuration; use `crossval` with a
    manifest for the real protocol.
    """
    from milt.dataset import collate_bags, compute_stats
    from milt.evaluate import score_dataset
    from milt.features import waveform_to_bag
    from milt.model import MILTModel
    from milt.train import set_seed, train_one_fold
    from torch.utils.data import DataLoader

    set_seed(args.seed)
    cfg = MILTConfig(clip_s=4.0, segment_s=1.0, n_mels=64, frames=64,
                     d_model=128, depth=2, n_heads=4, ffn_dim=256,
                     num_classes=4, batch_bags=8, max_epochs=4, patience=4,
                     num_workers=0, device=_device_arg(args))
    device = cfg.resolved_device()
    sr, n_clips = cfg.sample_rate, 64
    freqs = [220.0, 330.0, 440.0, 550.0]
    bags, ys = [], []
    print(f"[dryrun] synthetic audio: {n_clips} clips, 4 classes, "
          f"M={cfg.num_segments} segments, device={device}")
    for c in range(4):
        for k in range(n_clips // 4):
            t = torch.arange(0, int(cfg.clip_s * sr)) / sr
            mod = 0.5 + 0.5 * torch.sin(2 * np.pi * 1.3 * t + k)
            wav = 0.35 * mod * torch.sin(2 * np.pi * freqs[c] * t) \
                + 0.15 * torch.randn_like(t)
            x, m = waveform_to_bag(wav, cfg)
            bags.append({"x": x, "mask": m, "y": c})
            ys.append(c)
    order = torch.randperm(len(bags)).tolist()
    n_train = 48
    train_list = [bags[i] for i in order[:n_train]]
    test_list = [bags[i] for i in order[n_train:]]

    stats = compute_stats(_ListDataset(train_list, cfg))
    for d in train_list + test_list:
        d["x"] = ((d["x"] - stats[0]) / max(stats[1], 1e-6)).float()
    mk = lambda lst, shuf: DataLoader(lst, batch_size=cfg.batch_bags,
                                      shuffle=shuf, collate_fn=collate_bags)
    model = MILTModel(cfg)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[dryrun] trainable parameters: {n_params/1e6:.2f} M")
    out = train_one_fold(cfg, mk(train_list, True), mk(test_list, False),
                         args.out, seed=args.seed, input_stats=stats,
                         label_names=[f"class{i}" for i in range(4)])
    print("[dryrun] test metrics:", out["val_metrics"])
    print("[dryrun] OK — pipeline works end-to-end.")


class _ListDataset(torch.utils.data.Dataset):
    def __init__(self, items, cfg):
        self.items = items
        self.cfg = cfg

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def cmd_train(args) -> None:
    from milt.crossval import _loaders
    from milt.dataset import (ClipDataset, compute_stats, read_manifest)
    from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
    from milt.train import set_seed, train_one_fold

    df, names = read_manifest(args.manifest)
    cfg = args.apply_overrides(MILTConfig(device=_device_arg(args)))
    cfg.num_classes = len(names)
    set_seed(args.seed)
    skf = StratifiedKFold(cfg.n_folds, shuffle=True, random_state=args.seed)
    trv, _ = next(((a, b) for j, (a, b) in enumerate(skf.split(df, df["y"]))
                   if j == args.fold))
    trainval = df.iloc[trv]
    sss = StratifiedShuffleSplit(1, test_size=cfg.val_fraction,
                                 random_state=args.seed)
    tr, va = next(sss.split(trainval, trainval["y"]))
    train_df, val_df = trainval.iloc[tr], trainval.iloc[va]
    stats = compute_stats(ClipDataset(train_df, cfg, train=False))
    tr_loader, va_loader, _ = _loaders(cfg, train_df, val_df, val_df, stats,
                                       args.cache_dir)
    train_one_fold(cfg, tr_loader, va_loader, args.out, seed=args.seed,
                   input_stats=stats, label_names=names)


def cmd_crossval(args) -> None:
    from milt.crossval import run_crossval
    cfg = args.apply_overrides(MILTConfig(device=_device_arg(args)))
    seeds = list(range(1, args.seeds + 1)) if args.seeds else None
    run_crossval(args.manifest, cfg, args.out, seeds=seeds,
                 cache_dir=args.cache_dir)


def cmd_predict(args) -> None:
    from milt.dataset import _load
    from milt.features import waveform_to_bag
    from milt.model import MILTModel

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = MILTConfig(**{k: v for k, v in ckpt["config"].items()
                        if k in MILTConfig.__dataclass_fields__})
    model = MILTModel(cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    stats = ckpt.get("stats") or (0.0, 1.0)
    wav = _load(args.audio, cfg)
    x, m = waveform_to_bag(wav, cfg)
    x = ((x - stats[0]) / max(stats[1], 1e-6)).float()[None, ...]
    m = m[None, ...]
    with torch.no_grad():
        out = model(x, m)
    fused = model.fuse(out["logits_bag_mil"], out["logits_bag_mlp"])[0]
    seg = torch.softmax(out["logits_seg"], dim=-1)[0]
    names = ckpt.get("label_names") or [f"class{i}"
                                        for i in range(cfg.num_classes)]
    top = torch.argsort(fused, descending=True)[:3]
    print(f"audio: {args.audio}  ({int(m.sum())}/{m.numel()} real segments)")
    print("fused bag prediction (⊕):")
    for i in top:
        print(f"  {names[int(i)]:>12}  {float(fused[i]) / 2.0:.4f}")
    valid = seg[m[0]]
    vote = int(torch.bincount(valid.argmax(-1), minlength=cfg.num_classes).argmax())
    print(f"majority vote over segments: {names[vote]}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_common(sp):
        sp.add_argument("--device", default=None, help="auto | cpu | cuda")
        sp.add_argument("--lr", type=float, default=None)
        sp.add_argument("--batch", type=int, default=None)
        sp.add_argument("--epochs", type=int, default=None)
        sp.add_argument("--lambda-consistency", type=float, default=None,
                        help="λ of the bag-consistency loss (Eq. 14-15)")
        sp.add_argument("--no-augment", action="store_true")

        def apply_overrides(cfg: MILTConfig) -> MILTConfig:
            if getattr(args, "lr", None):
                cfg.lr = args.lr
            if getattr(args, "batch", None):
                cfg.batch_bags = args.batch
            if getattr(args, "epochs", None):
                cfg.max_epochs = args.epochs
            if getattr(args, "lambda_consistency", None) is not None:
                cfg.lambda_consistency = args.lambda_consistency
            if getattr(args, "no_augment", False):
                cfg.augment = False
            return cfg

        sp.set_defaults(apply_overrides=apply_overrides)

    d = sub.add_parser("dryrun", help="end-to-end run on synthetic audio")
    d.add_argument("--out", default="runs/dryrun")
    d.add_argument("--seed", type=int, default=1)
    add_common(d)

    t = sub.add_parser("train", help="train a single fold")
    t.add_argument("--manifest", required=True)
    t.add_argument("--fold", type=int, default=0)
    t.add_argument("--seed", type=int, default=1)
    t.add_argument("--out", default="runs/fold")
    t.add_argument("--cache-dir", default=None)
    add_common(t)

    c = sub.add_parser("crossval", help="10-fold stratified CV protocol")
    c.add_argument("--manifest", required=True)
    c.add_argument("--out", default="runs/cv")
    c.add_argument("--seeds", type=int, default=1,
                   help="number of seeds (paper: 5); seeds are 1..N")
    c.add_argument("--n-folds", type=int, default=None)
    c.add_argument("--cache-dir", default=None,
                   help="optional directory for cached log-Mel features")
    add_common(c)

    pr = sub.add_parser("predict", help="classify one audio file")
    pr.add_argument("--ckpt", required=True)
    pr.add_argument("--audio", required=True)
    add_common(pr)

    args = p.parse_args()
    {"dryrun": cmd_dryrun, "train": cmd_train, "crossval": cmd_crossval,
     "predict": cmd_predict}[args.cmd](args)


if __name__ == "__main__":
    main()
