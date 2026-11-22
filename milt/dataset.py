"""Datasets, splits and augmentation (§3.1, §4.2).

Splits are performed at the clip (recording) level *before* segmentation, so
segments of one recording never straddle training/validation/test. Time and
frequency masking is applied to training segments only, after the split.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .config import MILTConfig
from .features import waveform_to_bag


def read_manifest(path: str):
    """Read a manifest CSV with columns `filepath,label`.

    Returns (df, label_names): labels are encoded in sorted-name order.
    """
    df = pd.read_csv(path)
    need = {"filepath", "label"}
    if not need.issubset(df.columns):
        raise ValueError(f"manifest must contain columns {need}, got {df.columns}")
    names = sorted(df["label"].astype(str).unique().tolist())
    lut = {n: i for i, n in enumerate(names)}
    df = df.copy()
    df["y"] = df["label"].astype(str).map(lut)
    return df, names


def save_config(cfg: MILTConfig, path: str, extra: dict | None = None) -> None:
    payload = {"config": asdict(cfg), "extra": extra or {}}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)


class ClipDataset(Dataset):
    """One item = one recording = one bag (segments, mask, y)."""

    def __init__(self, df: pd.DataFrame, cfg: MILTConfig, train: bool = False,
                 stats: tuple | None = None, cache_dir: str | None = None):
        self.df = df.reset_index(drop=True)
        self.cfg = cfg
        self.train = train
        self.stats = stats            # (mean, std) from the training set only
        self.cache_dir = cache_dir
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)

    def __len__(self):
        return len(self.df)

    def _segments(self, wav, idx):
        if self.cache_dir:
            key = hashlib.md5(str(self.df["filepath"][idx]).encode("utf-8")).hexdigest()[:16]
            fn = os.path.join(self.cache_dir, f"clip_{key}.npz")
            if os.path.exists(fn):
                z = np.load(fn)
                return torch.from_numpy(z["x"]), torch.from_numpy(z["m"])
            x, m = waveform_to_bag(wav, self.cfg)
            np.savez_compressed(fn, x=x.numpy(), m=m.numpy())
            return x, m
        return waveform_to_bag(wav, self.cfg)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        wav = _load(row["filepath"], self.cfg)
        x, m = self._segments(wav, idx)                 # (M,1,n_mels,frames)
        if self.train and self.cfg.augment:
            x = _mask_augment(x, self.cfg)
        if self.stats is not None:
            mu, sd = self.stats
            x = (x - mu) / max(sd, 1e-6)
        return {"x": x.float(), "mask": m, "y": int(row["y"])}


def _load(path: str, cfg: MILTConfig) -> torch.Tensor:
    from .features import load_audio
    return load_audio(path, cfg)


def _mask_augment(x: torch.Tensor, cfg: MILTConfig) -> torch.Tensor:
    """SpecAugment-style time and frequency masking on training segments."""
    m, _, nmel, nfr = x.shape
    for _ in range(cfg.n_freq_masks):
        w = int(torch.randint(0, cfg.freq_mask_max + 1, (1,)).item())
        if w:
            f0 = int(torch.randint(0, max(nmel - w, 1), (1,)).item())
            x[:, :, f0:f0 + w, :] = 0.0
    for _ in range(cfg.n_time_masks):
        w = int(torch.randint(0, cfg.time_mask_max + 1, (1,)).item())
        if w:
            t0 = int(torch.randint(0, max(nfr - w, 1), (1,)).item())
            x[:, :, :, t0:t0 + w] = 0.0
    return x


def compute_stats(dataset: ClipDataset, max_clips: int = 400):
    """Feature normalisation statistics estimated from the training set only."""
    total, count = 0.0, 0
    total_sq, n_elem = 0.0, 0
    for i in range(min(len(dataset), max_clips)):
        x = dataset[i]["x"]
        total += float(x.sum()); count += x.numel()
        total_sq += float(x.square().sum()); n_elem += x.numel()
    mu = total / max(count, 1)
    var = max(total_sq / max(n_elem, 1) - mu * mu, 1e-9)
    return mu, float(np.sqrt(var))


def collate_bags(batch):
    """Pad variable-M bags to the batch maximum and build the padding mask."""
    m_max = max(b["x"].shape[0] for b in batch)
    xs, masks, ys = [], [], []
    for b in batch:
        x, m = b["x"], b["mask"]
        pad = m_max - x.shape[0]
        if pad:
            x = torch.cat([x, x.new_zeros(pad, *x.shape[1:])], dim=0)
            m = torch.cat([m, torch.zeros(pad, dtype=torch.bool)])
        xs.append(x); masks.append(m); ys.append(b["y"])
    return (torch.stack(xs), torch.stack(masks), torch.tensor(ys, dtype=torch.long))
