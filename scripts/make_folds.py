#!/usr/bin/env python3
"""Dump the exact fold indices used by `main.py crossval` (§4.2).

The paper's Data Availability Statement releases the manifest and the fold
indices with the code. This script reproduces the deterministic splits of
`milt/crossval.py` bit-for-bit -- 10-fold stratified CV at clip level plus a
stratified 10% validation hold-out of each training set, all seeded -- so
every train/val/test split behind the reported numbers can be audited
without installing PyTorch:

    python scripts/make_folds.py --manifest data/fma_small.csv \
        --out data/fma_small_folds.json --seeds 1 2 3 4 5

For the full release (8,000 clips) one fold trains on 6,480 clips
(7,200 minus the 10% validation hold-out) and tests on 800.
"""
import argparse
import json
import os

import pandas as pd
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True,
                    help="manifest CSV with columns filepath,label")
    ap.add_argument("--out", default="data/folds.json")
    ap.add_argument("--n-folds", type=int, default=10)
    ap.add_argument("--val-fraction", type=float, default=0.10)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1],
                    help="seeds to dump (paper: 1 2 3 4 5)")
    a = ap.parse_args()

    df = pd.read_csv(a.manifest)
    names = sorted(df["label"].astype(str).unique().tolist())
    lut = {n: i for i, n in enumerate(names)}
    y = df["label"].astype(str).map(lut)

    folds: dict = {"manifest": os.path.abspath(a.manifest), "labels": names,
                   "n_folds": a.n_folds, "val_fraction": a.val_fraction,
                   "seeds": {}}
    for seed in a.seeds:
        skf = StratifiedKFold(n_splits=a.n_folds, shuffle=True,
                              random_state=seed)
        seed_folds = {}
        for f, (trv_idx, te_idx) in enumerate(skf.split(df, y)):
            trainval, y_tv = df.iloc[trv_idx], y.iloc[trv_idx]
            sss = StratifiedShuffleSplit(n_splits=1, test_size=a.val_fraction,
                                         random_state=seed)
            tr_idx, va_idx = next(sss.split(trainval, y_tv))
            seed_folds[f"fold{f:02d}"] = {
                "train": trainval.iloc[tr_idx]["filepath"].tolist(),
                "val": trainval.iloc[va_idx]["filepath"].tolist(),
                "test": df.iloc[te_idx]["filepath"].tolist(),
            }
        folds["seeds"][f"seed{seed}"] = seed_folds
        f0 = seed_folds["fold00"]
        print(f"seed {seed}: fold00 -> train {len(f0['train'])}, "
              f"val {len(f0['val'])}, test {len(f0['test'])} clips "
              f"(x{a.n_folds} folds)")

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(folds, fh)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
