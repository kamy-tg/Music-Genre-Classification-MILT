#!/usr/bin/env python3
"""Build a manifest CSV (filepath,label) from a GTZAN-style folder.

Expected layout:  <root>/<genre>/<track>.wav  (or .au)
"""
import argparse
import os
import sys

import pandas as pd

AUDIO_EXT = (".wav", ".au", ".flac", ".ogg", ".aiff")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True, help="GTZAN root folder (contains one sub-folder per genre)")
    ap.add_argument("--out", default="data/gtzan.csv")
    a = ap.parse_args()

    rows = []
    for genre in sorted(os.listdir(a.root)):
        gdir = os.path.join(a.root, genre)
        if not os.path.isdir(gdir):
            continue
        for fn in sorted(os.listdir(gdir)):
            if fn.lower().endswith(AUDIO_EXT):
                rows.append({"filepath": os.path.abspath(os.path.join(gdir, fn)),
                             "label": genre})
    if not rows:
        sys.exit(f"no audio files found under {a.root}")
    df = pd.DataFrame(rows).drop_duplicates(subset="filepath")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"wrote {len(df)} clips to {a.out}")
    print(df.groupby('label').size().sort_index().to_string())


if __name__ == "__main__":
    main()
