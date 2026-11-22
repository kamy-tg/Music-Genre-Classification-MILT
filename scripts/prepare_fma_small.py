#!/usr/bin/env python3
"""Build the manifest CSV for the official FMA-Small release (§4.1).

FMA-Small ships 8,000 30-second clips labelled by `genre_top` over eight
categories -- Electronic, Experimental, Folk, Hip-Hop, Instrumental,
International, Pop, Rock -- in a balanced, approximately 1,000-clips-per-
category design. This script keeps every clip whose `genre_top` label is one
of the eight official categories, resolves its audio path inside fma_small/,
and writes the `filepath,label` manifest used by `main.py crossval`.

    python scripts/prepare_fma_small.py \
        --tracks /path/to/fma_metadata/tracks.csv \
        --audio-dir /path/to/fma_small \
        --out data/fma_small.csv

Optional: --per-class N downsamples every category to N clips (seeded) if a
smaller balanced subset is wanted; by default the full release is kept.
"""
import argparse
import os

import numpy as np
import pandas as pd

GENRES = ["Electronic", "Experimental", "Folk", "Hip-Hop",
          "Instrumental", "International", "Pop", "Rock"]
SEED = 1


def audio_path(audio_dir: str, track_id: int) -> str | None:
    sub = os.path.join(audio_dir, str(track_id % 6))  # FMA sharding 000..005
    for ext in (".mp3", ".wav", ".flac"):
        p = os.path.join(sub, f"{track_id:06d}{ext}")
        if os.path.exists(p):
            return p
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tracks", required=True,
                    help="path to fma_metadata/tracks.csv")
    ap.add_argument("--audio-dir", required=True,
                    help="path to the FMA audio folder (fma_small)")
    ap.add_argument("--out", default="data/fma_small.csv")
    ap.add_argument("--per-class", type=int, default=None,
                    help="optional cap per category (default: keep all)")
    a = ap.parse_args()

    tracks = pd.read_csv(a.tracks, header=[0, 1], index_col=0)
    top = tracks[("track", "genre_top")].dropna()
    unknown = sorted(set(top.unique()) - set(GENRES))
    if unknown:
        print(f"note: ignoring {len(unknown)} non-official genre_top labels, "
              f"e.g. {unknown[:4]}")
    cand = tracks.loc[top[top.isin(GENRES)].index,
                      [("track", "genre_top")]].copy()
    cand.columns = ["genre"]
    cand["track_id"] = cand.index.astype(int)

    rng = np.random.default_rng(SEED)
    rows, notes = [], []
    for g in GENRES:
        ids = sorted(cand.loc[cand["genre"] == g, "track_id"].tolist())
        if a.per_class and len(ids) > a.per_class:
            ids = sorted(rng.choice(ids, a.per_class, replace=False).tolist())
        elif a.per_class:
            notes.append(f"  {g}: only {len(ids)} available (< {a.per_class})")
        for tid in ids:
            p = audio_path(a.audio_dir, tid)
            if p:
                rows.append({"filepath": os.path.abspath(p), "label": g})
            elif tid % 500 == 0:
                notes.append(f"  missing audio for track {tid}")

    df = pd.DataFrame(rows).drop_duplicates(subset="filepath")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"wrote {len(df)} clips to {a.out}")
    counts = df.groupby("label").size().sort_index()
    print(counts.to_string())
    print(f"per-category size: min {counts.min()}, max {counts.max()}")
    if df["filepath"].str.endswith(".mp3").any():
        print("\nnote: manifest contains MP3 files. soundfile>=0.12 (built "
              "against libsndfile 1.1+) decodes MP3 directly; if your build "
              "lacks MP3 support, convert the clips first, e.g.:  "
              "ffmpeg -i in.mp3 out.wav")
    if notes:
        print("\nnotes:")
        print("\n".join(notes))


if __name__ == "__main__":
    main()
