
#!/usr/bin/env python3
"""
Build the manifest CSV for the official FMA-Small release.

FMA-Small contains 8,000 approximately 30-second audio clips
belonging to eight balanced top-level genre categories:

Electronic, Experimental, Folk, Hip-Hop, Instrumental,
International, Pop, and Rock.

Official audio directory structure:
    fma_small/
        000/000002.mp3
        000/000005.mp3
        001/001000.mp3
        ...

The audio subdirectory is determined by the first three
digits of the zero-padded six-digit track ID.

Example:
    python scripts/prepare_fma_small.py \
        --tracks /path/to/fma_metadata/tracks.csv \
        --audio-dir /path/to/fma_small \
        --out data/fma_small.csv

Optional:
    --per-class N

Selects up to N available audio files per genre using
a reproducible random seed. By default, all available
audio files belonging to the eight official genres are kept.
"""

import argparse
import os

import numpy as np
import pandas as pd


GENRES = [
    "Electronic",
    "Experimental",
    "Folk",
    "Hip-Hop",
    "Instrumental",
    "International",
    "Pop",
    "Rock",
]

SEED = 1


def audio_path(audio_dir: str, track_id: int) -> str | None:
    """
    Resolve an FMA track ID to its audio file.

    Official FMA structure:
        fma_small/000/000002.mp3

    The first three digits of the zero-padded track ID
    determine the audio subdirectory.

    A flat directory layout is also supported as fallback.
    """

    track_name = f"{int(track_id):06d}"

    subdirectory = track_name[:3]

    # Official FMA directory structure.
    nested_base = os.path.join(
        audio_dir,
        subdirectory,
        track_name
    )

    # Optional flat-directory fallback.
    flat_base = os.path.join(
        audio_dir,
        track_name
    )

    for base in (nested_base, flat_base):
        for ext in (".mp3", ".wav", ".flac"):
            path = base + ext

            if os.path.isfile(path):
                return path

    return None


def main() -> None:

    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument(
        "--tracks",
        required=True,
        help="Path to fma_metadata/tracks.csv"
    )

    parser.add_argument(
        "--audio-dir",
        required=True,
        help="Path to the extracted fma_small audio directory"
    )

    parser.add_argument(
        "--out",
        default="data/fma_small.csv",
        help="Output manifest CSV path"
    )

    parser.add_argument(
        "--per-class",
        type=int,
        default=None,
        help="Optional maximum number of available clips per genre"
    )

    args = parser.parse_args()

    # Validate input paths.
    if not os.path.isfile(args.tracks):
        parser.error(
            f"Metadata file not found: {args.tracks}"
        )

    if not os.path.isdir(args.audio_dir):
        parser.error(
            f"Audio directory not found: {args.audio_dir}"
        )

    if args.per_class is not None and args.per_class < 1:
        parser.error("--per-class must be a positive integer")

    print("Loading FMA metadata...")

    # Read the official FMA metadata.
    tracks = pd.read_csv(
        args.tracks,
        header=[0, 1],
        index_col=0
    )

    genre_column = ("track", "genre_top")

    if genre_column not in tracks.columns:
        parser.error(
            "The metadata file does not contain "
            "the expected ('track', 'genre_top') column."
        )

    top = tracks[genre_column].dropna()

    # Identify non-official top-level genre labels.
    unknown = sorted(
        set(top.unique()) - set(GENRES)
    )

    if unknown:
        print(
            f"Note: ignoring {len(unknown)} "
            f"non-official genre labels: {unknown[:5]}"
        )

    # Keep only the eight official FMA-Small genres.
    valid_genres = top[top.isin(GENRES)]

    candidates = tracks.loc[
        valid_genres.index,
        [genre_column]
    ].copy()

    candidates.columns = ["genre"]

    candidates["track_id"] = (
        candidates.index.astype(int)
    )

    rng = np.random.default_rng(SEED)

    rows = []
    notes = []

    print("Resolving audio file paths...")

    # Process each genre independently.
    for genre in GENRES:

        genre_ids = sorted(
            candidates.loc[
                candidates["genre"] == genre,
                "track_id"
            ].tolist()
        )

        available = []
        missing_ids = []

        # Resolve existing audio files.
        for track_id in genre_ids:

            path = audio_path(
                args.audio_dir,
                track_id
            )

            if path is not None:
                available.append(
                    (track_id, path)
                )
            else:
                missing_ids.append(track_id)

        # Apply optional balanced subsampling
        # after verifying audio file availability.
        if (
            args.per_class is not None
            and len(available) > args.per_class
        ):

            selected_ids = set(
                rng.choice(
                    [item[0] for item in available],
                    size=args.per_class,
                    replace=False
                ).tolist()
            )

            available = [
                item for item in available
                if item[0] in selected_ids
            ]

        elif (
            args.per_class is not None
            and len(available) < args.per_class
        ):

            notes.append(
                f"{genre}: only {len(available)} "
                f"audio files are available."
            )

        # Add valid recordings to the manifest.
        for track_id, path in available:

            rows.append({
                "filepath": os.path.abspath(path),
                "label": genre
            })

        # Report missing files.
        if missing_ids:

            notes.append(
                f"{genre}: {len(missing_ids)} audio files "
                f"were not found. Example IDs: "
                f"{missing_ids[:5]}"
            )

    # Build the final manifest.
    df = pd.DataFrame(
        rows,
        columns=["filepath", "label"]
    )

    df = df.drop_duplicates(
        subset="filepath"
    )

    # Create output directory.
    output_directory = os.path.dirname(
        os.path.abspath(args.out)
    )

    os.makedirs(
        output_directory,
        exist_ok=True
    )

    # Save CSV manifest.
    df.to_csv(
        args.out,
        index=False
    )

    print("\nManifest generation completed.")
    print(f"Total available clips: {len(df)}")
    print(f"Output file: {args.out}")

    # Report class distribution in official genre order.
    counts = (
        df["label"]
        .value_counts()
        .reindex(GENRES, fill_value=0)
    )

    print("\nGenre distribution:")
    print(counts.to_string())

    print(
        f"\nPer-genre size: "
        f"minimum {counts.min()}, "
        f"maximum {counts.max()}"
    )

    if df.empty:
        print(
            "\nWARNING: No audio files were found. "
            "Check the audio directory and its structure."
        )

    if (
        not df.empty
        and df["filepath"].str.lower().str.endswith(".mp3").any()
    ):

        print(
            "\nNote: The manifest contains MP3 files. "
            "Ensure that your audio decoding environment "
            "supports MP3 input. FFmpeg can be used "
            "to convert MP3 files into WAV if necessary."
        )

    if notes:

        print("\nAdditional notes:")

        for note in notes:
            print(f"- {note}")


if __name__ == "__main__":
    main()
