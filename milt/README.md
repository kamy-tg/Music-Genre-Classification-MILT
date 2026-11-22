# MILT: Multiple Instance Learning Transformer for Music Genre Classification

Reference implementation of the paper **"Music Signal Genre Classification and
Feature Enhancement Using Multiple Instance Learning Transformer"** by
Kamyar Taghizadeh, Hossein Ebrahimnezhad and Mohammad Hossein Sedaaghi.

Each 30-second recording is treated as a **bag of ten 3-second log-Mel
segments**. A shared Vision-Transformer encoder embeds every segment, a
**calibrated attention-pooling** module aggregates the bag, and a
**bag-consistency (self-distillation) loss** aligns segment-level predictions
with a stop-gradient bag-level teacher. A dual prediction path (MIL classifier
+ [CLS]-based MLP head) is fused by point-wise summation.

> The model and protocol follow the paper exactly: Table 1 hyper-parameters,
> Eqs. (1)-(15), 10-fold stratified clip-level cross-validation, and
> time/frequency masking augmentation.

## Results reported in the paper

| Dataset | Segment-level acc. | Clip-level (majority voting) | Macro-F1 |
| --- | --- | --- | --- |
| GTZAN | 92.03 ± 0.39 % | 92.90 % | 92.03 % |
| FMA-Small (official eight-genre release) | 93.90 ± 0.19 % | 94.14 % | 93.93 % |

Ablations: the bag-consistency loss (λ = 0.10) contributes +1.86 (GTZAN) /
+1.72 (FMA-Small) accuracy points; calibrated attention pooling outperforms
mean and max pooling. The paper reports **3.45 M** parameters and ≈4.2 GFLOPs
(≈13.8 ms) per 30-s recording; this implementation measures exactly
**3,445,782** (= 3.45 M) trainable parameters, matching the analytic
breakdown produced by `scripts/compute_cost.py`.

## Repository layout

```
milt/
  config.py      every Table-1 setting (sample rate, Mel bands, depth, ...)
  features.py    audio loading, resampling, log-Mel frontend (pure PyTorch)
  dataset.py     clip-level splits, bag collation, time/frequency masking
  model.py       patch embedding, shared ViT encoder, calibrated attention
                 aggregation (Eqs. 2, 3, 8-11), dual prediction path (Eqs. 12-13)
  losses.py      L_total = CE + CE + λ·L_BC  (Eqs. 14-15, stop-gradient teacher)
  train.py       single-fold trainer (AdamW, early stopping on val macro-F1)
  evaluate.py    fused bag prediction, segment-level majority voting, metrics
  crossval.py    10-fold stratified clip-level CV, multi-seed aggregation
scripts/
  prepare_gtzan.py        build a manifest CSV from a GTZAN folder
  prepare_fma_small.py    build the manifest for the official FMA-Small
                          eight-genre release
  make_folds.py           dump the exact seeded fold indices used by crossval
  compute_cost.py         analytic parameter/FLOPs accounting (Table-1 config)
tests/
  test_smoke.py           forward/backward + tiny end-to-end training on
                          synthetic bags (no real audio required)
main.py                    CLI: dryrun | train | crossval | predict
```

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

PyTorch is CPU/CUDA agnostic; the model trains comfortably on a single GPU.
MP3 input (FMA) requires `ffmpeg`/`libsndfile` support — `soundfile` covers
WAV/FLAC/OGG; convert MP3 folders to WAV with `ffmpeg -i in.mp3 out.wav` if
needed (the FMA prep script prints a ready-to-use ffmpeg command when the
manifest contains MP3 files).

## Quick start (no data needed)

Runs the full pipeline — bag construction, log-Mel features, training with the
bag-consistency loss, evaluation with fusion + majority voting — on synthetic
audio:

```bash
python main.py dryrun
```

## Training on real data

1. Build a manifest CSV with columns `filepath,label`:

```bash
python scripts/prepare_gtzan.py --root /path/to/GTZAN/genres --out data/gtzan.csv
python scripts/prepare_fma_small.py --tracks /path/to/fma_metadata/tracks.csv \
       --audio-dir /path/to/fma_small --out data/fma_small.csv
```

2. Run the full protocol (10 folds × the paper's settings; add `--seeds 5` for
   the multi-seed configuration):

```bash
python main.py crossval --manifest data/gtzan.csv --out runs/gtzan
python main.py crossval --manifest data/fma_small.csv --out runs/fma --seeds 1
```

The splits are deterministic, so they can be audited without training:
`scripts/make_folds.py` reproduces the exact fold indices used by
`main.py crossval` (10-fold stratified CV at clip level + a stratified 10%
validation hold-out per fold, both seeded) and writes them as JSON:

```bash
python scripts/make_folds.py --manifest data/fma_small.csv \
       --out data/fma_small_folds.json --seeds 1 2 3 4 5
```

Outputs per fold: `best.pt` checkpoint, `metrics.json`, and a pooled
`summary.json` with fold-level mean ± std for accuracy / precision / recall /
macro-F1 at segment level, fused bag level and majority-voting level.

3. Single-file inference:

```bash
python main.py predict --ckpt runs/gtzan/fold00/best.pt --audio clip.wav
```

prints the fused bag prediction and the per-segment majority vote.

## Faithfulness to the paper

| Paper element | Code |
| --- | --- |
| Eq. (1) bag of M=10 non-overlapping 3-s segments, clip-level split | `milt/dataset.py` |
| §3.2 mono → 22,050 Hz → log-Mel (n_fft 2048, hop 512, 128 bands, ε-offset), 128×128, train-set statistics | `milt/features.py` |
| Eq. (2) 16×16 patches → 64 tokens + [CLS] + positional embeddings | `milt/model.py: PatchEmbed` |
| Eqs. (3)-(6) shared 4-layer, d=256, 8-head Transformer encoder | `milt/model.py: InstanceEncoder` |
| Eqs. (7)-(11) instance transform g_i, attention α_i, calibration β_i, renormalised a_i, z_B / z_C | `milt/model.py: CalibratedAttentionPooling` |
| Eqs. (12)-(13) MIL classifier + [CLS] MLP head, point-wise fusion | `milt/model.py` / `milt/evaluate.py` |
| Eqs. (14)-(15) L_total = CE+CE+λ·KL(sg(p_B_mil)‖p_i), λ=0.10 | `milt/losses.py` |
| Table 1 AdamW 1e-4/1e-4, batch 16 bags, 100 epochs, patience 15, λ sweep set | `milt/config.py`, `milt/train.py` |
| §4.2 10-fold stratified clip-level CV, 10% validation hold-out, 5 seeds, masking only on train | `milt/crossval.py`, `milt/dataset.py` |

The time/frequency masking sizes are not specified in the paper; the defaults
in `milt/config.py` are documented and easy to change.

## Data availability

The datasets used in the paper are publicly available:

- GTZAN: <https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification>
- FMA-Small (official eight-genre release, 8,000 30-second clips, ~1,000 per
  genre): <https://www.kaggle.com/datasets/imsparsh/fma-free-music-archive-small-medium>

The manifest CSVs are built from these sources with `scripts/prepare_gtzan.py`
and `scripts/prepare_fma_small.py`, and the fold indices with
`scripts/make_folds.py` — both are seeded and deterministic, so the exact
manifest and fold indices released alongside the paper can be regenerated and
audited from any copy of the data.

## Citation

```bibtex
@article{taghizadeh2025milt,
  title   = {Music Signal Genre Classification and Feature Enhancement Using Multiple Instance Learning Transformer},
  author  = {Taghizadeh, Kamyar and Ebrahimnezhad, Hossein and Sedaaghi, Mohammad Hossein},
  year    = {2025},
  note    = {Code: https://github.com/kamy-tg/Music-Genre-Classification-MILT}
}
```

The repository URL points to the public code release; update the bibtex
entry with the final bibliographic record once the paper is assigned one.

## Authorship

The implementation was written by **Kamyar Taghizadeh**,
with Hossein Ebrahimnezhad and Mohammad Hossein Sedaaghi as co-authors of the
paper (see [CITATION.cff](CITATION.cff)).

## License

MIT — see [LICENSE](LICENSE).
