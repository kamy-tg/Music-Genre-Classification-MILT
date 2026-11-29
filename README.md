# MILT: Multiple Instance Learning Transformer for Music Genre Classification

Reference implementation of the paper **"Music Signal Genre Classification and Feature Enhancement Using Multiple Instance Learning Transformer"** by Kamyar Taghizadeh, Hossein Ebrahimnezhad, and Mohammad Hossein Sedaaghi.

Each 30-second recording is treated as a **bag of ten 3-second log-Mel segments**. A shared Vision Transformer encoder embeds every segment, a **calibrated attention-pooling** module aggregates the bag, and a **bag-consistency (self-distillation) loss** aligns segment-level predictions with a stop-gradient bag-level teacher. A dual prediction path (MIL classifier + [CLS]-based MLP head) is fused by point-wise summation.

> The implementation follows the MILT architecture and experimental methodology described in the paper, including the Table 1 hyperparameters, Eqs. (1)-(16), 10-fold stratified clip-level cross-validation, and time/frequency masking augmentation applied only to training data.

## Results reported in the paper

| Dataset | Segment-level Accuracy (%) | Clip-level Accuracy (Majority Voting) (%) | Macro-Precision (%) | Macro-Recall (%) | Macro-F1 (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| GTZAN | 92.03 ± 0.39 | 92.90 | 92.07 | 92.03 | 92.03 |
| FMA-Small (official eight-genre release) | 93.90 ± 0.19 | 94.14 | 94.03 | 93.90 | 93.93 |

Ablation studies show that the bag-consistency loss (λ = 0.10) contributes +1.86 percentage points on GTZAN and +1.72 percentage points on FMA-Small. Calibrated attention pooling also outperforms conventional mean and max pooling.

The paper reports **3.45 M parameters**, approximately **4.2 GFLOPs**, and **13.8 ms** inference latency per 30-second recording. The implementation measures **3,445,782 trainable parameters**, corresponding to approximately 3.45 M parameters, using `scripts/compute_cost.py`.

## Repository layout

```text
Music-Genre-Classification-MILT/
│
├── milt/
│   ├── __init__.py
│   ├── config.py
│   ├── features.py
│   ├── dataset.py
│   ├── model.py
│   ├── losses.py
│   ├── train.py
│   ├── evaluate.py
│   └── crossval.py
│
├── scripts/
│   ├── prepare_gtzan.py
│   ├── prepare_fma_small.py
│   ├── make_folds.py
│   └── compute_cost.py
│
├── tests/
│   └── test_smoke.py
│
├── main.py
├── requirements.txt
├── README.md
├── CITATION.cff
├── LICENSE
└── .gitignore
```

### Main modules

| File | Description |
| --- | --- |
| `config.py` | Model configuration and training hyperparameters |
| `features.py` | Audio loading, resampling, and log-Mel spectrogram extraction |
| `dataset.py` | Clip-level splitting, bag construction, and data augmentation |
| `model.py` | Patch embedding, shared Transformer encoder, and calibrated attention aggregation |
| `losses.py` | Classification losses and bag-consistency objective |
| `train.py` | Single-fold model training and early stopping |
| `evaluate.py` | Fused bag predictions, majority voting, and evaluation metrics |
| `crossval.py` | 10-fold stratified clip-level cross-validation |
| `main.py` | Main command-line interface |
| `prepare_gtzan.py` | GTZAN manifest generation |
| `prepare_fma_small.py` | FMA-Small manifest generation |
| `make_folds.py` | Generation of reproducible cross-validation indices |
| `compute_cost.py` | Model parameter and computational-cost analysis |

## Installation

Create a Python virtual environment:

```bash
python -m venv .venv
```

Activate the environment.

**Windows:**

```bash
.venv\Scripts\activate
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

Install the required dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The main dependencies include:

- PyTorch
- NumPy
- Scikit-learn
- Pandas
- SoundFile
- tqdm

The implementation supports CPU and CUDA execution through PyTorch. For MP3 input, SoundFile requires a compatible libsndfile build with MP3 support. Alternatively, MP3 files can be converted to WAV using FFmpeg.

## Quick Start (No Dataset Required)

A synthetic-data dry run is provided to verify the complete software pipeline without downloading the real datasets.

Run:

```bash
python main.py dryrun
```

This command performs a reduced end-to-end demonstration, including bag construction, feature extraction, model training, and evaluation. It uses synthetic audio and a smaller model configuration; therefore, it does not reproduce the reported experimental results.

## Training on Real Data

### 1. Dataset preparation

The dataset preparation scripts generate manifest CSV files containing the following columns:

- `filepath`: Audio recording path.
- `label`: Corresponding music genre.

#### GTZAN

Organize the GTZAN dataset into genre-specific folders and generate the manifest:

```bash
python scripts/prepare_gtzan.py --root /path/to/GTZAN/genres --out data/gtzan.csv
```

#### FMA-Small

Generate the manifest from the FMA metadata and extracted audio files:

```bash
python scripts/prepare_fma_small.py --tracks /path/to/fma_metadata/tracks.csv \
       --audio-dir /path/to/fma_small --out data/fma_small.csv
```

The FMA-Small implementation uses the official eight genre categories and retains the available recordings belonging to these categories.

The optional `--per-class N` argument can be used to generate a smaller balanced subset. By default, the preparation script attempts to retain all available recordings.

### 2. Cross-validation training

The experimental evaluation uses **10-fold stratified cross-validation at the recording level**.

The dataset is split before segmentation to prevent data leakage between training, validation, and test recordings. A stratified 10% validation subset is selected from the training portion for early stopping.

Time and frequency masking augmentation is applied only to training segments.

To run the ten-fold protocol using one seed:

**GTZAN:**

```bash
python main.py crossval --manifest data/gtzan.csv --out runs/gtzan --seeds 1
```

**FMA-Small:**

```bash
python main.py crossval --manifest data/fma_small.csv --out runs/fma_small --seeds 1
```

The `--seeds N` argument specifies the number of seeds to run, using consecutive seeds from 1 to N. Additional seeds can be used for supplementary multi-seed experiments.

### 3. Reproducing cross-validation splits

The splitting procedure can also be executed independently of model training:

```bash
python scripts/make_folds.py --manifest data/fma_small.csv \
       --out data/fma_small_folds.json --seeds 1
```

This script generates stratified ten-fold recording-level splits and the corresponding 10% validation hold-outs.

The generated JSON file contains the training, validation, and test recording paths for each fold.

### 4. Single-fold training

A single fold can be trained independently:

```bash
python main.py train --manifest data/gtzan.csv --fold 0 --seed 1 --out runs/gtzan_single
```

## Single-File Inference

After training, the best checkpoint is saved as `best.pt` inside the corresponding seed and fold directory.

For example:

```bash
python main.py predict --ckpt runs/gtzan/seed1_fold00/best.pt --audio clip.wav
```

The inference procedure reports:

- The fused bag-level prediction.
- The predicted music genre.
- The majority-voting result based on segment-level predictions.

## Training Outputs

The cross-validation procedure generates the following output structure:

```text
runs/
└── gtzan/
    ├── config.json
    ├── seed1_fold00/
    │   ├── best.pt
    │   └── history.json
    ├── seed1_fold01/
    │   ├── best.pt
    │   └── history.json
    ├── ...
    ├── seed1_fold09/
    │   ├── best.pt
    │   └── history.json
    └── summary.json
```

Each fold produces:

- `best.pt`: Best model checkpoint selected using validation macro-F1.
- `history.json`: Training history and validation information.

The main `summary.json` file contains the test metrics for all folds, including segment-level classification, fused bag-level predictions, majority voting, and fold-level mean and standard deviation.

## Faithfulness to the Paper

| Paper element | Implementation |
| --- | --- |
| Eq. (1): Bag of M = 10 non-overlapping 3-second segments and clip-level splitting | `milt/dataset.py` |
| Section 3.2: Mono audio, 22,050 Hz, log-Mel representation, FFT = 2048, hop = 512, 128 Mel bands, 128 × 128 input | `milt/features.py` |
| Eq. (2): 16 × 16 patches, 64 patch tokens, [CLS] token, positional embeddings | `milt/model.py` |
| Eqs. (3)-(6): Shared 4-layer, 256-dimensional, 8-head Transformer encoder | `milt/model.py` |
| Eqs. (7)-(11): Instance transformation and calibrated attention aggregation | `milt/model.py` |
| Eqs. (12)-(13): MIL classifier and [CLS]-based MLP head | `milt/model.py` |
| Eqs. (14)-(15): Bag-consistency loss with stop-gradient teacher | `milt/losses.py` |
| Eq. (16): Point-wise fusion of the two prediction paths | `milt/model.py`, `milt/evaluate.py` |
| Table 1: AdamW, learning rate, weight decay, batch size, epochs, and consistency weight | `milt/config.py`, `milt/train.py` |
| Section 4.2: 10-fold stratified clip-level cross-validation and validation hold-out | `milt/crossval.py`, `milt/dataset.py` |

The time- and frequency-masking sizes are implementation settings because their exact values are not specified in the manuscript. Their default values are documented in `milt/config.py` and can be modified.

The Transformer encoder is initialized from scratch without an external pre-trained checkpoint.

## Data Availability

The datasets used in this study are publicly available:

- **GTZAN:** https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification
- **FMA-Small:** https://github.com/mdeff/fma

FMA-Small contains 8,000 approximately 30-second audio recordings distributed across the following eight official genres:

1. Electronic
2. Experimental
3. Folk
4. Hip-Hop
5. Instrumental
6. International
7. Pop
8. Rock

The audio datasets are not included in this repository. Users must download the datasets separately and comply with their applicable licensing conditions.

The manifest files can be generated locally using the provided preparation scripts. The cross-validation indices can be generated using `scripts/make_folds.py`.

## Citation

If you use this implementation, please cite the associated research paper:

```bibtex
@misc{taghizadeh_milt,
  title = {Music Signal Genre Classification and Feature Enhancement Using Multiple Instance Learning Transformer},
  author = {Taghizadeh, Kamyar and Ebrahimnezhad, Hossein and Sedaaghi, Mohammad Hossein},
  howpublished = {GitHub repository},
  url = {https://github.com/kamy-tg/Music-Genre-Classification-MILT},
  note = {Research manuscript}
}
```

The final journal or conference reference should replace this provisional citation after formal publication.

## Authorship

**Kamyar Taghizadeh**  
**Hossein Ebrahimnezhad**  
**Mohammad Hossein Sedaaghi**

Faculty of Electrical and Computer Engineering,  
Tabriz (Sahand) University of Technology,  
Tabriz, Iran.

## License

This project is distributed under the MIT License. See the `LICENSE` file for further information.

---

**Repository:** https://github.com/kamy-tg/Music-Genre-Classification-MILT

