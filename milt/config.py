"""All configuration in one place: Table 1 of the paper.

Every value below is the paper's setting. The only entries without a paper
value are the SpecAugment mask sizes (`freq_mask_max`, `time_mask_max`, and
the mask counts); the documented defaults follow common practice and can be
changed freely.
"""
from dataclasses import dataclass, field
from math import ceil


@dataclass
class MILTConfig:
    # --- §3.1 problem formulation / bag construction --------------------
    clip_s: float = 30.0            # nominal recording duration
    segment_s: float = 3.0          # instance duration Ts
    overlap_s: float = 0.0          # non-overlapping segments
    pad_short_clips: bool = True    # zero-pad a final short segment only

    @property
    def num_segments(self) -> int:  # Eq. (1): M = ceil(Tclip / Ts)
        return max(1, int(ceil(self.clip_s / max(self.segment_s, 1e-9))))

    # --- §3.2 audio preprocessing ---------------------------------------
    sample_rate: int = 22_050       # Table 1: common input rate
    n_fft: int = 2_048
    hop_length: int = 512
    n_mels: int = 128               # Table 1: 128 Mel bins
    frames: int = 128               # fixed instance input (pad/crop in time)
    log_eps: float = 1e-6           # small offset ε of the log compression
    mel_fmin: float = 0.0
    mel_fmax: float | None = None   # None -> sample_rate / 2

    # --- §3.3 patch embedding and instance encoder (Table 1) ------------
    patch_size: int = 16            # 16 x 16 patches on the 128 x 128 input
    d_model: int = 256
    depth: int = 4
    n_heads: int = 8
    ffn_dim: int = 1_024
    dropout: float = 0.10

    # --- §3.4 aggregation ------------------------------------------------
    # parameters W1, w2, w3, Wt of Eqs. (7)-(9) are created by the model

    # --- §3.5 / Table 1 training objective ------------------------------
    num_classes: int = 10
    lambda_consistency: float = 0.10  # λ; sweep set kept for ablations
    lambda_sweep: tuple = (0.0, 0.01, 0.05, 0.10, 0.20, 0.50)

    # --- Table 1 optimisation --------------------------------------------
    lr: float = 1e-4
    weight_decay: float = 1e-4
    batch_bags: int = 16            # a batch holds 16 recordings, not segments
    max_epochs: int = 100
    patience: int = 15              # early stopping on validation macro-F1
    grad_clip: float | None = None  # not used in the paper

    # --- §4.2 evaluation protocol ----------------------------------------
    n_folds: int = 10               # 10-fold stratified CV at clip level
    val_fraction: float = 0.10      # a random 10% of the training clips is
                                    # held out for early stopping (§4.2)
    seeds: tuple = (1, 2, 3, 4, 5)  # five distinct seeds per configuration
    num_workers: int = 2

    # --- augmentation (applied to training segments only, after split) ---
    augment: bool = True
    freq_mask_max: int = 16         # not specified in the paper (default)
    time_mask_max: int = 32         # not specified in the paper (default)
    n_freq_masks: int = 2
    n_time_masks: int = 2

    # --- runtime ---------------------------------------------------------
    device: str = "auto"            # auto | cpu | cuda

    def resolved_device(self) -> str:
        if self.device != "auto":
            return self.device
        try:
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"
