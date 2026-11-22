"""Audio preprocessing (§3.2): loading, resampling and the log-Mel frontend.

Everything is implemented in pure PyTorch so the repository does not depend
on torchaudio. If `torchaudio` is installed it is used for high-quality
resampling; otherwise a linear-interpolation fallback is applied.
"""
from __future__ import annotations

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

from .config import MILTConfig


def load_audio(path: str, cfg: MILTConfig) -> torch.Tensor:
    """Load an audio file as mono float32 at cfg.sample_rate (§3.2)."""
    wav, sr = sf.read(path, dtype="float32", always_2d=True)
    wav = torch.from_numpy(wav.T.mean(dim=0))  # mixdown to mono
    if sr != cfg.sample_rate:
        wav = _resample(wav, sr, cfg.sample_rate)
    return wav


def _resample(wav: torch.Tensor, sr_in: int, sr_out: int) -> torch.Tensor:
    try:  # high-quality path when torchaudio is available
        import torchaudio.functional as AF
        return AF.resample(wav, sr_in, sr_out)
    except Exception:
        n_out = int(round(wav.numel() * sr_out / sr_in))
        x = wav[None, None, :]
        return F.interpolate(x, size=n_out, mode="linear", align_corners=False)[0, 0]


def mel_filterbank(sr: int, n_fft: int, n_mels: int,
                   fmin: float = 0.0, fmax: float | None = None) -> torch.Tensor:
    """HTK-style Mel filterbank, shape (n_mels, 1 + n_fft // 2)."""
    fmax = fmax if fmax is not None else sr / 2.0
    m_min, m_max = _hz_to_mel(fmin), _hz_to_mel(fmax)
    m_pts = torch.linspace(m_min, m_max, n_mels + 2)
    hz_pts = _mel_to_hz(m_pts)
    freqs = torch.linspace(0.0, float(sr) / 2.0, 1 + n_fft // 2)  # rfft bin centres
    fb = torch.zeros(n_mels, freqs.numel())
    for k in range(n_mels):
        left, centre, right = hz_pts[k], hz_pts[k + 1], hz_pts[k + 2]
        up = (freqs - left) / max(centre - left, 1e-9)
        down = (right - freqs) / max(right - centre, 1e-9)
        fb[k] = torch.clamp(torch.minimum(up, down), min=0.0)
    return fb


def _hz_to_mel(f: float | torch.Tensor):
    return 2595.0 * torch.log10(1.0 + torch.as_tensor(f, dtype=torch.float32) / 700.0)


def _mel_to_hz(m: torch.Tensor):
    return 700.0 * (torch.pow(10.0, m / 2595.0) - 1.0)


def log_mel_spectrogram(wav: torch.Tensor, cfg: MILTConfig) -> torch.Tensor:
    """Log-Mel representation of one segment (§3.2).

    Returns (1, n_mels, frames): STFT(n_fft=2048, hop=512) -> power spectrum
    -> 128 Mel bands -> log(mel + ε) -> pad/crop along time to cfg.frames.
    """
    if wav.dim() > 1:
        wav = wav.view(-1)
    window = torch.hann_window(cfg.n_fft)
    spec = torch.stft(wav, n_fft=cfg.n_fft, hop_length=cfg.hop_length,
                      window=window, center=True, return_complex=True)
    power = spec.abs().square()                       # (1 + n_fft//2, T)
    mel = mel_filterbank(cfg.sample_rate, cfg.n_fft, cfg.n_mels,
                         cfg.mel_fmin, cfg.mel_fmax) @ power
    mel = torch.log(mel + cfg.log_eps)                # log with ε offset
    mel = _pad_or_crop_time(mel, cfg.frames)
    return mel[None, :, :]                            # (1, n_mels, frames)


def _pad_or_crop_time(mel: torch.Tensor, frames: int) -> torch.Tensor:
    t = mel.shape[-1]
    if t >= frames:
        return mel[..., :frames]
    return F.pad(mel, (0, frames - t))


def waveform_to_bag(wav: torch.Tensor, cfg: MILTConfig):
    """Eq. (1): split a recording into M non-overlapping segments.

    Returns (segments, mask): segments (M, 1, n_mels, frames) float tensor and
    mask (M,) bool tensor (True = real audio, False = zero-padded instance).
    Only the final segment of a shorter recording is zero-padded.
    """
    seg_len = int(round(cfg.segment_s * cfg.sample_rate))
    m = cfg.num_segments
    segments, mask = [], []
    for i in range(m):
        lo, hi = i * seg_len, min((i + 1) * seg_len, wav.numel())
        piece = wav[lo:hi]
        if piece.numel() == 0:
            piece = torch.zeros(seg_len)
        if piece.numel() < seg_len:
            piece = F.pad(piece, (0, seg_len - piece.numel()))
            mask.append(False if cfg.pad_short_clips else True)
        else:
            mask.append(True)
        segments.append(log_mel_spectrogram(piece, cfg))
    return torch.stack(segments, dim=0), torch.tensor(mask, dtype=torch.bool)
