"""Canonical 16 kHz -> 96x64 Log-Mel Spectrogram Extractor.

Implements the exact cross-platform mathematical contract specified in docs/DSP_SPEC.md,
guaranteeing < 1e-4 numerical parity with the C11 / Swift / esp-dsp implementations.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
from scipy import signal
import soundfile as sf

# Canonical DSP Constants (Frozen Contract v1.0.0)
SAMPLE_RATE: int = 16_000
FRAME_LENGTH: int = 400          # 25.0 ms @ 16 kHz
FRAME_HOP: int = 160             # 10.0 ms @ 16 kHz
FFT_LENGTH: int = 512            # Next power of 2 >= 400 -> 257 rfft bins
NUM_SPECTRUM_BINS: int = FFT_LENGTH // 2 + 1  # 257
MEL_BANDS: int = 64
MEL_MIN_HZ: float = 125.0
MEL_MAX_HZ: float = 7500.0
LOG_OFFSET: float = 1e-6

PATCH_FRAMES: int = 96           # 0.96s frame grid (0.975s physical audio span)
PATCH_HOP_FRAMES: int = 48       # 0.48s sliding inference hop (50% overlap)
PATCH_SAMPLES: int = (PATCH_FRAMES - 1) * FRAME_HOP + FRAME_LENGTH  # 15,600 samples
PATCH_HOP_SAMPLES: int = PATCH_HOP_FRAMES * FRAME_HOP               # 7,680 samples


@dataclass(frozen=True)
class PatchAcousticStats:
    """Deterministic macro-acoustic statistics for a 15,600-sample audio patch."""

    rms_dbfs: float
    peak_dbfs: float
    crest_db: float
    is_digital_zero: bool


def _hz_to_htk_mel(freq_hz: np.ndarray | float) -> np.ndarray | float:
    """Convert frequency in Hz to HTK Mel scale: 1127.0 * ln(1 + f / 700)."""
    return 1127.0 * np.log(1.0 + np.asarray(freq_hz, dtype=np.float64) / 700.0)


def compute_periodic_hann_window(window_length: int = FRAME_LENGTH) -> np.ndarray:
    """Compute canonical periodic Hann window: 0.5 - 0.5 * cos(2*pi*n / L) in float32."""
    n = np.arange(window_length, dtype=np.float64)
    win = 0.5 - 0.5 * np.cos((2.0 * np.pi * n) / float(window_length))
    return win.astype(np.float32)


def compute_htk_mel_matrix(
    num_mel_bins: int = MEL_BANDS,
    num_spectrogram_bins: int = NUM_SPECTRUM_BINS,
    sample_rate: int = SAMPLE_RATE,
    lower_edge_hertz: float = MEL_MIN_HZ,
    upper_edge_hertz: float = MEL_MAX_HZ,
) -> np.ndarray:
    """Compute exact (257, 64) HTK triangular Mel filterbank matrix in float32.

    Matches docs/DSP_SPEC.md Section 3.4 and tf.signal.linear_to_mel_weight_matrix.
    DC bin k=0 is explicitly zeroed.
    """
    fft_length = (num_spectrogram_bins - 1) * 2
    # Exclude DC bin k=0 during slope computation, prepend zero row at end
    bands_to_zero = 1
    nyquist_hz = float(sample_rate) / 2.0
    linear_freqs = np.linspace(0.0, nyquist_hz, num_spectrogram_bins, dtype=np.float64)[
        bands_to_zero:
    ]
    spectrogram_bins_mel = _hz_to_htk_mel(linear_freqs)[:, np.newaxis]  # (256, 1)

    mel_edges = np.linspace(
        _hz_to_htk_mel(lower_edge_hertz),
        _hz_to_htk_mel(upper_edge_hertz),
        num_mel_bins + 2,
        dtype=np.float64,
    )  # (66,)

    lower_edge_mel = mel_edges[0:-2][np.newaxis, :]   # (1, 64)
    center_mel = mel_edges[1:-1][np.newaxis, :]       # (1, 64)
    upper_edge_mel = mel_edges[2:][np.newaxis, :]     # (1, 64)

    lower_slopes = (spectrogram_bins_mel - lower_edge_mel) / (center_mel - lower_edge_mel)
    upper_slopes = (upper_edge_mel - spectrogram_bins_mel) / (upper_edge_mel - center_mel)

    mel_weights = np.maximum(0.0, np.minimum(lower_slopes, upper_slopes))
    mel_matrix = np.pad(mel_weights, [[bands_to_zero, 0], [0, 0]], mode="constant")
    assert mel_matrix.shape == (num_spectrogram_bins, num_mel_bins), (
        f"Unexpected Mel matrix shape {mel_matrix.shape} for fft_length={fft_length}"
    )
    return mel_matrix.astype(np.float32)


# Module-level cached constants for fast repeated extraction
_HANN_WINDOW_F32: np.ndarray = compute_periodic_hann_window(FRAME_LENGTH)
_MEL_MATRIX_F32: np.ndarray = compute_htk_mel_matrix()


def extract_log_mel_frames(
    waveform_16k: np.ndarray,
    log_offset: float = LOG_OFFSET,
) -> np.ndarray:
    """Extract (num_frames, 64) float32 log-mel spectrogram frames from 1D 16 kHz mono PCM.

    Args:
        waveform_16k: 1D float32 numpy array of mono PCM at 16,000 Hz in [-1.0, 1.0].
        log_offset: Additive floor inside natural log (canonical: 1e-6).

    Returns:
        2D float32 array of shape (T, 64) where T = max(0, 1 + (len(x) - 400) // 160).
    """
    x = np.asarray(waveform_16k, dtype=np.float32).reshape(-1)
    if x.shape[0] < FRAME_LENGTH:
        return np.empty((0, MEL_BANDS), dtype=np.float32)

    num_frames = 1 + (x.shape[0] - FRAME_LENGTH) // FRAME_HOP
    stride = x.strides[0]
    frames = np.lib.stride_tricks.as_strided(
        x,
        shape=(num_frames, FRAME_LENGTH),
        strides=(FRAME_HOP * stride, stride),
        writeable=False,
    )

    # Apply periodic Hann window and 512-pt real FFT in float64 to avoid 1e-9 silence cancellation noise
    windowed = frames.astype(np.float64) * _HANN_WINDOW_F32[np.newaxis, :].astype(np.float64)
    stft = np.fft.rfft(windowed, n=FFT_LENGTH, axis=-1)
    magnitude = np.abs(stft).astype(np.float32)  # (num_frames, 257)

    # Project onto 64 HTK mel bands and apply natural log compression
    mel_spectrogram = np.matmul(magnitude, _MEL_MATRIX_F32)  # (num_frames, 64)
    log_mel = np.log(mel_spectrogram + np.float32(log_offset)).astype(np.float32)
    return log_mel


def extract_single_patch(waveform_15600: np.ndarray) -> np.ndarray:
    """Extract exactly one (96, 64) float32 log-mel patch from 15,600 samples of 16 kHz PCM."""
    x = np.asarray(waveform_15600, dtype=np.float32).reshape(-1)
    if x.shape[0] != PATCH_SAMPLES:
        raise ValueError(
            f"Expected exactly {PATCH_SAMPLES} samples for a 96-frame patch, got {x.shape[0]}"
        )
    patch = extract_log_mel_frames(x)
    assert patch.shape == (PATCH_FRAMES, MEL_BANDS)
    return patch


def extract_log_mel_patches(
    waveform_16k: np.ndarray,
    hop_frames: int = PATCH_HOP_FRAMES,
    pad_short: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract sliding (N, 96, 64, 1) NHWC float32 log-mel patches and start timestamps (sec).

    Args:
        waveform_16k: 1D float32 PCM @ 16 kHz.
        hop_frames: Frame stride between consecutive patches (canonical: 48 = 0.48s).
        pad_short: If True and input < 15,600 samples, zero-pad to produce 1 patch.

    Returns:
        patches: float32 array of shape (N, 96, 64, 1)
        timestamps_sec: float32 array of shape (N,) giving start time of each patch in seconds
    """
    x = np.asarray(waveform_16k, dtype=np.float32).reshape(-1)
    if x.shape[0] < PATCH_SAMPLES:
        if not pad_short:
            return (
                np.empty((0, PATCH_FRAMES, MEL_BANDS, 1), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
            )
        x = np.pad(x, (0, PATCH_SAMPLES - x.shape[0]), mode="constant")

    frames = extract_log_mel_frames(x)  # (T, 64), T >= 96
    num_patches = 1 + (frames.shape[0] - PATCH_FRAMES) // hop_frames
    patches = np.empty((num_patches, PATCH_FRAMES, MEL_BANDS, 1), dtype=np.float32)
    timestamps = np.empty((num_patches,), dtype=np.float32)

    for idx in range(num_patches):
        start_f = idx * hop_frames
        patches[idx, :, :, 0] = frames[start_f : start_f + PATCH_FRAMES]
        timestamps[idx] = float(start_f * FRAME_HOP) / float(SAMPLE_RATE)

    return patches, timestamps


def compute_acoustic_stats(waveform_16k: np.ndarray) -> PatchAcousticStats:
    """Compute RMS (dBFS), Peak (dBFS), Crest Factor (dB), and digital-zero flag."""
    x = np.asarray(waveform_16k, dtype=np.float32).reshape(-1)
    if x.size == 0:
        return PatchAcousticStats(
            rms_dbfs=-240.0,
            peak_dbfs=-240.0,
            crest_db=0.0,
            is_digital_zero=True,
        )
    abs_max = float(np.max(np.abs(x)))
    is_zero = abs_max == 0.0
    rms = float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))
    rms_dbfs = float(20.0 * np.log10(rms + 1e-12))
    peak_dbfs = float(20.0 * np.log10(abs_max + 1e-12))
    crest_db = max(0.0, peak_dbfs - rms_dbfs)
    return PatchAcousticStats(
        rms_dbfs=rms_dbfs,
        peak_dbfs=peak_dbfs,
        crest_db=crest_db,
        is_digital_zero=is_zero,
    )


def resample_to_16k_mono(audio: np.ndarray, orig_sr: int) -> np.ndarray:
    """Downmix arbitrary-channel PCM to mono and anti-alias resample to 16,000 Hz float32."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 2:
        # Handle both (N, C) from soundfile and (C, N) if C <= 8 and N > C
        if arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0] * 16:
            arr = np.mean(arr, axis=0)
        else:
            arr = np.mean(arr, axis=1)
    elif arr.ndim > 2:
        raise ValueError(f"Unsupported audio array shape {arr.shape}")

    if orig_sr != SAMPLE_RATE:
        gcd = int(np.gcd(orig_sr, SAMPLE_RATE))
        up = SAMPLE_RATE // gcd
        down = orig_sr // gcd
        arr = signal.resample_poly(arr, up=up, down=down).astype(np.float32)

    return np.clip(arr, -1.0, 1.0).astype(np.float32)


def load_wav_16k_mono(path: str | Path) -> np.ndarray:
    """Load an audio file from disk as normalized 16 kHz mono float32 PCM."""
    data, sr = sf.read(str(path), dtype="float32", always_2d=False)
    return resample_to_16k_mono(data, sr)
