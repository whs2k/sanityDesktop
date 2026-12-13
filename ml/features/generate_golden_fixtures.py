"""Generate deterministic golden 16 kHz WAV fixtures and reference log-mel outputs.

Used by cross-platform CI tests to enforce < 1e-4 numerical parity across
Python (ml/features/log_mel.py), Swift (SanityApp), and C11 (hardware/portable_core).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf

from ml.features.log_mel import (
    PATCH_SAMPLES,
    SAMPLE_RATE,
    compute_acoustic_stats,
    extract_single_patch,
)

FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures"


def generate_fixtures() -> None:
    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    t = np.arange(PATCH_SAMPLES, dtype=np.float64) / float(SAMPLE_RATE)

    cases: dict[str, np.ndarray] = {
        # Multi-tone harmonic + FM chirp spanning 180 Hz to 6.8 kHz (exercises all 64 mel bands)
        "multitone_chirp": (
            0.35 * np.sin(2.0 * np.pi * 220.0 * t)
            + 0.25 * np.sin(2.0 * np.pi * 1000.0 * t)
            + 0.20 * np.sin(2.0 * np.pi * (800.0 + 3000.0 * t) * t)
            + 0.08 * rng.standard_normal(PATCH_SAMPLES)
        ),
        # Amplitude-modulated burst + brief silence gap (simulates commercial cut + voice cadence)
        "am_burst_gap": np.where(
            (t > 0.38) & (t < 0.52),
            0.0,
            (0.5 + 0.4 * np.sin(2.0 * np.pi * 6.0 * t))
            * (
                0.40 * np.sin(2.0 * np.pi * 440.0 * t)
                + 0.25 * np.sin(2.0 * np.pi * 2600.0 * t)
                + 0.15 * np.sin(2.0 * np.pi * 5400.0 * t)
            ),
        ),
        # Exact digital zeros (exercises log_offset = 1e-6 floor = ln(1e-6) = -13.815511)
        "digital_silence": np.zeros(PATCH_SAMPLES, dtype=np.float64),
    }

    manifest: dict[str, dict] = {}
    for name, raw in cases.items():
        # Quantize through int16 WAV and reload via canonical float32 = int16 / 32768.0
        pcm_f32 = np.clip(raw, -0.999, 0.999).astype(np.float32)
        wav_path = FIXTURE_DIR / f"{name}.wav"
        sf.write(str(wav_path), pcm_f32, SAMPLE_RATE, subtype="PCM_16")

        reloaded, sr = sf.read(str(wav_path), dtype="float32")
        assert sr == SAMPLE_RATE and reloaded.shape == (PATCH_SAMPLES,)

        patch = extract_single_patch(reloaded)
        stats = compute_acoustic_stats(reloaded)

        npy_path = FIXTURE_DIR / f"{name}_log_mel.npy"
        np.save(str(npy_path), patch)

        manifest[name] = {
            "wav_file": wav_path.name,
            "npy_file": npy_path.name,
            "samples": int(reloaded.shape[0]),
            "patch_shape": list(patch.shape),
            "patch_min": float(np.min(patch)),
            "patch_max": float(np.max(patch)),
            "patch_mean": float(np.mean(patch)),
            "rms_dbfs": stats.rms_dbfs,
            "peak_dbfs": stats.peak_dbfs,
            "crest_db": stats.crest_db,
            "is_digital_zero": stats.is_digital_zero,
        }

    with open(FIXTURE_DIR / "golden_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


if __name__ == "__main__":
    generate_fixtures()
    print(f"Generated golden fixtures in {FIXTURE_DIR}")
