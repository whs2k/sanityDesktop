"""Interactive CLI Capture & Labeling Tool for Local Streaming Commercials / Hard Negatives.

Records or imports local playback audio on macOS (via SanityAudioTap CLI mode or WAV file)
and saves timestamped 16 kHz mono WAV + JSON metadata into ml/data/raw/local_captures/
for active-learning fine-tuning (Section 4.5 & US-07).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

from ml.features.log_mel import SAMPLE_RATE, compute_acoustic_stats, load_wav_16k_mono
import soundfile as sf

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
LOCAL_CAPTURE_DIR = ROOT_DIR / "ml" / "data" / "raw" / "local_captures"
AUDIO_TAP_BIN = ROOT_DIR / "macos_app" / ".build" / "release" / "SanityAudioTapCLI"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Capture or import labeled 16 kHz commercial/content audio clips on macOS"
    )
    parser.add_argument(
        "--label",
        required=True,
        choices=["commercial", "content"],
        help="Ground-truth class label",
    )
    parser.add_argument(
        "--source",
        required=True,
        help="Streaming source or advertiser identifier (e.g., youtube_geico, netflix_drama)",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=15.0,
        help="Capture duration in seconds when recording live system audio (default: 15s)",
    )
    parser.add_argument(
        "--from-file",
        type=Path,
        default=None,
        help="Optional existing audio/video file to convert and ingest instead of live capture",
    )
    parser.add_argument(
        "--notes",
        type=str,
        default="",
        help="Optional free-form notes (e.g., false_mute_music_intro, missed_hulu_ad)",
    )
    args = parser.parse_args()

    LOCAL_CAPTURE_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    safe_src = "".join(c if (c.isalnum() or c in "-_") else "_" for c in args.source)
    stem = f"{ts}_{args.label}_{safe_src}"
    out_wav = LOCAL_CAPTURE_DIR / f"{stem}.wav"
    out_json = LOCAL_CAPTURE_DIR / f"{stem}.json"

    if args.from_file is not None:
        if not args.from_file.exists():
            print(f"ERROR: Input file does not exist: {args.from_file}", file=sys.stderr)
            return 1
        pcm = load_wav_16k_mono(args.from_file)
        sf.write(str(out_wav), pcm, SAMPLE_RATE, subtype="PCM_16")
    else:
        if not AUDIO_TAP_BIN.exists():
            print(
                f"ERROR: Native Core Audio Tap CLI not built yet at {AUDIO_TAP_BIN}.\n"
                f"Run `./macos_app/scripts/build_app.sh` first or pass `--from-file`.",
                file=sys.stderr,
            )
            return 1
        print(f"Recording {args.duration:.1f}s of live macOS pre-mute audio via Core Audio Tap...")
        cmd = [
            str(AUDIO_TAP_BIN),
            "--record-wav",
            str(out_wav),
            "--duration",
            str(args.duration),
        ]
        subprocess.run(cmd, check=True)
        pcm = load_wav_16k_mono(out_wav)

    stats = compute_acoustic_stats(pcm)
    meta = {
        "capture_id": stem,
        "timestamp_utc": ts,
        "label": 1 if args.label == "commercial" else 0,
        "class_name": args.label,
        "source_id": safe_src,
        "duration_sec": round(pcm.shape[0] / float(SAMPLE_RATE), 3),
        "sample_rate_hz": SAMPLE_RATE,
        "rms_dbfs": round(stats.rms_dbfs, 2),
        "crest_db": round(stats.crest_db, 2),
        "is_digital_zero": stats.is_digital_zero,
        "notes": args.notes,
    }
    out_json.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Saved labeled capture:\n  WAV:  {out_wav}\n  JSON: {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
