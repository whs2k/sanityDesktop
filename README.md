# Sanity — On-Device Commercial Audio Detector & Automatic macOS Muter

Sanity passively monitors local playback audio on macOS 14.2+, detects produced streaming/broadcast commercials on-device using a full-integer **INT8 `.tflite`** neural network, automatically mutes speaker output while continuing to monitor the pre-mute audio stream, and restores audio within ~1 second when primary content returns.

Every layer of Sanity is engineered from Day 1 for **100% embedded portability** to an inline living-room HDMI/I2S hardware device (Raspberry Pi 5 -> ESP32-S3):
- **Decoupled DSP Front-End (`docs/DSP_SPEC.md`):** `16,000 Hz` mono PCM -> `25 ms` periodic Hann window, `10 ms` hop, `512`-point FFT, `64` HTK mel bands (`125–7,500 Hz`), `ln(mel + 1e-6)` -> `96 × 64` patch every `0.48s`. Verified in CI to `< 1e-4` tolerance across Python and C11/Swift.
- **Strict TFLite Micro INT8 Contract:** Full-integer INT8 weights, activations, input, and output using strictly the 16 TFLite Micro builtin ops (zero Flex/Select-TF ops, `< 400 KB` model size, `< 250 KB` SRAM Tensor Arena).
- **Mute-While-Listening Core Audio Tap (`macos_app/`):** Native macOS 14.2+ `CATapDescription` + `AudioHardwareCreateProcessTap` silences downstream speaker playback (`CATapMuted`) without deafening the upstream PCM IOProc, with private-tap crash safety (`isPrivate = true`), browser helper subprocess resolution, and zero third-party virtual audio drivers.

---

## Monorepo Architecture

```text
sanity/
├── docs/
│   ├── BRD_MACOS_MVP.md          # Product & technical requirements specification
│   └── DSP_SPEC.md               # Frozen cross-platform DSP mathematical contract
├── ml/
│   ├── data/                     # Curated dataset pipeline, source-isolated splits, & local capture CLI
│   ├── features/                 # Reference Python 16 kHz -> 96x64 log-mel extractor & golden fixtures
│   ├── training/                 # AudioSet YAMNet distillation teacher & INT8 SanityNet-Micro trainer
│   ├── eval/                     # TFLite Micro op-whitelist validator & frozen offline benchmark runner
│   └── artifacts/                # Versioned INT8 .tflite model, manifests, & Markdown/JSON scorecards
├── engine/
│   ├── state_machine.py          # Hysteresis & inter-ad silence-bridge finite state machine
│   └── test_state_machine.py     # Unit tests for spikes, onset/unmute latency, overrides, & silence
├── hardware/
│   └── portable_core/            # Zero-dependency C11 DSP + TFLM INT8 runtime + FSM (macOS & ESP32-S3)
├── macos_app/
│   ├── CSanityCore/              # SwiftPM C target bridging hardware/portable_core
│   ├── SanityAudioTap/           # macOS 14.2+ Core Audio Process Tap, lock-free ring buffer, & live engine
│   ├── SanityApp/                # Native SwiftUI Menu Bar UI, Live Sparkline Diagnostics, & Onboarding
│   ├── SanityAudioTapCLI/        # CLI tool for audio process listing, WAV capture, & headless self-tests
│   └── scripts/                  # Build portable C core, assemble signed Sanity.app, & package .dmg
└── tests/
    └── test_cross_platform_parity.py  # Python vs. C11 DSP (<1e-4), FSM (100%), & LiteRT INT8 parity tests
```

---

## Quickstart

### 1. Python ML & Benchmark Environment (`uv`)

```bash
# Install Python 3.12 environment & ML dependencies
uv sync --extra dev

# (Optional) Rebuild source-isolated dataset & continuous transition test streams
uv run python -m ml.data.curate_dataset

# (Optional) Train YAMNet-distilled model & export full-integer INT8 .tflite
uv run python -m ml.training.train

# Validate TFLite Micro 16-op whitelist & Tensor Arena budget
uv run python -m ml.eval.tflm_validator ml/artifacts/sanity_ad_detector_int8.tflite

# Run single-command Frozen Offline Benchmark & generate Hardware Go/No-Go Scorecard
uv run python -m ml.eval.evaluate
```

### 2. Cross-Platform Parity & Unit Tests

```bash
./macos_app/scripts/build_portable_core.sh
uv run pytest -v
```

### 3. Build & Package Native macOS Menu Bar App (`Sanity.app` & `.dmg`)

```bash
# Build native arm64 Sanity.app bundle (bundles sanity_ad_detector_int8.tflite)
./macos_app/scripts/build_app.sh

# Launch Sanity in the macOS Menu Bar
open ./macos_app/dist/Sanity.app

# Package distributable drag-to-Applications DMG
./macos_app/scripts/package_dmg.sh
```

### 4. Active Learning & Local Stream Capture

- **Inside `Sanity.app`:** Click **False Mute (`⌘⇧F`)** or **Missed Ad (`⌘⇧M`)** in the Menu Bar popover to save the preceding 15 seconds of 16 kHz mono WAV + JSON metadata to `~/Library/Application Support/Sanity/FlaggedClips/`.
- **From CLI:**
  ```bash
  uv run python -m ml.data.record_local_clip --label commercial --source youtube_preroll --duration 15
  ```
