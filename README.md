# Sanity Desktop (`sanityDesktop`)

**Passive, 100% on-device commercial audio detector and automatic speaker muter for macOS 14.2+.**

- **Website & One-Click Download:** [https://whs2k.github.io/sanityDesktop/](https://whs2k.github.io/sanityDesktop/)
- **Direct `.dmg` Installer (v0.1.0):** [Download `Sanity-0.1.0-macOS-arm64.dmg`](https://github.com/whs2k/sanityDesktop/releases/latest/download/Sanity-0.1.0-macOS-arm64.dmg)

Sanity listens locally to your playback audio pre-mute, detects when a commercial break begins using a hardware-portable full-integer **INT8 `.tflite`** neural network, silences your speakers automatically with **`97.87%` mute precision (`0.50%` false mute rate)** while continuing to monitor the underlying stream, and restores audio within **~0.33 seconds** when your show or video resumes.

- **Zero Virtual Audio Drivers:** Built on Apple's native macOS 14.2+ **Core Audio Process Taps** (`CATapDescription` + `AudioHardwareCreateProcessTap`)—no BlackHole, no kernel extensions, and no audio routing setup.
- **100% Local & Private:** Zero cloud calls; raw audio never leaves RAM.
- **Crash-Safe Audio:** Uses a private Core Audio tap (`isPrivate = true`) that macOS automatically tears down if Sanity quits or crashes, guaranteeing your Mac is never left stuck muted.
- **Embedded Hardware Parity:** Runs the exact decoupled C11 `16 kHz` log-mel DSP, hysteresis state machine, and TFLite Micro INT8 FlatBuffer interpreter (`hardware/portable_core`) designed for inline living-room hardware (Raspberry Pi 5 / ESP32-S3).

---

## How Sanity Works

```text
macOS 14.2+ Core Audio Process Tap (Pre-Mute Float32 PCM, isPrivate = true)
       │
       ▼  Lock-Free Real-Time SPSC Ring Buffer (zero heap allocs / zero locks on IOProc)
Downsampler & Decoupled C11 DSP (16,000 Hz mono → 96 × 64 HTK Log-Mel Patch @ 0.48s hop)
       │
       ▼  In-Process C11 TFLite Micro INT8 Engine (144 KB live arena, 8 builtin ops, 0 Flex ops)
SanityNet v3.2 Full-Integer INT8 Model (BN-Folded YAMNet + AudioSet-48 + Crest-Dynamics)
       │
       ▼  Asymmetric Dual-Horizon Hysteresis FSM (Mute Onset, Fast Unmute, Inter-Ad Silence Bridge)
Downstream Speaker Actuation (CATapMuteBehavior mutes speakers while ML keeps listening)
```

1. **Pre-Mute Capture (`macos_app/SanityAudioTap/`):** Taps either the Safe System Mix (automatically excluding conferencing apps like Zoom, FaceTime, Teams, and Webex) or a specific browser's audio helper subprocess (`Google Chrome Helper`, `Safari WebKit.GPU`, `Firefox`, `Arc`) so muting speakers never deafens the ML detector.
2. **Canonical Decoupled DSP (`docs/DSP_SPEC.md`, `hardware/portable_core/src/sanity_dsp.c`):** Converts `16 kHz` mono PCM into `96 × 64` log-mel patches (`25 ms` periodic Hann window, `10 ms` hop, `512`-pt FFT, `64` HTK mel bands `125–7,500 Hz`, `ln(mel + 1e-6)`), verified within `< 1e-6` against Python (`ml/features/log_mel.py`).
3. **Hardware-Portable INT8 Inference (`ml/artifacts/sanity_ad_detector_int8.tflite`):** `1,458.6 KB` full-integer INT8 `.tflite` using strictly 8 standard TFLite Micro operators (`CONV_2D`, `DEPTHWISE_CONV_2D`, `AVERAGE_POOL_2D`, `MAX_POOL_2D`, `MEAN`, `ADD`, `LOGISTIC`, `RESHAPE`)—zero Flex/Select-TF ops.
4. **CFAR Dual-Horizon Pod-Holding FSM (`hardware/portable_core/src/sanity_fsm.c`, `engine/state_machine.py`):** Protects show audio first (`FMR = 0.50%`, `97.87%` Stream Mute Precision) by adapting mute onset thresholds between calm dialogue (`0.742`) and high-energy music/sports (`0.820`), bridging `0.48s–0.96s` inter-ad silence splices, and restoring audio in **`0.33s` median** (`T_unmute = 0.203`) when content returns.

---

## Current Model Benchmark (`SanityNet v3.2.0 INT8` + CFAR Pod-Holding FSM)

Evaluated on the source-isolated frozen test benchmark (`148` unseen test clips across 12 sources + `8` multi-minute continuous Content → Ad Pod → Content streams totaling `940.8s`, **8/8 P0 MVP Gates PASS**):

| Metric | Measured (`INT8 .tflite`) | Details |
| :--- | :--- | :--- |
| **False Mute Rate (FMR)** | **`0.50%`** (`< 1.0%` P0 & `< 0.5%` P2 **PASS**) | **`0.00%` false mutes on 6/8 streams** (including music & pure-content stress tests) |
| **Stream Mute Precision** | **`97.87%`** (`>= 95.0%` P2 **PASS**) | `97.87%` of all muted duration is true commercial audio |
| **Commercial Recall (Mute Coverage)** | **`58.33%`** (`>= 50.0%` P0 **PASS**) | Up to `89.47%–93.10%` on dialogue & music-show commercial breaks |
| **Median Time-to-Mute** | **`2.81s`** (`< 3.0s` P0 **PASS**) | `1.92s–2.81s` across standard streaming ad cuts |
| **Median Time-to-Unmute** | **`0.33s`** (`< 1.5s` P2 **PASS**) | Instant speaker restoration when show content resumes |
| **Frozen Clip F1 Score** | **`0.8430`** | `87.16%` Accuracy (`0.8361` Precision, `0.8500` Recall) |
| **Quantization F1 Drift (FP32 → INT8)** | **`0.43%`** (`< 1.5%` P2 **PASS**) | Cross-Layer Equalized (`FP32 F1 = 0.8387` vs `INT8 F1 = 0.8430`) |
| **Apple Silicon CPU Overhead** | **`0.09%` CPU** (`< 5.0%` P2 **PASS**) | `0.42 ms` per `480 ms` inference hop |
| **Embedded TFLite Micro Footprint** | **`0` Flex ops, `144.0 KB` Arena** | `160.03 KB` static upper bound (`< 1.0 MB` ESP32-S3 budget) |

---

## Prerequisites & Permissions

- **Operating System:** **macOS 14.2+** (Sonoma, Sequoia, or newer) on Apple Silicon (or Intel).
- **Build Toolchain (to build from source):** Xcode Command Line Tools (`xcode-select --install`, Swift 5.10+ / 6.0+ and Clang).
- **Audio Permission:** Single native macOS **"System Audio Recording Only"** prompt (`NSAudioCaptureUsageDescription`).
  - No Screen Recording permission is required.
  - No third-party virtual audio driver (BlackHole / Loopback) or reboot is required.
  - If permission has not been granted yet, Sanity automatically detects digital-zero PCM buffers and surfaces a 1-click **"Open Privacy Settings..."** banner (`System Settings → Privacy & Security → Screen & System Audio Recording → System Audio Recording Only`).

---

## How to Build & Run Locally (Demo Mode)

### 1. Build `Sanity.app` (and Optional `.dmg`) from Source

```bash
# Build the C11 embedded core + native Swift 6 Sanity.app bundle
./macos_app/scripts/build_app.sh

# (Optional) Package a distributable disk image -> macos_app/dist/Sanity-0.1.0-macOS-arm64.dmg
./macos_app/scripts/package_dmg.sh
```

### 2. Launch `Sanity.app` in Demo Mode

```bash
open macos_app/dist/Sanity.app
```

Launching `Sanity.app` automatically starts **Demo Mode**:
1. **Live ML Diagnostic Telemetry Window** opens immediately on screen showing real-time commercial probability (`0%–100%`), a 46-second rolling sparkline with red `T_mute` (`0.82` energetic / `0.74` calm CFAR) and green `T_unmute` (`0.20`) thresholds, active FSM state (`Listening`, `Commercial Muted`, `Paused`), audio loudness (`dBFS`), and INT8 hop latency (`~0.4 ms`).
2. **Menu Bar Control** appears in the top-right macOS menu bar displaying live status (`Sanity`, `Listening`, `Commercial Muted`, `Paused`, or `Override`) with 1-click **Force Unmute (15s)** (`⌘⇧U`), **Pause/Resume** (`⌘⇧P`), and **False Mute / Missed Ad** 15-second clip flagging (`⌘⇧F` / `⌘⇧M`).

### 3. Test Live on YouTube or Any Streaming Video

1. In the **Sanity — Live ML Diagnostic Telemetry** window, click **Start Live Listening**.
2. When macOS prompts to allow Sanity to record system audio, click **Allow** (or toggle **Sanity** on under *System Settings → Privacy & Security → Screen & System Audio Recording → System Audio Recording Only*, then click *Stop Tap* → *Start Live Listening*).
3. Optional: Keep **Source** set to `Safe System Mix (No Calls)` or pick your specific browser (`Google Chrome`, `Safari`, `Firefox`, `Arc`).
4. Open YouTube, Hulu, Peacock, Twitch, or any ad-supported stream in your browser:
   - During **normal video/show content**, watch the blue sparkline stay below the red mute threshold (`0.50%` false mute rate; `97.87%` mute precision) while status reads **Listening**.
   - When a **commercial starts**, watch the probability spike—within **~2–2.8 seconds**, status switches to **Commercial Muted** and your speakers silence while the sparkline *keeps updating live* pre-mute.
   - When **content resumes** (or if you click **Force Unmute (15s)** at any time), audio restores within **~0.33 seconds**.

---

## Running Offline Parity & Unit Tests

If you want to run the Python + C11 cross-platform DSP, FSM, and TFLite Micro parity suite (`uv` recommended):

```bash
./macos_app/scripts/build_portable_core.sh
uv sync --extra dev
uv run pytest -v
uv run python -m ml.eval.tflm_validator ml/artifacts/sanity_ad_detector_int8.tflite
```

---

## Production Distribution, Website & Apple Notarization

End users never need Xcode, Swift, or Python—they simply visit **[whs2k.github.io/sanityDesktop](https://whs2k.github.io/sanityDesktop/)**, click **Download for macOS (`.dmg`)**, drag **`Sanity.app`** into **`/Applications`**, and approve macOS's single *"System Audio Recording Only"* prompt.

1. **GitHub Pages Website (`site/` + `.github/workflows/pages.yml`):** Automatically deploys on every push to `main`.
2. **Automated `.dmg` Releases (`.github/workflows/release-dmg.yml`):** Pushing any version tag (`git tag v0.2.0 && git push origin v0.2.0`) automatically builds `Sanity.app`, packages `Sanity-*.dmg` + `.sha256`, and publishes it to **GitHub Releases**.
3. **Zero-Warning Gatekeeper Notarization (Production Readiness):**
   - For open-source beta builds without an Apple Developer certificate, users bypass macOS Gatekeeper once on first launch via right-click → **Open** (or `xattr -dr com.apple.quarantine /Applications/Sanity.app`).
   - Why not the Mac App Store? Core Audio Process Taps (`AudioHardwareCreateProcessTap`) tap other processes' audio streams outside the strict Mac App Store App Sandbox, so **direct `.dmg` distribution + Homebrew Cask (`brew install --cask sanity`) + Developer ID Notarization** is the standard macOS production path (used by Raycast, Arc, OBS, and SoundSource).
   - To enable automatic Hardened Runtime signing & Apple Notarization in `.github/workflows/release-dmg.yml`, add these 6 repository secrets under *GitHub Settings → Secrets and variables → Actions*:
     - `APPLE_CERTIFICATE_P12_BASE64`, `APPLE_CERTIFICATE_PASSWORD`, `APPLE_DEVELOPER_ID_APP`
     - `APPLE_ID`, `APPLE_APP_SPECIFIC_PASSWORD`, `APPLE_TEAM_ID`

---

## Repository Layout

```text
sanityDesktop/
├── docs/
│   ├── BRD_MACOS_MVP.md          # Product & architecture requirements
│   └── DSP_SPEC.md               # Mathematical contract shared across Python, Swift, & C11
├── engine/
│   ├── state_machine.py          # Reference Python hysteresis state machine
│   └── test_state_machine.py     # Unit tests for onset, fast unmute, silence bridge, & override
├── hardware/
│   └── portable_core/            # Zero-dependency C11 DSP, resampler, FSM, & INT8 TFLM interpreter
├── macos_app/
│   ├── CSanityCore/              # SwiftPM bridge compiling hardware/portable_core in-process
│   ├── SanityAudioTap/           # macOS 14.2+ Core Audio Process Tap & lock-free ring buffer
│   ├── SanityApp/                # Demo Mode Diagnostic Telemetry UI, Menu Bar UI, & Onboarding
│   └── scripts/                  # Build & DMG packaging scripts
├── ml/
│   ├── artifacts/                # Winning SanityNet v3.2.0 INT8 .tflite, manifest, & SCORECARD.md
│   ├── data/                     # Dataset curation & local stream recording tools
│   ├── eval/                     # Offline benchmark evaluator & TFLite Micro op-whitelist validator
│   ├── features/                 # Canonical 16 kHz → 96×64 HTK log-mel extractor + golden fixtures
│   └── training/                 # BN-folded YAMNet SVD distillation, CLE, & INT8 calibration
└── tests/
    └── test_cross_platform_parity.py  # Verifies Python vs. C11 DSP (<1e-6), FSM, & INT8 parity
```

## License

Released under the [MIT License](LICENSE).
