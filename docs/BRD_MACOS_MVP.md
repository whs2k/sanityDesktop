# Sanity — macOS Desktop MVP Business & Technical Requirements Document (BRD)

## 1. Customer Problem Statement

Streaming viewers increasingly pay for ad-supported tiers across YouTube, Netflix, Hulu, Peacock, Prime Video, and live sports broadcasts. Commercials remain the single most disruptive part of the viewing experience—frequently louder than primary programming, repetitive, and jarring.

Existing solutions fail to solve this cleanly:
- **Browser ad blockers** break frequently, cannot block Server-Side Ad Insertion (SSAI) where ads are stitched directly into the video/audio stream, and do not work on Living Room devices (Apple TV, Roku, Smart TVs).
- **Manual muting** forces viewers to constantly hunt for a remote or keyboard shortcut, often missing the first several seconds of the show when commercials end.

Customers need a passive, set-and-forget system that listens locally to playback audio, detects when a commercial begins, silences it automatically, and restores audio the moment actual content resumes.

---

## 2. Long-Term Vision & Phased Strategy

**Long-Term Vision:** A compact, plug-and-play inline hardware device positioned between a streaming box (Apple TV, Roku, Fire TV) and a TV/AV receiver. The device taps the audio stream locally, runs on-device edge ML inference with zero cloud latency or privacy exposure, and mutes/unmutes playback automatically via inline audio gating or HDMI-CEC.

### Architecture Parity Matrix (Desktop MVP vs. Future Hardware)

| Layer | Phase 1: macOS Desktop MVP | Phase 3: Inline TV Hardware (Pi 5 → ESP32-S3) | Shared / Reusable? |
| :--- | :--- | :--- | :--- |
| **Audio Ingest** | macOS Core Audio Process Tap (pre-mute system/app audio) | HDMI Audio Extractor / I2S Audio Codec | Platform-specific adapter |
| **Audio Pre-Processing (DSP)** | 16 kHz mono PCM → 64-band log-mel patch (96 × 64) | Identical 16 kHz mono → 64-band log-mel via C11 / `esp-dsp` | **100% Identical Math Contract** |
| **ML Inference Engine** | LiteRT & portable C11 TFLM executor running INT8 `.tflite` | LiteRT / `esp-tflite-micro` running same INT8 `.tflite` | **100% Identical Model Artifact** |
| **Mute/Unmute State Machine** | Debounce, hysteresis, & silence-bridge transition logic | Identical finite state machine in portable C11 | **100% Identical Logic** |
| **Actuation (Mute/Unmute)** | Core Audio Tap `CATapMuteBehavior` (silences speaker while listening) | Inline audio relay/DSP gate or HDMI-CEC mute command | Platform-specific actuator |

---

## 3. Target User Stories

### P0 — Core MVP
- **US-01 (Automatic Commercial Muting):** Continuously listen to playback audio and mute speaker output within 2.0s of commercial onset.
- **US-02 (Automatic Unmuting When Content Resumes):** Continue capturing pre-mute PCM while speaker output is muted; restore audio within 1.5s of content resumption.
- **US-03 (One-Click Manual Override & Kill Switch):** Menu bar control showing live state (`Listening`, `Commercial Muted`, `Override Cooldown`, `Paused`) with instant force-unmute and configurable cooldown (default 15s).
- **US-04 (Hardware-Portable ML Inference):** Live desktop execution strictly runs an INT8-quantized `.tflite` file passing TFLite Micro builtin operator validation over decoupled `96 × 64` log-mel patches.
- **US-05 (Offline Benchmark & Test Harness):** Single CLI command evaluates FP32 and INT8 models on a frozen held-out test set (clips + continuous transitions) reporting Precision, Recall, F1, False Mute Rate (FMR), Time-to-Mute, Time-to-Unmute, and quantization drift.

### P1 — Iteration & Active Learning
- **US-06 (Live Diagnostic Telemetry View):** Real-time commercial probability sparkline, loudness (dBFS/LUFS proxy), state-machine transitions, and inference latency under 5% CPU on Apple Silicon.
- **US-07 (Misclassification Flagging):** One-click / hotkey flagging of "False Mute" or "Missed Commercial" saving the preceding 15 seconds of 16 kHz WAV audio + metadata JSON into a local review folder.
- **US-08 (App-Specific Targeting):** Restrict Sanity to specific streaming/browser apps (Chrome, Safari, Firefox, Arc) with child/helper audio PID resolution, or safe System Audio mode excluding conferencing apps (Zoom, Teams, FaceTime, Discord, Webex).

### P2 — Beta Distribution
- **US-09 (Zero-Driver Installation & Onboarding):** Standard `.app` / `.dmg` bundle using macOS 14.2+ Core Audio Process Taps (`NSAudioCaptureUsageDescription`) with guided onboarding and digital-zero permission diagnostics.
- **US-10 (Crash-Safe Audio Recovery):** Private Core Audio Process Tap (`privateTap = true`) ensures automatic teardown and immediate speaker audio restoration if Sanity exits or crashes.

---

## 4. Asymmetric Product Policy & Success Metrics (Amended — Ultra-Low False Mute Priority)

**Core Product Principle ("Protect Show Audio First"):** Viewers will gladly tolerate an occasional unmuted commercial, whereas muting actual show dialogue, live sports plays, or music scenes breaks trust immediately. Sanity optimizes strictly for **False Mute Rate `< 1.0%`** and **Mute Precision `>= 90%`** first, maximizing commercial recall, onset speed, and unmute recovery within that hard safety bound.

| Metric | Definition | P0 Target | P2 / Hardware Go-Gate |
| :--- | :--- | :--- | :--- |
| **False Mute Rate (FMR)** | % of true show/content playback time mistakenly muted | **< 1.0%** | **< 0.5%** |
| **Stream Mute Precision** | % of total muted audio duration that is true commercial | **>= 90.0%** | **>= 95.0%** |
| **Commercial Recall** | % of true commercial duration muted (subject to FMR < 1%) | >= 50.0% | >= 75.0% |
| **Median Time-to-Mute** | Seconds from commercial onset to mute actuation | < 3.0s | < 2.0s |
| **Median Time-to-Unmute** | Seconds from content return to audio restoration | < 2.0s | < 1.5s |
| **Quantization Drift** | F1 drop between FP32 model and INT8 `.tflite` | < 2.5% | < 1.5% |
| **Desktop Overhead** | Live capture + DSP + inference on Apple Silicon | < 10% CPU / 150 MB | < 5% CPU / 100 MB |
| **Embedded Feasibility** | TFLite Micro op compliance & tensor arena size | Zero Flex ops, < 1.5 MB | Zero Flex ops, < 1.0 MB |
