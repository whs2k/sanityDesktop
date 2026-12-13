# Sanity Phase 3 Hardware Firmware Core (`hardware/`)

## Overview

`hardware/portable_core/` contains the **zero-dependency C11 DSP, Hysteresis State Machine, Anti-Aliased Resampler, and TFLite Micro INT8 FlatBuffer Executor** shared directly between:
1. **Phase 1 macOS Desktop App** (`macos_app/CSanityCore` -> `Sanity.app`)
2. **Phase 3 Inline Living-Room Hardware** (Raspberry Pi 5 Linux I2S/HDMI -> ESP32-S3 dual-core Xtensa LX7)

## Directory Layout

- `portable_core/include/sanity_core.h`: Canonical C11 public API.
- `portable_core/src/sanity_dsp.c`: `16,000 Hz` mono PCM -> `96 × 64` HTK log-mel spectrogram (`< 1e-4` numerical parity with `ml/features/log_mel.py`) + sparse Mel filterbank (32x fewer MACs) + 32-tap Blackman FIR downsampler.
- `portable_core/src/sanity_fsm.c`: Deterministic commercial mute/unmute hysteresis state machine with inter-ad black-frame silence bridging (`100%` transition parity with `engine/state_machine.py`).
- `portable_core/src/sanity_tflite_micro.c`: Standalone C11 TFLite v3 (`TFL3`) INT8 FlatBuffer runtime enforcing the 16-op TFLite Micro builtin whitelist and greedy liveness Tensor Arena planning.

## Porting to ESP32-S3 (ESP-IDF)

1. Copy `portable_core/` into `components/sanity_core/` in your ESP-IDF project.
2. Embed `ml/artifacts/sanity_ad_detector_int8.tflite` into SPI Flash via `EMBED_FILES` (`mmap` read-only constant weights stay in Flash, zero SRAM copy).
3. Allocate the Tensor Arena in internal SRAM (`< 250 KB`) or Octal PSRAM (`< 1.0 MB`) and call:
   - `sanity_dsp_extract_patch(&dsp, pcm_15600, patch, &stats)` every `7,680` I2S samples (`0.48s`),
   - `sanity_tflm_invoke_patch(model, patch, &prob)`,
   - `sanity_fsm_step(&fsm, prob, stats.rms_dbfs, stats.is_digital_zero, -1.0)` -> drive inline I2S mute relay or HDMI-CEC `<Mute>` opcode (`0x44 0x65` / `0x66`).
