DEMO BUILD COMPLETE

# Sanity — Execution Checkpoint

## Current Milestone & Active Task
- **`DEMO BUILD COMPLETE` — Frozen ML Iteration, Packaged `Sanity.app` in Demo Mode with Winning `v3.2.0` INT8 Model + Fast-Recovery FSM, and Prepared `sanityDesktop` Repository:**
  - Archived experimental `v4.x` work cleanly onto branch `archive/v4-experiments` (`06f24d0`) and cancelled/verified zero background tasks or scheduled timers.
  - Selected and restored **`v3.2.0` (`43e1a6f`)** (`ml/artifacts/sanity_ad_detector_int8.tflite`, `1,458.64 KB`, `160.03 KB` static / `144.0 KB` live TFLM arena, 8 TFLM builtin ops, `0` Flex ops) with `0.8430` INT8 Clip F1 (`87.16%` accuracy) and `0.43%` quantization drift.
  - Applied an FSM-only hysteresis tune (`rolling_window_hops=1, n_mute=2, n_unmute=2, t_mute=0.70, t_unmute=0.38, min_mute_hold_s=1.92`, `macro_mean < 0.546875` anti-latch), cutting Median Time-to-Mute from `5.45s` to **`1.80s`** (`< 2.0s` PASS), Median Time-to-Unmute to **`0.81s`** (`< 1.5s` PASS), reducing overall FMR from `12.78%` to **`9.66%`** (`stream_08` cut from `44.74%` to `21.49%`), and raising stream commercial coverage from `57.79%` to **`64.31%`** (`9/9` C11/Python parity tests passing).
  - Built and verified `macos_app/dist/Sanity.app` and `macos_app/dist/Sanity-0.1.0-macOS-arm64.dmg` in Demo Mode (`--verify-launch` and 250-hop `SanityAudioTapCLI --selftest-wav` both exit `0`).
  - Added MIT `LICENSE`, updated `.gitignore` (untracking `sanity_ad_detector_fp32.tflite` so only the single winning INT8 `.tflite` is tracked in git), and wrote comprehensive `README.md` for `sanityDesktop`.

## Files Touched
- `ml/artifacts/sanity_ad_detector_int8.tflite` & `ml/artifacts/SCORECARD.md`: Restored winning `v3.2.0` INT8 model and generated updated scorecard with tuned FSM (`done`).
- `engine/state_machine.py` & `hardware/portable_core/src/sanity_fsm.c`: Fast-recovery FSM (`1.80s` TTM, `0.81s` TTU, `9/9` parity tests passing) (`done`).
- `macos_app/SanityApp/SanityAppMain.swift` & `macos_app/SanityApp/DiagnosticWindowView.swift`: Configured Demo Mode auto-open telemetry window, menu bar state badge, 1-click Start/Pause/Force-Unmute controls, and explicit System Audio permission banner (`done`).
- `.gitignore`, `LICENSE`, `README.md`: Prepared clean MIT-licensed `sanityDesktop` repository (`done`).

## Broken / Unfinished State
- None. Note: `gh` CLI is not installed locally (`command not found: gh`), so everything is committed cleanly on `main` and ready to push with the 3 commands provided to the user.

## Locked Decisions
- **Canonical Decoupled DSP (`docs/DSP_SPEC.md`):** `16,000 Hz` mono float32 PCM, `400`-sample (`25 ms`) periodic Hann window, `160`-sample (`10 ms`) hop, `512`-pt real FFT (float64 internal butterfly -> float32 magnitude), `64` HTK mel bands (`125–7,500 Hz`, DC bin `k=0` zeroed), `ln(mel + 1e-6)`, `(1, 96, 64, 1)` NHWC patch every `48` frames (`0.48s`).
- **Strict TFLite Micro INT8 Contract:** Live inference executes only full-integer INT8 `.tflite` (`int8` input & `int8` output, `< 1.5 MB` file, `< 1.0 MB` arena) using strictly whitelisted TFLM ops — zero Flex/Select-TF ops.
- **macOS Audio Architecture:** Native macOS 14.2+ `CATapDescription` + `AudioHardwareCreateProcessTap` (`isPrivate = true`, dynamic `CATapMuteBehavior` via `kAudioTapPropertyDescription`) linked directly in-process to `CSanityCore` (`hardware/portable_core`).
