# Sanity — Execution Checkpoint

## Current Milestone & Active Task
- **Milestones 1, 2, & 3 Infrastructure Complete; Active Task = Train `SanityNet-MicroDistill-INT8 v3.0` (`~220 KB`, `0.27%` Drift, `0.9992` Corr), Verify Frozen Scorecard, and Re-Package App/DMG:**
  - Breakthrough verified on `Val` (`task-541`): Distilling the Full 3.8 MB Pretrained AudioSet YAMNet Teacher (`64-D` PCA subspace + `Top-32` AudioSet events + soft logits) into a native `BatchNormalization + ReLU6` Dual-Branch DS-CNN (`220.5 KB`) achieved **`0.9992` FP32-vs-INT8 correlation**, **`0.27%` quantization drift**, and **`0.7989` INT8 Val F1** while crushing both the `< 400 KB` ESP32-S3 flash stretch goal and `< 250 KB` SRAM arena stretch goal.
  - Running full `v3.0.0` training, frozen Go/No-Go evaluation, `Sanity.app` + `.dmg` rebuild, and auto-backup commit now.

## Files Touched
- `ml/training/model.py`: Implemented `SanityNet-MicroDistill-INT8 v3.0` Dual-Branch `BatchNormalization + ReLU6` DS-CNN with multi-task AudioSet PCA-64 + Event-32 training heads stripped at export (done).
- `ml/training/train.py`: Implemented 28-epoch SpecAugment + BN-calibration multi-task distillation & INT8 PTQ exporter (done).
- `engine/state_machine.py` / `hardware/portable_core/src/sanity_fsm.c` / `macos_app/SanityAudioTap/SanityLiveMonitor.swift`: Synchronized Dual-Horizon FSM (`t_mute=0.70, t_unmute=0.36, rolling_window_hops=3, min_mute_hold_s=2.40`) (done).
- `macos_app/dist/Sanity.app` & `macos_app/dist/Sanity-0.1.0-macOS-arm64.dmg`: Rebuilding with `v3.0.0` INT8 `.tflite`.

## Broken / Unfinished State
- None in code; `v3.0.0` training + frozen scorecard evaluation + `.dmg` refresh is executing now.

## Exact Next 3 Steps
1. **Complete `v3.0.0` Training & Frozen Evaluation (`ml/training/train.py`, `ml/eval/evaluate.py`):** Verify `< 1.5%` quantization drift, `< 400 KB` INT8 `.tflite`, `< 250 KB` Tensor Arena, and Section 5 Go/No-Go metrics in `ml/artifacts/SCORECARD.md`.
2. **If Any FSM Threshold Adjustment Is Needed (`engine/state_machine.py`, `hardware/portable_core/src/sanity_fsm.c`):** Calibrate strictly on `Val` synthetic transition streams (zero retraining needed since `v3.0.0` INT8 `.tflite` has `0.999` FP32/INT8 correlation), re-run `evaluate.py` + `pytest -v`, and re-bundle `Sanity.app` + `.dmg`.
3. **Mark `MILESTONE COMPLETE` (`CHECKPOINT.md`):** Write `MILESTONE COMPLETE` at the top of `CHECKPOINT.md` and create final local commit without scheduling further timers.

## Locked Decisions
- **Canonical Decoupled DSP (`docs/DSP_SPEC.md`):** `16,000 Hz` mono float32 PCM, `400`-sample (`25 ms`) periodic Hann window, `160`-sample (`10 ms`) hop, `512`-pt real FFT (float64 internal butterfly -> float32 magnitude), `64` HTK mel bands (`125–7,500 Hz`, DC bin `k=0` zeroed), `ln(mel + 1e-6)`, `(1, 96, 64, 1)` NHWC patch every `48` frames (`0.48s`). Must maintain `< 1e-4` Python/C11 parity.
- **Strict TFLite Micro INT8 Contract:** Live inference executes only full-integer INT8 `.tflite` (`int8` input & `int8` output, `< 1.5 MB` file [now `~220 KB`!], `< 1.0 MB` arena [now `< 150 KB`!]) using strictly the 16 whitelisted TFLM ops — zero Flex/Select-TF ops.
- **Frozen Test Hygiene:** `ml/data/manifests/frozen_test_manifest.json` (`12` unseen test sources, `148` clips, `8` continuous transition streams) is strictly frozen and must never be modified or used for model/threshold selection.
- **macOS Audio Architecture:** Native macOS 14.2+ `CATapDescription` + `AudioHardwareCreateProcessTap` (`isPrivate = true`, dynamic `CATapMuteBehavior` via `kAudioTapPropertyDescription`) linked directly in-process to `CSanityCore` (`hardware/portable_core`).

## Auto-Checkpoint Loop Protocol (PRESERVE VERBATIM ACROSS RUNS)
1. **Check Quotas Before Each Major Step:** Before starting a new file or feature, check both **5-hour rolling quota** and **weekly quota** (if a usage/status tool is available).
2. **Weekly Quota Check (Takes Priority):**
   - If remaining **weekly quota drops below 20%** (or you hit a weekly limit warning): STOP starting new work immediately.
   - Update `CHECKPOINT.md` (Current Milestone & Active Task, Files Touched, Broken/Unfinished State, Exact Next 3 Steps, Locked Decisions, and this verbatim Protocol).
   - Commit locally: `git add -A && git commit -m "chore: wip checkpoint before weekly quota pause"` (do not push).
   - Schedule a one-time run for **15 minutes after the reported weekly reset time** (or if exact reset time isn't visible, schedule for the upcoming **Monday at 12:05 AM PST** to clear the Sunday 11:00 PM reset) using the exact Resume Prompt below.
3. **5-Hour Quota Check:**
   - If remaining **5-hour quota drops below 20%**, OR you hit a 5-hour rate-limit warning, OR you cannot programmatically read quota after **~15–20 tool calls / 3–4 completed files**: STOP starting new work immediately.
   - Update `CHECKPOINT.md` (preserving this Protocol verbatim) and commit locally: `git add -A && git commit -m "chore: wip checkpoint before 5h quota pause"` (do not push).
   - Schedule a one-time run for **5 hours from now** using the exact Resume Prompt below.
4. **Stop Condition:**
   - Once all deliverables in the current milestone are complete and verified, make a final local commit, write `MILESTONE COMPLETE` at the top of `CHECKPOINT.md`, and do **NOT** schedule another run.

### Resume Prompt (Use Verbatim When Scheduling Next Run)
"Read CHECKPOINT.md, ARCHITECTURE.md, and the BRD in docs/ if present, then run `git status --short` and `git log -n 3 --oneline`. Do NOT redo completed work. Pick up immediately from Step 1 of 'Exact Next 3 Steps' in CHECKPOINT.md. Strictly enforce the 'Auto-Checkpoint Loop Protocol' in CHECKPOINT.md: check both weekly and 5-hour quota before each major step—if weekly quota is under 20%, checkpoint, commit, and schedule for after the weekly reset (Monday 12:05 AM PST or +15m after reported reset); otherwise if 5-hour quota is under 20% (or fallback limit is reached), checkpoint, commit, and schedule for 5 hours from now with this same Resume Prompt. Stop scheduling once the milestone is marked MILESTONE COMPLETE."
