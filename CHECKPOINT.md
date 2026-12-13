# Sanity — Execution Checkpoint

## Current Milestone & Active Task
- **Milestones 1, 2, & 3 Infrastructure Complete; Active Task = Train `v4.1.0` Quad-Modal Calibrated AudioSet-48 + `MUL` Speech-Music Gate INT8 Model & Verify Frozen Go-Gate Scorecard:**
  - Restored full 14-layer `YAMNet` CLE architecture (`43e1a6f`, `87.16%` INT8 clip accuracy & `0.43%` quantization drift) and upgraded `ml/training/model.py` & `ml/training/train.py` (`v4.1.0`) with:
    1. Quantile-calibrated `ReLU6((z - q55) * sc)` AudioSet-48 detectors (reviving the 99.6% of fine-grained `Singing`, `Pop music`, `Narration`, and `Soundtrack` detectors that were previously clipped below `-3.0`).
    2. Whitelisted `MUL` Speech x Music Interaction Gate (`Music * (1 - Speech)`, `Singing * (1 - Speech)`, `PopLatin * (1 - Speech)`, `Music * Speech`, `Speech * Narration`) via `1x1 Conv2D + ReLU6 + MUL` (zero `STRIDED_SLICE` / `CONCATENATION`).
    3. Unshrunk final `head_prob_conv` (`l2=3e-4`) + 2-pass affine `(slope + intercept)` INT8 logit calibration.

## Files Touched
- `ml/training/model.py` & `ml/training/train.py`: `v4.1.0` Quad-Modal YAMNet + Quantile-Calibrated AudioSet-48 + `MUL` Speech-Music Gate + CLE + affine INT8 calibration (done, training next).
- `engine/state_machine.py` / `hardware/portable_core/src/sanity_fsm.c`: Anti-latch Dual-Horizon FSM with `rolling_window_hops = 2` (done).
- `ml/data/curate_dataset.py`: Enriched 5-genre `Train`/`Val` dataset (`frozen_test_manifest.json` SHA-256 unchanged, done).

## Broken / Unfinished State
- None in code; `v4.1.0` training, `Val` continuous-stream threshold verification, frozen Go-Gate evaluation, and `Sanity.app` / `.dmg` re-packaging remain.

## Exact Next 3 Steps
1. **Run `v4.1.0` Training (`.venv/bin/python -m ml.training.train`):** Train & export full-integer INT8 `.tflite` (`< 1.5 MB`, `~160 KB` Arena, 9 TFLM ops, 0 Flex ops).
2. **Calibrate FSM Thresholds on `Val` Continuous Streams & Run Frozen Evaluation (`ml/eval/evaluate.py`, `pytest -v`):** Verify `Val` stream transitions, sync C11/Python/Swift FSM defaults if needed, run `python -m ml.eval.evaluate` + `pytest -v` + `ruff check`, and commit recoverable backup.
3. **Package `Sanity.app` & `.dmg` and Mark `MILESTONE COMPLETE` (`macos_app/scripts/`, `CHECKPOINT.md`):** Bundle verified INT8 model into `Sanity.app` & `Sanity-0.1.0-macOS-arm64.dmg`, verify CLI self-test, write `MILESTONE COMPLETE` at top of `CHECKPOINT.md`, and make final local commit.

## Locked Decisions
- **Canonical Decoupled DSP (`docs/DSP_SPEC.md`):** `16,000 Hz` mono float32 PCM, `400`-sample (`25 ms`) periodic Hann window, `160`-sample (`10 ms`) hop, `512`-pt real FFT (float64 internal butterfly -> float32 magnitude), `64` HTK mel bands (`125–7,500 Hz`, DC bin `k=0` zeroed), `ln(mel + 1e-6)`, `(1, 96, 64, 1)` NHWC patch every `48` frames (`0.48s`). Must maintain `< 1e-4` Python/C11 parity.
- **Strict TFLite Micro INT8 Contract:** Live inference executes only full-integer INT8 `.tflite` (`int8` input & `int8` output, `< 1.5 MB` file, `< 1.0 MB` arena) using strictly the 16 whitelisted TFLM ops — zero Flex/Select-TF ops.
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
