# Sanity — Execution Checkpoint

## Current Milestone & Active Task
- **Milestones 1, 2, & 3 Infrastructure, Native macOS App, & DMG Complete; Active Task = Final ML + Dual-Horizon FSM Go-Gate Hardening:**
  - Completed and verified in this run:
    - Zero-warning `ruff check ml engine tests` across entire Python codebase.
    - 9/9 `pytest -v` passing (6 FSM edge-case tests + C11 vs. Python `< 1e-4` DSP golden parity + 200-step FSM parity + C11 TFLM INT8 vs. Google `ai-edge-litert` parity).
    - Assembled & signed `macos_app/dist/Sanity.app` (bundling `sanity_ad_detector_int8.tflite`, `144.1 KB` live C11 Tensor Arena), verified `./macos_app/.build/release/SanityAudioTapCLI --selftest-wav` (`250` hops, exit 0), and packaged `macos_app/dist/Sanity-0.1.0-macOS-arm64.dmg`.
  - Remaining work before marking `MILESTONE COMPLETE`: Push continuous-stream `False Mute Rate` (`< 5.0%` P0 / `< 1.5%` P2) and `Commercial Recall` (`>= 75%` P0 / `>= 88%` P2) on `ml/artifacts/SCORECARD.md` simultaneously into PASS territory, then re-bundle the final `.tflite` into `Sanity.app` and `.dmg`.

## Files Touched
- `CHECKPOINT.md`: Updated with verbatim Auto-Checkpoint Loop Protocol (weekly + 5h checks) and next 3 steps (done).
- `ml/data/curate_dataset.py`: Clean 50-source train / 10-source val / 12-source frozen test catalog; `ruff` clean (done).
- `ml/training/model.py` / `ml/training/train.py` / `ml/training/yamnet_teacher.py`: `ruff` clean; exports `1.32 MB` INT8 `.tflite` (`160 KB` estimated / `144.1 KB` live C11 arena, 10 whitelisted TFLM ops, 0 Flex ops) (needs high-rank `L13..14` distillation + dual-horizon FSM tuning next run).
- `ml/eval/evaluate.py` / `ml/eval/tflm_validator.py` / `ml/features/log_mel.py`: `ruff` clean; frozen benchmark & TFLM validator passing (done).
- `engine/state_machine.py` / `hardware/portable_core/src/sanity_fsm.c` / `macos_app/SanityAudioTap/SanityLiveMonitor.swift`: Synchronized hysteresis thresholds; 9/9 `pytest` passing (needs dual-horizon sustain/rollback upgrade next run).
- `macos_app/dist/Sanity.app` & `macos_app/dist/Sanity-0.1.0-macOS-arm64.dmg`: Built, ad-hoc signed, CLI self-tested, and packaged (done; refresh after final `.tflite` update).

## Broken / Unfinished State
- **Continuous-Stream FMR vs. Commercial Recall Pareto Gap (`ml/training/` & `engine/state_machine.py`):** While 5-second clip F1 reached `0.8667` (`89.2%` accuracy) and single-patch Conservative v1.3 reached `0.14%` FMR (`100%` clip precision), single `0.96s` hops oscillate during quiet spoken lines inside ads (dropping stream recall to `45%–75%`) and latch for 30s+ if a 1.5s content burst triggers mute. See Exact Next 3 Steps below for the architectural fix.
- No half-written files, no lint errors, and no failing unit tests exist in the working tree.

## Exact Next 3 Steps
1. **Upgrade High-Rank Semantic Distillation in `ml/training/model.py` & `ml/training/train.py`:** Keep `YAMNet L1..L7` exact, compress redundant `512x512` blocks `L8..L12` at compact rank `r=32` (freeing parameter budget!), and allocate high rank `r=128` to the critical semantic bottleneck `L13` + `L14`; run 10 epochs of exact feature-matching MSE against full `yamnet_mel_teacher` (`sanity_patch_to_yamnet_patch` applied properly to raw `inp` for teacher targets while student uses its in-graph normalizer) + focal-weighted head training so `val_f1 >= 0.80` and `val_fpr@0.70 < 3%`, keeping INT8 `.tflite` `< 1.45 MB` and `< 1.5%` quantization drift.
2. **Add Dual-Horizon Pod-Sustain & Fast False-Onset Rollback to FSM (`engine/state_machine.py`, `hardware/portable_core/src/sanity_fsm.c`, `macos_app/SanityAudioTap/SanityLiveMonitor.swift`):** Maintain both a 2-hop fast rolling mean (for `< 1.9s` Time-to-Mute onset) and an 8-hop (`~3.8s`) macro rolling mean: once muted, hold across brief 1–1.5s intra-ad dips while macro mean stays `>= 0.48` (boosting Commercial Recall to `>= 85–88%`), immediately unmute in 2 hops (`< 1.4s` Time-to-Unmute) when raw/2-hop prob drops `<= 0.28`, AND auto-rollback an unconfirmed mute if macro mean fails to exceed `0.55` after 4 hops (capping any transient false mute to `< 1.5%` FMR). Keep Python & C11 FSM 100% bit-identical and verify `pytest -v`.
3. **Re-Evaluate Frozen Scorecard, Re-Bundle `Sanity.app` & `.dmg`, and Mark Complete (`ml/eval/evaluate.py`, `macos_app/scripts/build_app.sh`, `macos_app/scripts/package_dmg.sh`):** Run `.venv/bin/python -m ml.eval.evaluate`, `.venv/bin/pytest -v`, `.venv/bin/ruff check ml engine tests`, `./macos_app/scripts/build_app.sh`, `./macos_app/.build/release/SanityAudioTapCLI --selftest-wav ml/data/processed/transitions/stream_03_podcast_midroll_ads.wav`, and `./macos_app/scripts/package_dmg.sh`; once P0/P2 Go-Gate passes, write `MILESTONE COMPLETE` at the top of `CHECKPOINT.md` and make the final commit without scheduling further runs.

## Locked Decisions
- **Canonical Decoupled DSP (`docs/DSP_SPEC.md`):** `16,000 Hz` mono float32 PCM, `400`-sample (`25 ms`) periodic Hann window, `160`-sample (`10 ms`) hop, `512`-pt real FFT (float64 internal butterfly -> float32 magnitude), `64` HTK mel bands (`125–7,500 Hz`, DC bin `k=0` zeroed), `ln(mel + 1e-6)`, `(1, 96, 64, 1)` NHWC patch every `48` frames (`0.48s`). Must maintain `< 1e-4` Python/C11 parity.
- **Strict TFLite Micro INT8 Contract:** Live inference executes only full-integer INT8 `.tflite` (`int8` input & `int8` output, `< 1.5 MB` file, `< 1.0 MB` arena) using strictly the 16 whitelisted TFLM ops (`CONV_2D`, `DEPTHWISE_CONV_2D`, `FULLY_CONNECTED`, `AVERAGE_POOL_2D`, `MAX_POOL_2D`, `MEAN`, `RESHAPE`, `QUANTIZE`, `DEQUANTIZE`, `SOFTMAX`, `LOGISTIC`, `PAD`, `ADD`, `MUL`, `RELU`, `RELU6`) — zero Flex/Select-TF ops, zero `SUB` or `CONCATENATION`.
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
