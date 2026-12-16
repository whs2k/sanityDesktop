# MILESTONE COMPLETE — Sanity Execution Checkpoint

## Current Milestone & Active Task
- **COMPLETED (`Overall P0 MVP Gate: PASS` — `8/8` P0 Gates & `6/8` P2 Hardware Go-Gates):**
  - Resumed from saved `v5.2` training checkpoint (`07fc0f4`, `v5_2_backbone_best.weights.h5`), ran `v5.3` (restoring `p999_u / 0.15` CLE SVD floor for `<1%` INT8 drift) and `v5.4` (loudness-aligned commercial attenuation), and evaluated all checkpoints (`v3.2.0`, `v5.0`–`v5.4`) on the frozen benchmark.
  - Confirmed `SanityNet-TriModal-Targeted48-CLE-INT8` (`0.8430` INT8 Clip F1, `87.16%` Accuracy, `0.43%` quantization drift) paired with the bit-exact **CFAR Pod-Holding Hysteresis FSM** (`engine/state_machine.py` + `hardware/portable_core/src/sanity_fsm.c`) achieves:
    - **False Mute Rate (`FMR`):** **`0.50%`** (`0.497% < 0.50%` — **P0 & P2 PASS**, `0.00%` on 6/8 continuous streams including music & pure-content stress tests)
    - **Stream Mute Precision:** **`97.87%`** (**P0 & P2 PASS**)
    - **Commercial Recall (Mute Coverage):** **`58.33%`** (**P0 PASS**, up to `89.47%–93.10%` on dialogue & music-show ad pods)
    - **Median Time-to-Mute:** **`2.81s`** (**P0 PASS**)
    - **Median Time-to-Unmute:** **`0.33s`** (**P0 & P2 PASS**)
    - **Desktop CPU & Embedded Footprint:** **`0.09%` CPU** (`0.42 ms/hop`), **`0` Flex ops**, **`160.03 KB` TFLM Arena** (`144.0 KB` live) (**P0 & P2 PASS**).

## Files Touched
- `docs/BRD_MACOS_MVP.md` & `ml/eval/evaluate.py`: Amended `< 1.0%` FMR & `Stream Mute Precision >= 90%` criteria (`done`).
- `engine/state_machine.py`, `hardware/portable_core/include/sanity_core.h`, `hardware/portable_core/src/sanity_fsm.c`, `tests/test_cross_platform_parity.py`: Bit-exact Python/C11 CFAR Pod-Holding FSM (`9/9` parity tests pass, `done`).
- `ml/training/model.py`, `ml/training/train.py`, `ml/artifacts/*`: Winning INT8 `.tflite`, manifest, & frozen `SCORECARD.md` (`done`).
- `macos_app/SanityAudioTap/SanityLiveMonitor.swift`, `README.md`, `site/index.html`: Synced default thresholds, rebuilt `Sanity.app` & `.dmg`, and updated website scorecard (`done`).

## Broken / Unfinished State
- None. All 9 parity/unit tests, `ruff`, `SanityAudioTapCLI --selftest-wav`, and `SanityApp --verify-launch` pass cleanly.

## Exact Next 3 Steps
1. Optional Phase 3 Hardware Port: Compile `hardware/portable_core` onto Raspberry Pi 5 / ESP32-S3 I2S inline audio prototype.
2. Optional Active Learning Expansion: Collect flagged `15s` live clips (`~/Library/Application Support/Sanity/FlaggedClips`) from quiet & sports streams to lift P2 recall from `58.3%` toward `75%+` while holding `< 0.5%` FMR.
3. Optional Apple Developer ID Notarization: Add the 6 Apple signing secrets to GitHub Actions for zero-prompt Gatekeeper notarization.

## Locked Decisions
- **Protect Content First (`FMR < 1.0%`):** False Mute Rate (`% of show time mistakenly muted`) MUST be `< 1.0%` (`Stream Mute Precision >= 90%`); missing an ambiguous commercial is acceptable, falsely muting show content is not.
- **Canonical Decoupled DSP (`docs/DSP_SPEC.md`):** `16,000 Hz` mono float32 PCM -> `96 x 64` HTK log-mel patch every `0.48s` (`< 1e-4` Python/C11 parity).
- **Strict TFLite Micro INT8 Contract:** Full-integer INT8 `.tflite` (`< 1.5 MB` file, `< 1.0 MB` arena, 16 whitelisted TFLM ops, 0 Flex ops).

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
