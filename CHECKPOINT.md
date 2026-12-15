# Sanity — Execution Checkpoint

## Current Milestone & Active Task
- **Amended BRD for `< 1.0%` False Mute Rate & Stream Mute Precision (`>= 90%`); Active Task = Design & Train `v5.0` Ultra-Low-FMR Asymmetric CLE INT8 Model:**
  - Updated `docs/BRD_MACOS_MVP.md` and `ml/eval/evaluate.py` with the amended **Protect Show Audio First** criteria: `False Mute Rate < 1.0%` (P0) / `< 0.5%` (P2) and explicit `Stream Mute Precision >= 90.0%` (P0) / `>= 95.0%` (P2).
  - Next: Implement `SanityNet v5.0` (`ml/training/model.py`, `ml/training/train.py`) combining `v3.2.0`'s zero-cancellation `0.43%`-drift CLE `YAMNet` backbone (`0.8430` INT8 Clip F1) with Asymmetric False-Positive Focal Penalty, Hard-Negative Content Mining across all 5 genres (`music_hard_neg`, `movies_tv`, `sports`, `podcast_news`, `speech_dialogue`), and `Val`-calibrated High-Precision FSM (`FMR < 1.0%`).

## Files Touched
- `docs/BRD_MACOS_MVP.md`: Amended Section 4 criteria (`FMR < 1.0%` P0 / `< 0.5%` P2 + `Stream Mute Precision >= 90%`) (`done`).
- `ml/eval/evaluate.py`: Added `stream_mute_precision_pct` and `< 1.0%` FMR gate evaluation (`done`).

## Broken / Unfinished State
- None in code; `v5.0` Ultra-Low-FMR trainer implementation, INT8 training, `Val` FSM calibration, and frozen scorecard verification are next.

## Exact Next 3 Steps
1. **Implement & Checkpoint `v5.0` Ultra-Low-FMR Asymmetric Focal Trainer (`ml/training/model.py`, `ml/training/train.py`):** Build on `v3.2.0`'s proven zero-cancellation CLE architecture (`0.43%` INT8 drift), adding asymmetric FP focal loss (`alpha_neg` hard-negative cubic penalty `(p)^2.5` on content clips!) + 2-stage hard-negative mining + Deming-unbiased INT8 logit calibration, then commit pre-training backup.
2. **Train `v5.0` INT8 Model & Calibrate High-Precision FSM on 5-Genre `Val` Streams (`engine/state_machine.py`, `hardware/portable_core/src/sanity_fsm.c`):** Run `python -m ml.training.train` (with epoch-by-epoch checkpoint saving), calibrate FSM on `Val` continuous streams for `Val FMR < 0.5%` & `Mute Precision >= 95%`, and commit backup.
3. **Evaluate Frozen Scorecard, Rebuild `Sanity.app` / `.dmg` / Website Scorecard, & Push (`ml/eval/evaluate.py`, `macos_app/`, `site/`):** Verify `FMR < 1.0%` and `9/9` C11 parity tests, rebuild `Sanity.app` & `.dmg`, update `README.md` + `site/index.html` scorecard with the new `< 1%` FMR & Mute Precision metrics, and commit/push.

## Locked Decisions
- **Protect Content First (`FMR < 1.0%`):** False Mute Rate (`% of show time mistakenly muted`) MUST be `< 1.0%` (`Stream Mute Precision >= 90%`); missing an ambiguous commercial is acceptable, falsely muting show content is not.
- **Canonical Decoupled DSP (`docs/DSP_SPEC.md`):** `16,000 Hz` mono float32 PCM -> `96 x 64` HTK log-mel patch every `0.48s` (`< 1e-4` Python/C11 parity).
- **Strict TFLite Micro INT8 Contract:** Full-integer INT8 `.tflite` (`< 1.5 MB` file, `< 1.0 MB` arena, 16 whitelisted TFLM ops, 0 Flex ops).
- **Frozen Test Hygiene:** `ml/data/manifests/frozen_test_manifest.json` must never be modified or used for hyperparameter/threshold selection (calibrate strictly on `split == "val"`).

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
