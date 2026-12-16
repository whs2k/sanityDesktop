# Sanity — Execution Checkpoint

## Current Milestone & Active Task
- **Amended BRD for `< 1.0%` False Mute Rate & Stream Mute Precision (`>= 90%`); Active Task = Train `v5.4` Loudness-Aligned Content-Protected-56 CLE INT8 Model + Pod-Holding FSM:**
  - Uncovered two root causes during `v5.3` evaluation:
    1. Attenuating content clips (`force_quiet` on `label == 0`) shifted `Train` content down to `-30 dBFS` while `Test` content sits at `-18 dBFS`, inflating content false positives (`33 FP` vs `v3.2.0`'s `10 FP`). Restoring loudness-aligned commercial attenuation (`force_quiet` ONLY on `label == 1.0` at `p=0.80`) aligns commercial RMS with content RMS while adding 56 AudioSet classes (`8` dedicated Sports inhibitors) and `0.435 / 0.565` content-protective BCE.
    2. In the FSM, `max_playback_stop_silence_s = 5.0s` held mute across 5s of post-ad digital silence (`stream_04`), and `t_mute - 0.12` premature unlatch cut off ad pods mid-commercial. Capping inter-ad silence bridge to `1.44s`, adding stream-attach warmup + `-35 dBFS` room-hiss gate, and holding ad pods until true content return (`macro_mean < 0.375` or `2` hops `<= 0.28`) already cut `v3.2.0` FMR to `0.71%` with `96.70%` Stream Mute Precision and `53.27%`–`60.18%` Commercial Recall (`0.80s` TTU).
  - Incremental weights checkpoints saved to `ml/training/checkpoints/v5_4_backbone_best.weights.h5`, `v5_4_head_best.weights.h5`, and `v5_4_training_state.json`.

## Files Touched
- `docs/BRD_MACOS_MVP.md` & `ml/eval/evaluate.py`: Amended `< 1.0%` FMR & `Stream Mute Precision >= 90%` criteria (`done`).
- `ml/training/model.py` & `ml/training/train.py`: `v5.3` Symmetric-BCE-56 CLE INT8 trainer (`done`, training now via `--resume`).

## Broken / Unfinished State
- None in code; `v5.3` head training (`--resume` from `v5_2_backbone_best.weights.h5`), `< 1.0%` FMR Pod-Holding FSM calibration, frozen scorecard verification, and `Sanity.app` / `.dmg` / website update remain.

## Exact Next 3 Steps
1. **Finish `v5.3` Head Training (`.venv/bin/python -m ml.training.train --resume`):** Saves `v5_3_head_best.weights.h5` and exports `ml/artifacts/sanity_ad_detector_int8.tflite`.
2. **Calibrate Pod-Holding `< 1.0%` FMR FSM (`engine/state_machine.py`, `hardware/portable_core/src/sanity_fsm.c`):** Calibrate strict onset + pod-sustained hold + fast true-content unmute (`FMR < 1.0%`, `Stream Mute Precision >= 90%`), verify `pytest -v` (`9/9` C11/Python parity tests), and commit backup.
3. **Evaluate Frozen Scorecard, Rebuild `Sanity.app` / `.dmg` / Website, & Push (`ml/eval/evaluate.py`, `macos_app/`, `site/`):** Package updated `Sanity.app` & `.dmg`, update `README.md` + `site/index.html` scorecard with `< 1%` FMR & Mute Precision metrics, mark `MILESTONE COMPLETE`, and push.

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
