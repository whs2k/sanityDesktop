# Sanity — Execution Checkpoint

## Current Milestone & Active Task
- **Amended BRD for `< 1.0%` False Mute Rate & Stream Mute Precision (`>= 90%`); Active Task = Train `v5.0` Ultra-Low-FMR OHEM 2-Layer `ReLU6` CLE INT8 Model:**
  - Amended `docs/BRD_MACOS_MVP.md` and `ml/eval/evaluate.py` (`c6e149c`) for `FMR < 1.0%` (P0) / `< 0.5%` (P2) and `Stream Mute Precision >= 90%` (P0) / `>= 95%` (P2).
  - Implemented `SanityNet v5.0` (`ml/training/model.py`, `ml/training/train.py`):
    - Exact BN-folded `YAMNet L1..L8` + `L9..L14` (`r=36/78`, `< 1.45 MB` INT8 `.tflite`, `160 KB` Arena, 8 TFLM ops, 0 Flex ops).
    - Gain-invariant 32-band temporal peak-minus-mean spectral modulation branch (`mod_bands_32`) + Crest-Factor DS-CNN + AudioSet-48 `ReLU6(z + 3.0)` + 2-Layer `ReLU6` (`48 -> 24 -> 1`) head (validated `+11.0%` Val F1 jump and `0.11%` Val patch FPR in prototype).
    - 100% class-symmetric volume augmentation (`[-11.5, +5.0] dB`), Asymmetric False-Positive Focal penalty (`lam_fp = 1.05`), 2-pass Online Hard-Negative Mining (`p > 0.28`), and epoch-by-epoch recoverable disk checkpoints (`v5_backbone_best.weights.h5`, `v5_head_best.weights.h5`, `v5_training_state.json`, `--resume`).

## Files Touched
- `docs/BRD_MACOS_MVP.md` & `ml/eval/evaluate.py`: Amended `< 1.0%` FMR & `Stream Mute Precision >= 90%` criteria (`done`).
- `ml/training/model.py` & `ml/training/train.py`: `v5.0` Ultra-Low-FMR OHEM 2-Layer `ReLU6` CLE INT8 trainer (`done`, launching training now).

## Broken / Unfinished State
- None in code; `v5.0` training (`--resume` supported), `Val` high-precision FSM calibration, frozen scorecard evaluation, and `Sanity.app` / `.dmg` / website update are running next.

## Exact Next 3 Steps
1. **Run `v5.0` Training (`.venv/bin/python -m ml.training.train`):** If interrupted mid-run, resume with `.venv/bin/python -m ml.training.train --resume`.
2. **Calibrate High-Precision FSM on 21 `Val` Continuous Streams (`engine/state_machine.py`, `hardware/portable_core/src/sanity_fsm.c`):** Select `(t_mute, t_unmute, n_mute)` strictly on `Val` streams targeting `Val FMR < 0.5%` and `Mute Precision >= 95%`, rebuild C11 core, run `pytest -v`, and commit backup.
3. **Evaluate Frozen Scorecard, Rebuild `Sanity.app` / `.dmg` / Website, & Push (`ml/eval/evaluate.py`, `macos_app/`, `site/`):** Run `python -m ml.eval.evaluate`, package `Sanity.app` & `.dmg`, update `README.md` + `site/index.html` scorecard with the new `< 1%` FMR & Mute Precision results, commit, and push.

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
