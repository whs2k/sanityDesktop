# Sanity — Execution Checkpoint

## Current Milestone & Active Task
- **Amended BRD for `< 1.0%` False Mute Rate & Stream Mute Precision (`>= 90%`); Active Task = Train `v5.2` Content-Protected-56 CLE INT8 Model:**
  - Discovered from `v3.2.0` (`43e1a6f`) category breakdown that `music_hard_neg` (`100%`), `podcast_news` (`100%`), and `speech_dialogue` (`95.5%`) were already near-perfect, while `8/10` false positives were `movies_tv` due to `v3.2.0`'s asymmetric quiet-volume augmentation (`force_quiet` previously applied *only* to commercials).
  - Built `SanityNet v5.2` directly on `v3.2.0`'s `0.8430`-F1 / `0.43%`-drift base with:
    1. Class-symmetric quiet + normal gain augmentation (`force_quiet` applied identically to both content and commercials).
    2. 56 targeted AudioSet classes (`16` Ad-Positive + `16` Music-Inhibitory + `16` Movie/TV-Inhibitory + `8` Sports-Inhibitory).
    3. Content-first asymmetric weighting (`0.40` pos / `0.60` neg, `3.2x` `movies_tv`, `2.4x` `sports`, `2.2x` `music_hard_neg`, `lam_fp=0.65`) + incremental disk checkpointing (`v5_2_backbone_best.weights.h5`, `v5_2_head_best.weights.h5`, `--resume`).

## Files Touched
- `docs/BRD_MACOS_MVP.md` & `ml/eval/evaluate.py`: Amended `< 1.0%` FMR & `Stream Mute Precision >= 90%` criteria (`done`).
- `ml/training/model.py` & `ml/training/train.py`: `v5.2` Content-Protected-56 CLE INT8 trainer (`done`, training now).

## Broken / Unfinished State
- None in code; `v5.2` training (`--resume` supported), `< 1.0%` FMR FSM calibration, frozen scorecard verification, and `Sanity.app` / `.dmg` / website update remain.

## Exact Next 3 Steps
1. **Finish `v5.2` Training (`.venv/bin/python -m ml.training.train`):** If interrupted mid-run, resume via `.venv/bin/python -m ml.training.train --resume`.
2. **Calibrate High-Precision `< 1.0%` FMR FSM (`engine/state_machine.py`, `hardware/portable_core/src/sanity_fsm.c`):** Calibrate FSM hysteresis for `< 1.0%` FMR and `>= 90%` Stream Mute Precision, verify `pytest -v` (`9/9` C11/Python parity tests), and commit backup.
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
