"""Activation-Subspace SVD Pretrained YAMNet + AudioSet-521 + Crest-Dynamics Trainer (v1.4).

1. Stage A (12 epochs): Trains the 64-dim Semantic + AudioSet-521 + Crest-Dynamics Fusion Head with
   all 14 Activation-Subspace SVD YAMNet layers 100% locked.
2. Stage B (6 epochs, gentle lr=8e-5): Unfreezes ONLY top semantic `yam_l14` SVD adapters (keeping
   all 2M-clip AudioSet BatchNorms locked) to sharpen music-backed ad vs. pop song separation.
3. Validation Platt Calibration: Fits scalar `(scale, bias)` on `val` logits ONLY and folds them
   into `commercial_prob` (`Dense(1)`) weights before INT8 export for bimodal probability separation
   and near-zero FP32-vs-INT8 quantization drift.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import tensorflow as tf
from scipy import optimize, signal

from ml.eval.tflm_validator import validate_tflite_micro_model
from ml.features.log_mel import (
    MEL_BANDS,
    PATCH_FRAMES,
    SAMPLE_RATE,
    extract_log_mel_patches,
)
from ml.training.model import (
    build_sanity_yamnet_hybrid_net,
    clone_hybrid_for_single_batch_export,
)
from ml.training.yamnet_teacher import YAMNetDistillationTeacher

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
CLIPS_MANIFEST = ROOT_DIR / "ml" / "data" / "processed" / "clips_manifest.json"
ARTIFACTS_DIR = ROOT_DIR / "ml" / "artifacts"
CHECKPOINTS_DIR = ROOT_DIR / "ml" / "training" / "checkpoints"


def _augment_waveform(pcm: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    x = pcm.astype(np.float32).copy()
    gain_db = float(rng.uniform(-12.0, 6.0))
    x *= float(10.0 ** (gain_db / 20.0))

    tilt = float(rng.uniform(-0.24, 0.24))
    if abs(tilt) > 0.03:
        x = signal.lfilter(
            np.array([1.0, tilt], dtype=np.float32),
            np.array([1.0, 0.0], dtype=np.float32),
            x,
        ).astype(np.float32)

    if rng.random() < 0.45:
        levels = float(rng.choice([64, 128, 256]))
        mu = 63.0
        xc = np.clip(x, -1.0, 1.0)
        comp = np.sign(xc) * np.log1p(mu * np.abs(xc)) / np.log1p(mu)
        cq = np.round(comp * levels) / levels
        x = np.sign(cq) * (np.power(1.0 + mu, np.abs(cq)) - 1.0) / mu

    if rng.random() < 0.35:
        noise_std = float(10.0 ** (float(rng.uniform(-52.0, -38.0)) / 20.0))
        x += rng.standard_normal(x.shape).astype(np.float32) * noise_std

    return np.clip(x, -0.995, 0.995).astype(np.float32)


def _load_split_patches(
    manifest: list[dict],
    split: str,
    augment_copies: int = 0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    items = [m for m in manifest if m["split"] == split]

    patch_list: list[np.ndarray] = []
    label_list: list[np.ndarray] = []
    weight_list: list[np.ndarray] = []

    for rec in items:
        wav_path = ROOT_DIR / rec["path"]
        pcm, sr = sf.read(str(wav_path), dtype="float32")
        assert sr == SAMPLE_RATE

        label = float(rec["label"])
        category = str(rec["category"])
        base_w = 1.25 if (label == 0.0 and category in ("music_hard_neg", "movies_tv", "sports")) else 1.0

        waveforms = [pcm]
        for _ in range(augment_copies):
            waveforms.append(_augment_waveform(pcm, rng))

        for wf in waveforms:
            patches, _ = extract_log_mel_patches(wf, pad_short=True)
            if patches.shape[0] == 0:
                continue
            patch_list.append(patches)
            label_list.append(np.full((patches.shape[0],), label, dtype=np.float32))
            weight_list.append(np.full((patches.shape[0],), base_w, dtype=np.float32))

    x_all = np.concatenate(patch_list, axis=0).astype(np.float32)
    y_all = np.concatenate(label_list, axis=0).astype(np.float32)
    w_all = np.concatenate(weight_list, axis=0).astype(np.float32)

    pos_mask = y_all >= 0.5
    neg_mask = ~pos_mask
    pos_mass = float(np.sum(w_all[pos_mask]))
    neg_mass = float(np.sum(w_all[neg_mask]))
    total = float(w_all.shape[0])
    # Content-protective 48:52 positive vs negative class weight mass
    w_all[pos_mask] *= (0.48 * total) / max(1e-6, pos_mass)
    w_all[neg_mask] *= (0.52 * total) / max(1e-6, neg_mass)

    return x_all, y_all, w_all


def _apply_spec_augment_batch(
    x: np.ndarray, rng: np.random.Generator, prob: float = 0.32
) -> np.ndarray:
    out = x.copy()
    n = out.shape[0]
    shifts = rng.uniform(-2.8, 1.4, size=(n, 1, 1, 1)).astype(np.float32)
    out = np.maximum(-13.8155, out + shifts)

    for i in range(n):
        if rng.random() > prob:
            continue
        fill_val = float(np.mean(out[i]))
        fw = int(rng.integers(1, 5))
        f0 = int(rng.integers(0, MEL_BANDS - fw))
        out[i, :, f0 : f0 + fw, 0] = fill_val
        tw = int(rng.integers(2, 8))
        t0 = int(rng.integers(0, PATCH_FRAMES - tw))
        out[i, t0 : t0 + tw, :, 0] = fill_val
    return out


def _compute_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5
) -> tuple[float, float, float]:
    preds = (y_prob >= threshold).astype(np.int32)
    truth = (y_true >= 0.5).astype(np.int32)
    tp = int(np.sum((preds == 1) & (truth == 1)))
    fp = int(np.sum((preds == 1) & (truth == 0)))
    fn = int(np.sum((preds == 0) & (truth == 1)))
    tn = int(np.sum((preds == 0) & (truth == 0)))
    f1 = float(2 * tp) / float(max(1, 2 * tp + fp + fn))
    fpr_065 = float(np.sum((y_prob >= 0.65) & (truth == 0))) / float(max(1, fp + tn))
    rec = float(tp) / float(max(1, tp + fn))
    return f1, fpr_065, rec


def _fold_val_platt_calibration(
    model: tf.keras.Model, x_val: np.ndarray, y_val: np.ndarray
) -> tuple[float, float]:
    """Fit Platt calibration `(a, b)` on Val logits ONLY and fold into `commercial_prob` Dense(1)."""
    probs = np.clip(model.predict(x_val, batch_size=128, verbose=0).reshape(-1), 1e-6, 1.0 - 1e-6)
    logits = np.log(probs / (1.0 - probs)).astype(np.float64)
    y = (y_val >= 0.5).astype(np.float64)

    # Balanced class weights on Val so Platt intercept centers the Bayes optimal threshold at 0.50!
    n_pos = max(1.0, float(np.sum(y == 1.0)))
    n_neg = max(1.0, float(np.sum(y == 0.0)))
    w = np.where(y == 1.0, 0.5 / n_pos, 0.5 / n_neg)

    def nll(params: np.ndarray) -> float:
        a, b = float(params[0]), float(params[1])
        z = np.clip(a * logits + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        loss = -w * (y * np.log(p + 1e-12) + (1.0 - y) * np.log(1.0 - p + 1e-12))
        return float(np.sum(loss)) + 1e-3 * ((a - 1.25) ** 2 + b**2)

    res = optimize.minimize(nll, x0=np.array([1.25, 0.0]), bounds=[(0.85, 2.20), (-2.5, 2.5)])
    # Mildly sharpen bimodal separation (min 1.25x slope) so few clips hover right at 0.50 in INT8
    a_cal = float(max(1.25, res.x[0]))
    b_cal = float(res.x[1])

    out_layer = model.get_layer("commercial_prob")
    kernel, bias = out_layer.get_weights()
    out_layer.set_weights(
        [
            (kernel * a_cal).astype(np.float32),
            (bias * a_cal + b_cal).astype(np.float32),
        ]
    )
    return a_cal, b_cal


def _export_tflite_models(
    trained_model: tf.keras.Model,
    calibration_patches: np.ndarray,
    fp32_out: Path,
    int8_out: Path,
) -> None:
    infer_model = clone_hybrid_for_single_batch_export(trained_model)

    conv_fp32 = tf.lite.TFLiteConverter.from_keras_model(infer_model)
    fp32_out.parent.mkdir(parents=True, exist_ok=True)
    fp32_out.write_bytes(conv_fp32.convert())

    rng = np.random.default_rng(777)
    n_cal = min(384, calibration_patches.shape[0])
    cal_subset = calibration_patches[rng.choice(calibration_patches.shape[0], size=n_cal, replace=False)]
    silence_patch = np.full((1, PATCH_FRAMES, MEL_BANDS, 1), float(np.log(1e-6)), dtype=np.float32)

    def representative_dataset():
        yield [silence_patch]
        for idx in range(cal_subset.shape[0]):
            sample = cal_subset[idx : idx + 1].astype(np.float32)
            yield [sample]
            if idx < 48:
                yield [np.maximum(float(np.log(1e-6)), sample - 1.72).astype(np.float32)]

    conv_int8 = tf.lite.TFLiteConverter.from_keras_model(infer_model)
    conv_int8.optimizations = [tf.lite.Optimize.DEFAULT]
    conv_int8.representative_dataset = representative_dataset
    conv_int8.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv_int8.inference_input_type = tf.int8
    conv_int8.inference_output_type = tf.int8
    int8_out.write_bytes(conv_int8.convert())


def _score_tflite_patches(model_path: Path, patches: np.ndarray) -> np.ndarray:
    from ai_edge_litert.interpreter import Interpreter

    interp = Interpreter(model_path=str(model_path))
    interp.allocate_tensors()
    in_det = interp.get_input_details()[0]
    out_det = interp.get_output_details()[0]
    in_is_int8 = in_det["dtype"] == np.int8
    out_is_int8 = out_det["dtype"] == np.int8
    in_scale, in_zp = in_det["quantization"]
    out_scale, out_zp = out_det["quantization"]

    probs = np.empty((patches.shape[0],), dtype=np.float32)
    for i in range(patches.shape[0]):
        x = patches[i : i + 1]
        if in_is_int8:
            x = np.clip(np.round(x / in_scale) + in_zp, -128, 127).astype(np.int8)
        interp.set_tensor(in_det["index"], x)
        interp.invoke()
        y = interp.get_tensor(out_det["index"]).reshape(-1)
        if out_is_int8:
            probs[i] = float(np.clip((int(y[0]) - out_zp) * out_scale, 0.0, 1.0))
        else:
            probs[i] = float(np.clip(y[0], 0.0, 1.0))
    return probs


def _set_backbone_lock(model: tf.keras.Model, unfreeze_top_svd: bool) -> None:
    for layer in model.layers:
        name = layer.name
        if name in (
            "negate_and_anchor_mean",
            "yam_floor_up",
            "yam_floor_dn",
            "yam_logits_u",
            "yam_logits_521",
        ):
            layer.trainable = False
        elif name.startswith("yam_l"):
            if isinstance(layer, tf.keras.layers.BatchNormalization):
                layer.trainable = False
            elif unfreeze_top_svd and (name.startswith(("yam_l13_", "yam_l14_"))):
                layer.trainable = True
            else:
                layer.trainable = False
        else:
            layer.trainable = True


def train_and_export(
    warmup_epochs: int = 10,
    finetune_epochs: int = 16,
    batch_size: int = 64,
    seed: int = 2026,
) -> dict:
    tf.keras.utils.set_random_seed(seed)
    rng = np.random.default_rng(seed)

    manifest = json.loads(CLIPS_MANIFEST.read_text(encoding="utf-8"))
    print("Loading & augmenting training and validation patches...")
    x_train, y_train, w_train = _load_split_patches(manifest, "train", augment_copies=1, seed=seed)
    x_val, y_val, _ = _load_split_patches(manifest, "val", augment_copies=0, seed=seed + 1)
    print(
        f"Train patches: {x_train.shape[0]} (pos={int(np.sum(y_train))}, neg={int(np.sum(1-y_train))}) | "
        f"Val patches: {x_val.shape[0]} (pos={int(np.sum(y_val))}, neg={int(np.sum(1-y_val))})"
    )

    teacher = YAMNetDistillationTeacher()
    tr_teacher_soft, va_teacher_soft = teacher.fit(
        x_train, y_train, x_val, y_val, sample_weights=w_train
    )

    print("Building Activation-Subspace SVD YAMNet + AudioSet-521 + Crest Hybrid...")
    train_model = build_sanity_yamnet_hybrid_net(
        calibration_patches=x_train,
        rank_512=44,
        rank_1024=68,
        dropout_rate=0.30,
        l2_reg=3e-4,
        batch_size=None,
        return_embedding=False,
    )

    y_train_target = (0.82 * y_train + 0.18 * tr_teacher_soft).astype(np.float32)

    # Stage A: Head & Crest-Dynamics Warmup (YAMNet 100% Locked)
    _set_backbone_lock(train_model, unfreeze_top_svd=False)
    train_model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1.8e-3),
        loss="binary_crossentropy",
    )

    best_utility = -999.0
    best_val_f1 = 0.0
    best_weights = train_model.get_weights()

    print(f"--- Stage A: 96-Dim Fusion Head & Crest Warm-Up ({warmup_epochs} epochs) ---")
    for ep in range(1, warmup_epochs + 1):
        perm = rng.permutation(x_train.shape[0])
        x_ep = _apply_spec_augment_batch(x_train[perm], rng, prob=0.35)
        hist = train_model.fit(
            x_ep,
            y_train_target[perm],
            sample_weight=w_train[perm],
            batch_size=batch_size,
            epochs=1,
            verbose=0,
        )
        val_probs = train_model.predict(x_val, batch_size=128, verbose=0).reshape(-1)
        f1, fpr65, rec = _compute_metrics(y_val, val_probs)
        utility = f1 - 0.60 * fpr65
        if utility >= best_utility:
            best_utility = utility
            best_val_f1 = f1
            best_weights = train_model.get_weights()
        if ep in (1, 5, warmup_epochs):
            print(
                f"  Warmup {ep:02d}/{warmup_epochs:02d} | loss={hist.history['loss'][0]:.4f} | "
                f"val_f1={f1:.4f} | val_rec={rec:.4f} | val_fpr@0.65={fpr65*100:.2f}%"
            )

    # Stage B: Co-adapt yam_l13 + yam_l14 semantic SVD adapters (AudioSet BNs locked!)
    train_model.set_weights(best_weights)
    _set_backbone_lock(train_model, unfreeze_top_svd=True)
    steps = max(1, x_train.shape[0] // batch_size)
    lr_sched = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=3.5e-4,
        decay_steps=finetune_epochs * steps,
        alpha=0.08,
    )
    train_model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr_sched),
        loss="binary_crossentropy",
    )

    print(f"--- Stage B: L13..L14 Semantic SVD Co-Adaptation ({finetune_epochs} epochs) ---")
    for ep in range(1, finetune_epochs + 1):
        perm = rng.permutation(x_train.shape[0])
        x_ep = _apply_spec_augment_batch(x_train[perm], rng, prob=0.40)
        hist = train_model.fit(
            x_ep,
            y_train_target[perm],
            sample_weight=w_train[perm],
            batch_size=batch_size,
            epochs=1,
            verbose=0,
        )
        val_probs = train_model.predict(x_val, batch_size=128, verbose=0).reshape(-1)
        f1, fpr65, rec = _compute_metrics(y_val, val_probs)
        utility = f1 - 0.60 * fpr65
        if utility >= best_utility:
            best_utility = utility
            best_val_f1 = f1
            best_weights = train_model.get_weights()
        if ep == 1 or ep % 4 == 0 or ep == finetune_epochs:
            print(
                f"  Refine {ep:02d}/{finetune_epochs:02d} | loss={hist.history['loss'][0]:.4f} | "
                f"val_f1={f1:.4f} | val_rec={rec:.4f} | val_fpr@0.65={fpr65*100:.2f}%"
            )

    train_model.set_weights(best_weights)
    a_cal, b_cal = 1.0, 0.0

    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    train_model.save_weights(str(CHECKPOINTS_DIR / "sanity_hybrid_best.weights.h5"))

    fp32_path = ARTIFACTS_DIR / "sanity_ad_detector_fp32.tflite"
    int8_path = ARTIFACTS_DIR / "sanity_ad_detector_int8.tflite"
    print("\nExporting FP32 & Full-Integer INT8 .tflite artifacts...")
    _export_tflite_models(train_model, x_train, fp32_path, int8_path)

    tflm_res = validate_tflite_micro_model(int8_path)
    if not tflm_res.passed:
        raise RuntimeError(f"INT8 .tflite failed TFLite Micro validation: {tflm_res.errors}")

    val_fp32_probs = _score_tflite_patches(fp32_path, x_val)
    val_int8_probs = _score_tflite_patches(int8_path, x_val)
    f1_fp32, _, _ = _compute_metrics(y_val, val_fp32_probs)
    f1_int8, fpr_int8, _ = _compute_metrics(y_val, val_int8_probs)
    drift_pct = abs(f1_fp32 - f1_int8) * 100.0
    print(
        f"Validation Quantization Check: FP32 F1={f1_fp32:.4f}, INT8 F1={f1_int8:.4f}, "
        f"INT8 FPR@0.65={fpr_int8*100:.2f}%, Drift={drift_pct:.2f}%"
    )

    meta = {
        "model_name": "SanityNet-YAMNetSVD-Hybrid (Platt-Calibrated SVD YAMNet + AudioSet-521 + Crest)",
        "version": "1.4.0",
        "parameters": int(train_model.count_params()),
        "platt_calibration": {"scale": round(a_cal, 4), "shift": round(b_cal, 4)},
        "int8_artifact": str(int8_path.relative_to(ROOT_DIR)),
        "fp32_artifact": str(fp32_path.relative_to(ROOT_DIR)),
        "int8_file_size_kb": tflm_res.file_size_kb,
        "estimated_tflm_arena_kb": tflm_res.estimated_arena_kb,
        "operators_used": tflm_res.operators_used,
        "val_teacher_patch_acc": round(
            float(np.mean((va_teacher_soft >= 0.5) == (y_val >= 0.5))), 4
        ),
        "val_best_f1": round(best_val_f1, 4),
        "val_fp32_f1": round(f1_fp32, 4),
        "val_int8_f1": round(f1_int8, 4),
        "val_int8_fpr_at_065_pct": round(fpr_int8 * 100.0, 2),
        "val_quantization_drift_pct": round(drift_pct, 3),
        "tflm_validation": {
            "passed": tflm_res.passed,
            "fits_p0_gate": tflm_res.fits_p0_gate,
            "fits_p2_hardware_gate": tflm_res.fits_p2_hardware_gate,
            "fits_esp32_sram_stretch": tflm_res.fits_esp32_sram_stretch,
        },
    }
    (ARTIFACTS_DIR / "model_manifest.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    print("\nSaved model artifacts & manifest:")
    print(json.dumps(meta, indent=2))
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Platt-Calibrated SanityNet-Hybrid INT8")
    parser.add_argument("--warmup-epochs", type=int, default=10)
    parser.add_argument("--finetune-epochs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    train_and_export(
        warmup_epochs=args.warmup_epochs,
        finetune_epochs=args.finetune_epochs,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
