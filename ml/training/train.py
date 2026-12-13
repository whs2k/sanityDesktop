"""Full 28-Layer CLE YAMNet + AudioSet-32 + Crest-Dynamics INT8 Trainer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import tensorflow as tf
from scipy import signal

from ml.eval.tflm_validator import validate_tflite_micro_model
from ml.features.log_mel import (
    SAMPLE_RATE,
    extract_log_mel_patches,
)
from ml.training.model import (
    build_bn_folded_distillable_yamnet,
    build_equalized_export_model,
    build_joint_classifier_graph,
)
from ml.training.yamnet_teacher import build_mel_input_yamnet

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
CLIPS_MANIFEST = ROOT_DIR / "ml" / "data" / "processed" / "clips_manifest.json"
ARTIFACTS_DIR = ROOT_DIR / "ml" / "artifacts"
CHECKPOINTS_DIR = ROOT_DIR / "ml" / "training" / "checkpoints"


def _augment_waveform(pcm: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    x = pcm.astype(np.float32).copy()
    gain_db = float(rng.uniform(-11.0, 5.0))
    x *= float(10.0 ** (gain_db / 20.0))

    tilt = float(rng.uniform(-0.22, 0.22))
    if abs(tilt) > 0.03:
        x = signal.lfilter(
            np.array([1.0, tilt], dtype=np.float32),
            np.array([1.0, 0.0], dtype=np.float32),
            x,
        ).astype(np.float32)

    if rng.random() < 0.40:
        levels = float(rng.choice([64, 128, 256]))
        mu = 63.0
        xc = np.clip(x, -1.0, 1.0)
        comp = np.sign(xc) * np.log1p(mu * np.abs(xc)) / np.log1p(mu)
        cq = np.round(comp * levels) / levels
        x = np.sign(cq) * (np.power(1.0 + mu, np.abs(cq)) - 1.0) / mu

    if rng.random() < 0.30:
        noise_std = float(10.0 ** (float(rng.uniform(-52.0, -39.0)) / 20.0))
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
        base_w = (
            1.55
            if (label == 0.0 and category in ("music_hard_neg", "movies_tv", "sports"))
            else 1.0
        )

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
    # Asymmetric content protection: weight negatives slightly above positives to crush FMR < 1.5%
    w_all[pos_mask] *= (0.45 * total) / max(1e-6, pos_mass)
    w_all[neg_mask] *= (0.55 * total) / max(1e-6, neg_mass)

    return x_all, y_all, w_all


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
    fpr_070 = float(np.sum((y_prob >= 0.70) & (truth == 0))) / float(max(1, fp + tn))
    rec = float(tp) / float(max(1, tp + fn))
    return f1, fpr_070, rec


def _convert_int8_bytes(export_model: tf.keras.Model, cal_subset: np.ndarray) -> bytes:
    def representative_dataset():
        for idx in range(cal_subset.shape[0]):
            sample = cal_subset[idx : idx + 1].astype(np.float32)
            yield [sample]
            if idx < 48:
                yield [np.maximum(float(np.log(1e-6)), sample - 1.35).astype(np.float32)]

    conv_int8 = tf.lite.TFLiteConverter.from_keras_model(export_model)
    conv_int8.optimizations = [tf.lite.Optimize.DEFAULT]
    conv_int8.representative_dataset = representative_dataset
    conv_int8.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv_int8.inference_input_type = tf.int8
    conv_int8.inference_output_type = tf.int8
    return conv_int8.convert()


def _export_tflite_models(
    export_model: tf.keras.Model,
    calibration_patches: np.ndarray,
    fp32_out: Path,
    int8_out: Path,
) -> None:
    conv_fp32 = tf.lite.TFLiteConverter.from_keras_model(export_model)
    fp32_out.parent.mkdir(parents=True, exist_ok=True)
    fp32_out.write_bytes(conv_fp32.convert())

    rng = np.random.default_rng(777)
    n_cal = min(400, calibration_patches.shape[0])
    cal_subset = calibration_patches[
        rng.choice(calibration_patches.shape[0], size=n_cal, replace=False)
    ]

    # Pass 1 INT8 conversion + Empirical Training-Set Logit Bias Correction (Nagel et al. ICCV 2019)
    int8_out.write_bytes(_convert_int8_bytes(export_model, cal_subset))
    bias_check_x = cal_subset[:256]
    p_fp = np.clip(_score_tflite_patches(fp32_out, bias_check_x), 1e-4, 1.0 - 1e-4)
    p_iq = np.clip(_score_tflite_patches(int8_out, bias_check_x), 1e-4, 1.0 - 1e-4)
    logit_fp = np.log(p_fp / (1.0 - p_fp))
    logit_iq = np.log(p_iq / (1.0 - p_iq))
    delta_logit = float(np.median(logit_iq - logit_fp))
    if abs(delta_logit) > 0.02:
        prob_layer = export_model.get_layer("head_prob_conv")
        w_p, b_p = prob_layer.get_weights()
        prob_layer.set_weights([w_p, (b_p - delta_logit).astype(np.float32)])
        int8_out.write_bytes(_convert_int8_bytes(export_model, cal_subset))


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


def train_and_export(
    distill_epochs: int = 10,
    head_epochs: int = 24,
    batch_size: int = 64,
    seed: int = 2026,
) -> dict:
    tf.keras.utils.set_random_seed(seed)

    manifest = json.loads(CLIPS_MANIFEST.read_text(encoding="utf-8"))
    print("Loading & augmenting training and validation patches...")
    x_train, y_train, w_train = _load_split_patches(
        manifest, "train", augment_copies=1, seed=seed
    )
    x_val, y_val, _ = _load_split_patches(manifest, "val", augment_copies=0, seed=seed + 1)
    print(
        f"Train patches: {x_train.shape[0]} (pos={int(np.sum(y_train))}, neg={int(np.sum(1-y_train))}) | "
        f"Val patches: {x_val.shape[0]} (pos={int(np.sum(y_val))}, neg={int(np.sum(1-y_val))})"
    )

    print("Extracting Full 3.8 MB Pretrained AudioSet YAMNet Teacher 1024-D & 521-D targets...")
    yam_teacher = build_mel_input_yamnet()
    tr_yam_in = np.maximum(x_train[:, :, :, 0], -6.907755).astype(np.float32)
    va_yam_in = np.maximum(x_val[:, :, :, 0], -6.907755).astype(np.float32)
    tr_ref_emb, tr_ref_521 = yam_teacher.predict(tr_yam_in, batch_size=256, verbose=0)
    va_ref_emb, _ = yam_teacher.predict(va_yam_in, batch_size=256, verbose=0)

    y_centered = y_train - np.mean(y_train)
    p_centered = tr_ref_521 - np.mean(tr_ref_521, axis=0, keepdims=True)
    corrs = np.abs(
        np.sum(p_centered * y_centered[:, np.newaxis], axis=0)
        / (np.linalg.norm(p_centered, axis=0) * np.linalg.norm(y_centered) + 1e-8)
    )
    top32_idx = np.argsort(corrs)[-32:]
    w_log_full, b_log_full = yam_teacher.get_layer("logits").get_weights()
    audioset_sub_w = w_log_full[:, top32_idx].astype(np.float32)
    audioset_sub_b = b_log_full[top32_idx].astype(np.float32)

    print("Building 28-Layer CLE BN-Folded Exact L1..8 + Rank-(46/76) L9..14 Backbone...")
    backbone = build_bn_folded_distillable_yamnet(
        calibration_patches=x_train,
        rank_512=46,
        rank_1024=76,
        batch_size=None,
    )

    va_e0 = backbone.predict(x_val, batch_size=256, verbose=0)
    cos0 = float(
        np.mean(
            np.sum(va_e0 * va_ref_emb, axis=1)
            / (np.linalg.norm(va_e0, axis=1) * np.linalg.norm(va_ref_emb, axis=1) + 1e-8)
        )
    )
    print(f"  SVD Init (Epoch 00) | val_cosine={cos0:.4f}")

    steps = max(1, x_train.shape[0] // batch_size)
    distill_lr = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=3.5e-4,
        decay_steps=distill_epochs * steps,
        alpha=0.08,
    )
    backbone.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=distill_lr),
        loss="mse",
    )

    print(f"--- Phase 1: Gentle SVD Subspace Refinement ({distill_epochs} epochs) ---")
    best_cos = cos0
    best_bb_weights = backbone.get_weights()
    for ep in range(1, distill_epochs + 1):
        hist = backbone.fit(
            x_train,
            tr_ref_emb,
            validation_data=(x_val, va_ref_emb),
            batch_size=batch_size,
            epochs=1,
            verbose=0,
        )
        va_e = backbone.predict(x_val, batch_size=256, verbose=0)
        cos = float(
            np.mean(
                np.sum(va_e * va_ref_emb, axis=1)
                / (np.linalg.norm(va_e, axis=1) * np.linalg.norm(va_ref_emb, axis=1) + 1e-8)
            )
        )
        if cos >= best_cos:
            best_cos = cos
            best_bb_weights = backbone.get_weights()
        if ep in (1, 4, 7, distill_epochs):
            print(
                f"  Distill {ep:02d}/{distill_epochs:02d} | train_mse={hist.history['loss'][0]:.5f} | "
                f"val_mse={hist.history['val_loss'][0]:.5f} | val_cosine={cos:.4f}"
            )
    backbone.set_weights(best_bb_weights)

    tr_emb = backbone.predict(x_train, batch_size=256, verbose=0)
    emb_mean = np.mean(tr_emb, axis=0, keepdims=True).astype(np.float32)
    emb_std = np.maximum(np.std(tr_emb, axis=0, keepdims=True), 0.24).astype(np.float32)

    joint_model = build_joint_classifier_graph(
        distilled_backbone=backbone,
        emb_mean=emb_mean,
        emb_std=emb_std,
        audioset_sub_w=audioset_sub_w,
        audioset_sub_b=audioset_sub_b,
        dropout_rate=0.38,
        l2_reg=2.0e-2,
        batch_size=None,
    )
    head_lr = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=1.2e-3,
        decay_steps=head_epochs * steps,
        alpha=0.05,
    )
    joint_model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=head_lr),
        loss="binary_crossentropy",
    )

    best_utility = -999.0
    best_val_f1 = 0.0
    best_weights = joint_model.get_weights()

    print(
        f"--- Phase 2: Tri-Modal Classification Training ({head_epochs} epochs) ---"
    )
    for ep in range(1, head_epochs + 1):
        joint_model.fit(
            x_train,
            y_train,
            sample_weight=w_train,
            batch_size=batch_size,
            epochs=1,
            verbose=0,
        )
        vp = joint_model.predict(x_val, batch_size=128, verbose=0).reshape(-1)
        f1, fpr70, rec = _compute_metrics(y_val, vp)
        utility = f1 - 1.25 * fpr70
        if ep >= 2 and utility >= best_utility:
            best_utility = utility
            best_val_f1 = f1
            best_weights = joint_model.get_weights()
        if ep in (1, 6, 12, 18, head_epochs):
            print(
                f"  TriModal {ep:02d}/{head_epochs:02d} | val_f1={f1:.4f} | "
                f"val_rec={rec:.4f} | val_fpr@0.70={fpr70*100:.2f}%"
            )

    joint_model.set_weights(best_weights)
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    joint_model.save_weights(str(CHECKPOINTS_DIR / "sanity_trimodal_best.weights.h5"))

    print("\nFolding Standardization & Running Full 28-Layer Cross-Layer Equalization (CLE)...")
    export_model = build_equalized_export_model(
        trained_model=joint_model,
        distilled_backbone=backbone,
        emb_mean=emb_mean,
        emb_std=emb_std,
        audioset_sub_w=audioset_sub_w,
        audioset_sub_b=audioset_sub_b,
        calibration_patches=x_train,
    )

    fp32_path = ARTIFACTS_DIR / "sanity_ad_detector_fp32.tflite"
    int8_path = ARTIFACTS_DIR / "sanity_ad_detector_int8.tflite"
    print("Exporting FP32 & Full-Integer INT8 .tflite artifacts...")
    _export_tflite_models(export_model, x_train, fp32_path, int8_path)

    tflm_res = validate_tflite_micro_model(int8_path)
    if not tflm_res.passed:
        raise RuntimeError(f"INT8 .tflite failed TFLite Micro validation: {tflm_res.errors}")

    val_fp32_probs = _score_tflite_patches(fp32_path, x_val)
    val_int8_probs = _score_tflite_patches(int8_path, x_val)
    f1_fp32, _, _ = _compute_metrics(y_val, val_fp32_probs)
    f1_int8, fpr_int8, _ = _compute_metrics(y_val, val_int8_probs)
    drift_pct = abs(f1_fp32 - f1_int8) * 100.0
    corr = float(np.corrcoef(val_fp32_probs, val_int8_probs)[0, 1])
    print(
        f"Validation Quantization Check: FP32 F1={f1_fp32:.4f}, INT8 F1={f1_int8:.4f}, "
        f"Corr={corr:.4f}, INT8 FPR@0.70={fpr_int8*100:.2f}%, Drift={drift_pct:.2f}%"
    )

    meta = {
        "model_name": "SanityNet-TriModal-CLE28-INT8 (28-Layer Equalized YAMNet r=38/96 + AudioSet-32 + Crest)",
        "version": "2.3.0",
        "parameters": int(export_model.count_params()),
        "int8_artifact": str(int8_path.relative_to(ROOT_DIR)),
        "fp32_artifact": str(fp32_path.relative_to(ROOT_DIR)),
        "int8_file_size_kb": tflm_res.file_size_kb,
        "estimated_tflm_arena_kb": tflm_res.estimated_arena_kb,
        "operators_used": tflm_res.operators_used,
        "val_svd_cosine": round(best_cos, 4),
        "val_best_f1": round(best_val_f1, 4),
        "val_fp32_f1": round(f1_fp32, 4),
        "val_int8_f1": round(f1_int8, 4),
        "val_fp32_int8_prob_corr": round(corr, 4),
        "val_int8_fpr_at_070_pct": round(fpr_int8 * 100.0, 2),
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
    parser = argparse.ArgumentParser(description="Train 28-Layer CLE Tri-Modal SanityNet INT8")
    parser.add_argument("--distill-epochs", type=int, default=10)
    parser.add_argument("--head-epochs", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    train_and_export(
        distill_epochs=args.distill_epochs,
        head_epochs=args.head_epochs,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
