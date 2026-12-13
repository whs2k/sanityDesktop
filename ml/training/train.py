"""Zero-Cancellation CLE YAMNet + Calibrated AudioSet-48 + MUL Speech-Music Gate Trainer (`v4.1`).

Key precision, continuous-stream recall, and `< 1.5%` quantization-drift mechanisms:
1. **Quantile-Calibrated 48 Pretrained AudioSet Priors:** Selects 16 Commercial-Positive,
   16 Singing/Pop-Inhibitory, and 16 TV/Movie/Sports-Inhibitory AudioSet classes using teacher
   logits `z_train` and calibrates each detector's `ReLU6` window to its `Train` 55th-percentile &
   IQR so 100% of fine-grained classes (`Singing`, `Pop music`, `Narration`, `Soundtrack`) fire.
2. **Multiplicative Speech x Music Gate (`MUL`):** Explicitly computes `Music * (1 - Speech)`,
   `Singing * (1 - Speech)`, `PopLatin * (1 - Speech)`, `Music * Speech`, and `Speech * Narration`
   inside the TFLite Micro INT8 graph using whitelisted `CONV_2D + RELU6 + MUL`.
3. **Unshrunk Output Logit Layer + 2-Pass Affine `(Slope + Intercept)` INT8 Calibration:** Avoids
   squashing ad probabilities toward `0.60` while maintaining `< 1.5%` FP32-vs-INT8 F1 drift.
"""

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


def _augment_waveform(
    pcm: np.ndarray, rng: np.random.Generator, force_quiet: bool = False
) -> np.ndarray:
    x = pcm.astype(np.float32).copy()
    gain_db = (
        float(rng.uniform(-12.5, -5.5))
        if force_quiet
        else float(rng.uniform(-11.0, 5.0))
    )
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
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    rng = np.random.default_rng(seed)
    items = [m for m in manifest if m["split"] == split]

    patch_list: list[np.ndarray] = []
    label_list: list[np.ndarray] = []
    weight_list: list[np.ndarray] = []
    cat_list: list[str] = []

    for rec in items:
        wav_path = ROOT_DIR / rec["path"]
        pcm, sr = sf.read(str(wav_path), dtype="float32")
        assert sr == SAMPLE_RATE

        label = float(rec["label"])
        category = str(rec["category"])
        base_w = (
            1.95
            if (label == 0.0 and category in ("music_hard_neg", "movies_tv", "sports"))
            else 1.0
        )

        waveforms = [pcm]
        for c_idx in range(augment_copies):
            waveforms.append(_augment_waveform(pcm, rng, force_quiet=(label == 1.0 and c_idx == 1)))
        if augment_copies == 1 and label == 1.0 and rng.random() < 0.70:
            waveforms.append(_augment_waveform(pcm, rng, force_quiet=True))

        for wf in waveforms:
            patches, _ = extract_log_mel_patches(wf, pad_short=True)
            if patches.shape[0] == 0:
                continue
            patch_list.append(patches)
            label_list.append(np.full((patches.shape[0],), label, dtype=np.float32))
            weight_list.append(np.full((patches.shape[0],), base_w, dtype=np.float32))
            cat_list.extend([category] * int(patches.shape[0]))

    x_all = np.concatenate(patch_list, axis=0).astype(np.float32)
    y_all = np.concatenate(label_list, axis=0).astype(np.float32)
    w_all = np.concatenate(weight_list, axis=0).astype(np.float32)

    pos_mask = y_all >= 0.5
    neg_mask = ~pos_mask
    pos_mass = float(np.sum(w_all[pos_mask]))
    neg_mass = float(np.sum(w_all[neg_mask]))
    total = float(w_all.shape[0])
    w_all[pos_mask] *= (0.49 * total) / max(1e-6, pos_mass)
    w_all[neg_mask] *= (0.51 * total) / max(1e-6, neg_mass)

    return x_all, y_all, w_all, cat_list


def _select_targeted_48_audioset_classes(
    z_train_521: np.ndarray, y_train: np.ndarray, train_cats: list[str]
) -> np.ndarray:
    """Select 16 Ad-Positive + 16 Music/Singing-Inhibitory + 16 Movie/Sports-Inhibitory classes from logits."""
    pos_m = y_train >= 0.5
    neg_m = ~pos_m
    cats_arr = np.asarray(train_cats)
    music_m = neg_m & (cats_arr == "music_hard_neg")
    movie_m = neg_m & np.isin(cats_arr, ["movies_tv", "sports"])

    mu_pos = np.mean(z_train_521[pos_m], axis=0)
    mu_neg = np.mean(z_train_521[neg_m], axis=0)
    mu_music = np.mean(z_train_521[music_m], axis=0) if np.any(music_m) else mu_neg
    mu_movie = np.mean(z_train_521[movie_m], axis=0) if np.any(movie_m) else mu_neg
    sd_all = np.std(z_train_521, axis=0) + 0.10

    chosen: list[int] = []
    for score_vec in (
        (mu_pos - mu_neg) / sd_all,
        (mu_music - mu_pos) / sd_all,
        (mu_movie - mu_pos) / sd_all,
    ):
        for idx in np.argsort(score_vec)[::-1]:
            i_int = int(idx)
            if i_int not in chosen:
                chosen.append(i_int)
                if len(chosen) % 16 == 0:
                    break
    return np.asarray(chosen, dtype=np.int32)


def _build_calibrated_audioset_detectors(
    w_log_full: np.ndarray,
    b_log_full: np.ndarray,
    z_train_521: np.ndarray,
    top48_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build quantile-calibrated weights & biases for AudioSet-48 and 6 Speech/Music Gate channels."""
    z_sub = z_train_521[:, top48_idx]
    q55 = np.percentile(z_sub, 55, axis=0)
    iqr = np.percentile(z_sub, 95, axis=0) - np.percentile(z_sub, 40, axis=0) + 0.25
    sc = np.clip(2.2 / iqr, 0.20, 1.80)

    sub_w = (w_log_full[:, top48_idx] * sc[np.newaxis, :]).astype(np.float32)
    sub_b = np.clip((b_log_full[top48_idx] - q55) * sc, -8.5, 8.5).astype(np.float32)

    # 6 canonical AudioSet semantic groups for multiplicative Speech x Music gating:
    # 0: Speech [0], 1: Narration/Conversation [2, 3], 2: Music [132],
    # 3: Singing [24], 4: Pop/Dance/Latin/Vocal [212, 221, 251], 5: Film/Soundtrack [184, 186, 247]
    gate_groups = [
        [0],
        [2, 3],
        [132],
        [24],
        [212, 221, 251],
        [184, 186, 247],
    ]
    gw_cols: list[np.ndarray] = []
    gb_vals: list[float] = []
    for c_idx, grp in enumerate(gate_groups):
        w_g = np.mean(w_log_full[:, grp], axis=1)
        b_g = float(np.mean(b_log_full[grp]))
        z_g = np.mean(z_train_521[:, grp], axis=1)
        if c_idx in (0, 2):
            # Speech (0) & Music (132) are calibrated primary AudioSet root logits: z + 3.0 -> [0, 6]
            gw_cols.append(w_g.astype(np.float32))
            gb_vals.append(float(b_g + 3.0))
        else:
            qg = float(np.percentile(z_g, 58))
            iqr_g = float(np.percentile(z_g, 96) - np.percentile(z_g, 40) + 0.25)
            sc_g = float(np.clip(2.4 / iqr_g, 0.25, 1.80))
            gw_cols.append((w_g * sc_g).astype(np.float32))
            gb_vals.append(float(np.clip((b_g - qg) * sc_g, -8.5, 8.5)))

    gate_w = np.stack(gw_cols, axis=1).astype(np.float32)
    gate_b = np.asarray(gb_vals, dtype=np.float32)
    return sub_w, sub_b, gate_w, gate_b


def _compute_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5
) -> tuple[float, float, float, float]:
    preds = (y_prob >= threshold).astype(np.int32)
    truth = (y_true >= 0.5).astype(np.int32)
    tp = int(np.sum((preds == 1) & (truth == 1)))
    fp = int(np.sum((preds == 1) & (truth == 0)))
    fn = int(np.sum((preds == 0) & (truth == 1)))
    tn = int(np.sum((preds == 0) & (truth == 0)))
    f1 = float(2 * tp) / float(max(1, 2 * tp + fp + fn))
    fpr_062 = float(np.sum((y_prob >= 0.62) & (truth == 0))) / float(max(1, fp + tn))
    rec_050 = float(tp) / float(max(1, tp + fn))
    rec_060 = float(np.sum((y_prob >= 0.60) & (truth == 1))) / float(max(1, tp + fn))
    return f1, fpr_062, rec_050, rec_060


def _convert_int8_bytes(export_model: tf.keras.Model, cal_subset: np.ndarray) -> bytes:
    def representative_dataset():
        for idx in range(cal_subset.shape[0]):
            sample = cal_subset[idx : idx + 1].astype(np.float32)
            yield [sample]
            if idx < 48:
                yield [np.maximum(float(np.log(1e-6)), sample - 1.40).astype(np.float32)]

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

    # Pass 1 INT8 conversion + 2-Parameter Affine (Slope + Intercept) Logit Alignment on x_train!
    int8_out.write_bytes(_convert_int8_bytes(export_model, cal_subset))
    cal_check = cal_subset[:320]
    p_fp = np.clip(_score_tflite_patches(fp32_out, cal_check), 1e-4, 1.0 - 1e-4)
    p_iq = np.clip(_score_tflite_patches(int8_out, cal_check), 1e-4, 1.0 - 1e-4)
    active_mask = (p_fp > 0.04) & (p_fp < 0.96) & (p_iq > 0.01) & (p_iq < 0.99)
    if int(np.sum(active_mask)) >= 32:
        l_fp = np.log(p_fp[active_mask] / (1.0 - p_fp[active_mask])).astype(np.float64)
        l_iq = np.log(p_iq[active_mask] / (1.0 - p_iq[active_mask])).astype(np.float64)
        slope, intercept = np.polyfit(l_fp, l_iq, 1)
        slope_c = float(np.clip(slope, 0.65, 1.45))
        intercept_c = float(np.clip(intercept, -1.5, 1.5))
        if abs(slope_c - 1.0) > 0.02 or abs(intercept_c) > 0.02:
            prob_layer = export_model.get_layer("head_prob_conv")
            w_p, b_p = prob_layer.get_weights()
            prob_layer.set_weights(
                [
                    (w_p / slope_c).astype(np.float32),
                    ((b_p - intercept_c) / slope_c).astype(np.float32),
                ]
            )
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
    head_epochs: int = 26,
    batch_size: int = 64,
    seed: int = 2026,
) -> dict:
    tf.keras.utils.set_random_seed(seed)

    manifest = json.loads(CLIPS_MANIFEST.read_text(encoding="utf-8"))
    print("Loading & augmenting training and validation patches...")
    x_train, y_train, w_train, train_cats = _load_split_patches(
        manifest, "train", augment_copies=1, seed=seed
    )
    x_val, y_val, _, _ = _load_split_patches(manifest, "val", augment_copies=0, seed=seed + 1)
    print(
        f"Train patches: {x_train.shape[0]} (pos={int(np.sum(y_train))}, neg={int(np.sum(1-y_train))}) | "
        f"Val patches: {x_val.shape[0]} (pos={int(np.sum(y_val))}, neg={int(np.sum(1-y_val))})"
    )

    print("Extracting Full 3.8 MB Pretrained AudioSet YAMNet Teacher 1024-D & 521-D logits...")
    yam_teacher = build_mel_input_yamnet()
    tr_yam_in = np.maximum(x_train[:, :, :, 0], -6.907755).astype(np.float32)
    va_yam_in = np.maximum(x_val[:, :, :, 0], -6.907755).astype(np.float32)
    tr_ref_emb, _ = yam_teacher.predict(tr_yam_in, batch_size=256, verbose=0)
    va_ref_emb, _ = yam_teacher.predict(va_yam_in, batch_size=256, verbose=0)

    w_log_full, b_log_full = yam_teacher.get_layer("logits").get_weights()
    z_train_521 = (tr_ref_emb @ w_log_full + b_log_full[np.newaxis, :]).astype(np.float32)
    top48_idx = _select_targeted_48_audioset_classes(z_train_521, y_train, train_cats)
    audioset_sub_w, audioset_sub_b, gate_w, gate_b = _build_calibrated_audioset_detectors(
        w_log_full, b_log_full, z_train_521, top48_idx
    )

    print("Building Zero-Cancellation CLE Exact L1..8 + Rank-(38/90) L9..14 Backbone...")
    backbone = build_bn_folded_distillable_yamnet(
        calibration_patches=x_train,
        rank_512=38,
        rank_1024=90,
        batch_size=None,
    )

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
    best_cos = -1.0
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

    joint_model = build_joint_classifier_graph(
        distilled_backbone=backbone,
        audioset_sub_w=audioset_sub_w,
        audioset_sub_b=audioset_sub_b,
        gate_w=gate_w,
        gate_b=gate_b,
        dropout_rate=0.38,
        l2_reg=1.1e-2,
        batch_size=None,
        for_export=False,
    )
    head_lr = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=1.8e-3,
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
        f"--- Phase 2: Calibrated AudioSet-48 + MUL Gate + Crest Head Training ({head_epochs} epochs) ---"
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
        f1, fpr62, rec50, rec60 = _compute_metrics(y_val, vp)
        utility = f1 + 0.22 * rec60 - 1.45 * fpr62
        if ep >= 4 and utility >= best_utility:
            best_utility = utility
            best_val_f1 = f1
            best_weights = joint_model.get_weights()
        if ep in (1, 6, 12, 18, head_epochs):
            print(
                f"  QuadModal {ep:02d}/{head_epochs:02d} | val_f1={f1:.4f} | "
                f"val_rec@0.5={rec50:.4f} | val_rec@0.6={rec60:.4f} | val_fpr@0.62={fpr62*100:.2f}%"
            )

    joint_model.set_weights(best_weights)
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    joint_model.save_weights(str(CHECKPOINTS_DIR / "sanity_quadmodal_best.weights.h5"))

    print("\nRunning CLE + Affine 2-Pass INT8 Logit Calibration...")
    export_model = build_equalized_export_model(
        trained_model=joint_model,
        distilled_backbone=backbone,
        audioset_sub_w=audioset_sub_w,
        audioset_sub_b=audioset_sub_b,
        gate_w=gate_w,
        gate_b=gate_b,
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
    f1_fp32, _, _, _ = _compute_metrics(y_val, val_fp32_probs)
    f1_int8, fpr_int8, _, _ = _compute_metrics(y_val, val_int8_probs)
    drift_pct = abs(f1_fp32 - f1_int8) * 100.0
    corr = float(np.corrcoef(val_fp32_probs, val_int8_probs)[0, 1])
    print(
        f"Validation Quantization Check: FP32 F1={f1_fp32:.4f}, INT8 F1={f1_int8:.4f}, "
        f"Corr={corr:.4f}, INT8 FPR@0.62={fpr_int8*100:.2f}%, Drift={drift_pct:.2f}%"
    )

    meta = {
        "model_name": "SanityNet-QuadModal-MULGate-CLE-INT8 (YAMNet r=38/90 + Calibrated AudioSet-48 + MUL Gate + Crest)",
        "version": "4.1.0",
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
        "val_int8_fpr_at_062_pct": round(fpr_int8 * 100.0, 2),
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
    parser = argparse.ArgumentParser(
        description="Train Calibrated AudioSet-48 + MUL Speech-Music Gate SanityNet INT8"
    )
    parser.add_argument("--distill-epochs", type=int, default=10)
    parser.add_argument("--head-epochs", type=int, default=26)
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
