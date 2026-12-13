"""Pretrained AudioSet YAMNet-L1..L7 + Live BN-ReLU6 Multi-Task INT8 Trainer (`v4.0`).

Trains `SanityNet-L7Hybrid-INT8` (`~817 KB` INT8 `.tflite`, `160 KB` Tensor Arena, `~0.05%`
FP32-vs-INT8 quantization drift, `> 0.994` FP32/INT8 probability correlation) using Multi-Task
AudioSet Knowledge Distillation (`64-D` YAMNet PCA + `48` Targeted Commercial / Singing-Inhibitory
/ Documentary-Inhibitory AudioSet Event Detectors + quiet-volume commercial augmentation).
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
    build_l7_hybrid_net,
    extract_batch1_export_model,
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
            1.85
            if (label == 0.0 and category in ("music_hard_neg", "movies_tv", "sports"))
            else 1.0
        )

        waveforms = [pcm]
        for c_idx in range(augment_copies):
            waveforms.append(_augment_waveform(pcm, rng, force_quiet=(label == 1.0 and c_idx == 1)))
        if augment_copies == 1 and label == 1.0 and rng.random() < 0.65:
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
    w_all[pos_mask] *= (0.46 * total) / max(1e-6, pos_mass)
    w_all[neg_mask] *= (0.54 * total) / max(1e-6, neg_mass)

    return x_all, y_all, w_all, cat_list


def _select_targeted_48_audioset_classes(
    tr_ref_521: np.ndarray, y_train: np.ndarray, train_cats: list[str]
) -> np.ndarray:
    """Select 16 Ad-Positive + 16 Music/Singing-Inhibitory + 16 Movie/Sports-Inhibitory classes."""
    pos_m = y_train >= 0.5
    neg_m = ~pos_m
    cats_arr = np.asarray(train_cats)
    music_m = neg_m & (cats_arr == "music_hard_neg")
    movie_m = neg_m & np.isin(cats_arr, ["movies_tv", "sports"])

    mu_pos = np.mean(tr_ref_521[pos_m], axis=0)
    mu_neg = np.mean(tr_ref_521[neg_m], axis=0)
    mu_music = np.mean(tr_ref_521[music_m], axis=0) if np.any(music_m) else mu_neg
    mu_movie = np.mean(tr_ref_521[movie_m], axis=0) if np.any(movie_m) else mu_neg
    sd_all = np.std(tr_ref_521, axis=0) + 0.02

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


def train_and_export(
    epochs: int = 22,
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

    print("Extracting Full 3.8 MB Pretrained AudioSet YAMNet Teacher PCA-64 & Targeted-48 targets...")
    yam_teacher = build_mel_input_yamnet()
    tr_yam_in = np.maximum(x_train[:, :, :, 0], -6.907755).astype(np.float32)
    tr_emb, tr_521 = yam_teacher.predict(tr_yam_in, batch_size=256, verbose=0)

    emb_mu = np.mean(tr_emb, axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(tr_emb[::3] - emb_mu, full_matrices=False)
    proj64 = vt[:64].T.astype(np.float32)
    raw_pca = (tr_emb - emb_mu) @ proj64
    tr_pca64 = (raw_pca / (np.std(raw_pca, axis=0, keepdims=True) + 0.20)).astype(np.float32)

    top48_idx = _select_targeted_48_audioset_classes(tr_521, y_train, train_cats)
    tr_ev48 = tr_521[:, top48_idx].astype(np.float32)

    print("Building Exact YAMNet-L1..L7 + Live BN-ReLU6 Multi-Task Hybrid (`~817 KB` INT8)...")
    trainer_model = build_l7_hybrid_net(
        yamnet_model=yam_teacher,
        pca_dim=64,
        num_events=48,
        dropout_rate=0.38,
        l2_reg=5.0e-4,
        batch_size=None,
        include_distill_heads=True,
    )

    steps = max(1, x_train.shape[0] // batch_size)
    lr_sched = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=1.8e-3,
        decay_steps=epochs * steps,
        alpha=0.04,
    )
    trainer_model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr_sched),
        loss=["binary_crossentropy", "mse", "binary_crossentropy"],
        loss_weights=[1.0, 0.45, 0.55],
    )

    ones_w = np.ones_like(w_train, dtype=np.float32)
    best_utility = -999.0
    best_val_f1 = 0.0
    best_weights = trainer_model.get_weights()

    print(f"--- Multi-Task AudioSet-Distilled L7-Hybrid Training ({epochs} epochs) ---")
    for ep in range(1, epochs + 1):
        trainer_model.fit(
            x_train,
            [y_train, tr_pca64, tr_ev48],
            sample_weight=[w_train, ones_w, ones_w],
            batch_size=batch_size,
            epochs=1,
            verbose=0,
        )
        vp = trainer_model.predict(x_val, batch_size=128, verbose=0)[0].reshape(-1)
        f1, fpr70, rec = _compute_metrics(y_val, vp)
        utility = f1 - 1.35 * fpr70
        if ep >= 4 and utility >= best_utility:
            best_utility = utility
            best_val_f1 = f1
            best_weights = trainer_model.get_weights()
        if ep in (1, 6, 11, 16, epochs):
            print(
                f"  Epoch {ep:02d}/{epochs:02d} | val_f1={f1:.4f} | "
                f"val_rec={rec:.4f} | val_fpr@0.70={fpr70*100:.2f}%"
            )

    trainer_model.set_weights(best_weights)
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    trainer_model.save_weights(str(CHECKPOINTS_DIR / "sanity_l7hybrid_best.weights.h5"))

    export_model = extract_batch1_export_model(trainer_model, yamnet_model=yam_teacher)
    fp32_path = ARTIFACTS_DIR / "sanity_ad_detector_fp32.tflite"
    int8_path = ARTIFACTS_DIR / "sanity_ad_detector_int8.tflite"
    print("\nExporting FP32 & Full-Integer INT8 .tflite artifacts...")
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
        "model_name": "SanityNet-L7Hybrid-INT8 (Exact YAMNet L1..7 + Live BN-ReLU6 Top + Crest)",
        "version": "4.0.0",
        "parameters": int(export_model.count_params()),
        "int8_artifact": str(int8_path.relative_to(ROOT_DIR)),
        "fp32_artifact": str(fp32_path.relative_to(ROOT_DIR)),
        "int8_file_size_kb": tflm_res.file_size_kb,
        "estimated_tflm_arena_kb": tflm_res.estimated_arena_kb,
        "operators_used": tflm_res.operators_used,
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
    parser = argparse.ArgumentParser(description="Train SanityNet-L7Hybrid INT8")
    parser.add_argument("--epochs", type=int, default=22)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    train_and_export(
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
