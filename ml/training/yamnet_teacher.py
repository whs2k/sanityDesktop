"""AudioSet Pretrained YAMNet (MobileNetV1) Teacher & Acoustic Dynamics Extractor.

Downloads official pretrained Google AudioSet `yamnet.h5` weights into `ml/training/yamnet_cache/`,
reconstructs the mel-input MobileNetV1 backbone (decoupled from waveform STFT ops), and extracts
1024-dim semantic embeddings + 521-class AudioSet event probabilities + 8 macro-acoustic dynamics
descriptors to provide calibrated soft-label distillation targets for SanityNet-Micro.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple
import urllib.request

import h5py
import numpy as np
import tensorflow as tf

from ml.features.log_mel import LOG_OFFSET, MEL_BANDS, PATCH_FRAMES

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
YAMNET_CACHE_DIR = ROOT_DIR / "ml" / "training" / "yamnet_cache"
YAMNET_WEIGHTS_URL = "https://storage.googleapis.com/audioset/yamnet.h5"
YAMNET_LOG_OFFSET = 0.001

# Official YAMNet MobileNetV1 layer definitions (matches tensorflow/models audioset/yamnet)
_YAMNET_LAYER_DEFS = [
    # (op_type, kernel, stride, filters)
    ("conv", (3, 3), 2, 32),
    ("ds", (3, 3), 1, 64),
    ("ds", (3, 3), 2, 128),
    ("ds", (3, 3), 1, 128),
    ("ds", (3, 3), 2, 256),
    ("ds", (3, 3), 1, 256),
    ("ds", (3, 3), 2, 512),
    ("ds", (3, 3), 1, 512),
    ("ds", (3, 3), 1, 512),
    ("ds", (3, 3), 1, 512),
    ("ds", (3, 3), 1, 512),
    ("ds", (3, 3), 1, 512),
    ("ds", (3, 3), 2, 1024),
    ("ds", (3, 3), 1, 1024),
]


def ensure_yamnet_weights() -> Path:
    """Download official pretrained yamnet.h5 (15.3 MB) once into local cache."""
    YAMNET_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    weights_path = YAMNET_CACHE_DIR / "yamnet.h5"
    if not weights_path.exists() or weights_path.stat().st_size < 10_000_000:
        print(f"Downloading pretrained AudioSet YAMNet weights -> {weights_path} ...")
        req = urllib.request.Request(YAMNET_WEIGHTS_URL, headers={"User-Agent": "SanityML/1.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            weights_path.write_bytes(resp.read())
    return weights_path


def build_mel_input_yamnet(weights_path: Path | None = None) -> tf.keras.Model:
    """Build mel-patch-input YAMNet returning (embedding_1024, audioset_probs_521)."""
    w_path = weights_path or ensure_yamnet_weights()

    mel_in = tf.keras.Input(shape=(PATCH_FRAMES, MEL_BANDS), name="yamnet_mel_patch")
    x = tf.keras.layers.Reshape((PATCH_FRAMES, MEL_BANDS, 1))(mel_in)

    for idx, (kind, kernel, stride, filters) in enumerate(_YAMNET_LAYER_DEFS, start=1):
        prefix = f"layer{idx}"
        if kind == "conv":
            x = tf.keras.layers.Conv2D(
                filters=filters,
                kernel_size=kernel,
                strides=stride,
                padding="same",
                use_bias=False,
                name=f"{prefix}_conv",
            )(x)
            x = tf.keras.layers.BatchNormalization(
                center=True, scale=False, epsilon=1e-4, name=f"{prefix}_conv_bn"
            )(x)
            x = tf.keras.layers.ReLU(name=f"{prefix}_relu")(x)
        else:
            x = tf.keras.layers.DepthwiseConv2D(
                kernel_size=kernel,
                strides=stride,
                depth_multiplier=1,
                padding="same",
                use_bias=False,
                name=f"{prefix}_depthwise_conv",
            )(x)
            x = tf.keras.layers.BatchNormalization(
                center=True, scale=False, epsilon=1e-4, name=f"{prefix}_depthwise_conv_bn"
            )(x)
            x = tf.keras.layers.ReLU(name=f"{prefix}_depthwise_conv_relu")(x)

            x = tf.keras.layers.Conv2D(
                filters=filters,
                kernel_size=(1, 1),
                strides=1,
                padding="same",
                use_bias=False,
                name=f"{prefix}_pointwise_conv",
            )(x)
            x = tf.keras.layers.BatchNormalization(
                center=True, scale=False, epsilon=1e-4, name=f"{prefix}_pointwise_conv_bn"
            )(x)
            x = tf.keras.layers.ReLU(name=f"{prefix}_pointwise_conv_relu")(x)

    embedding = tf.keras.layers.GlobalAveragePooling2D(name="yamnet_embedding")(x)
    logits = tf.keras.layers.Dense(521, use_bias=True, name="logits")(embedding)
    preds = tf.keras.layers.Activation("sigmoid", name="predictions")(logits)

    model = tf.keras.Model(inputs=mel_in, outputs=[embedding, preds], name="yamnet_mel_teacher")

    # Explicitly load Keras 2 HDF5 datasets into Keras 3 slash-free layer names
    with h5py.File(str(w_path), "r") as hf:
        for idx, (kind, _, _, _) in enumerate(_YAMNET_LAYER_DEFS, start=1):
            p = f"layer{idx}"
            if kind == "conv":
                model.get_layer(f"{p}_conv").set_weights([hf[f"{p}/conv/{p}/conv/kernel:0"][:]])
                model.get_layer(f"{p}_conv_bn").set_weights(
                    [
                        hf[f"{p}/conv/bn/{p}/conv/bn/beta:0"][:],
                        hf[f"{p}/conv/bn/{p}/conv/bn/moving_mean:0"][:],
                        hf[f"{p}/conv/bn/{p}/conv/bn/moving_variance:0"][:],
                    ]
                )
            else:
                model.get_layer(f"{p}_depthwise_conv").set_weights(
                    [hf[f"{p}/depthwise_conv/{p}/depthwise_conv/depthwise_kernel:0"][:]]
                )
                model.get_layer(f"{p}_depthwise_conv_bn").set_weights(
                    [
                        hf[f"{p}/depthwise_conv/bn/{p}/depthwise_conv/bn/beta:0"][:],
                        hf[f"{p}/depthwise_conv/bn/{p}/depthwise_conv/bn/moving_mean:0"][:],
                        hf[f"{p}/depthwise_conv/bn/{p}/depthwise_conv/bn/moving_variance:0"][:],
                    ]
                )
                model.get_layer(f"{p}_pointwise_conv").set_weights(
                    [hf[f"{p}/pointwise_conv/{p}/pointwise_conv/kernel:0"][:]]
                )
                model.get_layer(f"{p}_pointwise_conv_bn").set_weights(
                    [
                        hf[f"{p}/pointwise_conv/bn/{p}/pointwise_conv/bn/beta:0"][:],
                        hf[f"{p}/pointwise_conv/bn/{p}/pointwise_conv/bn/moving_mean:0"][:],
                        hf[f"{p}/pointwise_conv/bn/{p}/pointwise_conv/bn/moving_variance:0"][:],
                    ]
                )
        model.get_layer("logits").set_weights(
            [hf["logits/logits/kernel:0"][:], hf["logits/logits/bias:0"][:]]
        )

    model.trainable = False
    return model


def sanity_patch_to_yamnet_patch(patches_nhwc: np.ndarray) -> np.ndarray:
    """Convert canonical Sanity ln(mel + 1e-6) patches (N, 96, 64, 1) to YAMNet ln(mel + 1e-3)."""
    p = np.asarray(patches_nhwc, dtype=np.float32)
    if p.ndim == 4:
        p = p[:, :, :, 0]
    mel_linear = np.maximum(0.0, np.exp(p) - LOG_OFFSET)
    return np.log(mel_linear + YAMNET_LOG_OFFSET).astype(np.float32)


def extract_macro_acoustic_features(patches_nhwc: np.ndarray) -> np.ndarray:
    """Compute 10 gain-invariant acoustic dynamics features from (N, 96, 64, 1) log-mel patches.

    Captures dynamic range compression (brickwall ad mastering), speech-over-music spectral
    co-occupancy, rapid temporal cut flux, and pause density — all invariant to volume shifts!
    """
    p = np.asarray(patches_nhwc, dtype=np.float32)
    if p.ndim == 4:
        p = p[:, :, :, 0]  # (N, 96, 64)

    # Gain-invariant mean-centered patch
    mu = np.mean(p, axis=(1, 2), keepdims=True)
    rel = p - mu  # (N, 96, 64)

    # 1-2. Frame-energy standard deviation & crest (max - mean frame energy): low in brickwall ads!
    frame_energy = np.mean(rel, axis=2)  # (N, 96)
    frame_std = np.std(frame_energy, axis=1)
    frame_crest = np.max(frame_energy, axis=1) - np.mean(frame_energy, axis=1)
    frame_iqr = np.percentile(frame_energy, 90, axis=1) - np.percentile(frame_energy, 10, axis=1)

    # 4. Active duty cycle (% of frames within 2.5 nepers of 90th-percentile energy)
    p90 = np.percentile(frame_energy, 90, axis=1, keepdims=True)
    duty_cycle = np.mean((frame_energy >= (p90 - 2.0)).astype(np.float32), axis=1)

    # 5-6. Temporal spectral flux (mean and 90th percentile of frame-to-frame L1 change)
    flux = np.mean(np.abs(np.diff(rel, axis=1)), axis=2)  # (N, 95)
    flux_mean = np.mean(flux, axis=1)
    flux_p90 = np.percentile(flux, 90, axis=1)

    # 7-10. Multi-band relative energy profile (low bass, speech core, presence/jingle, brilliance)
    band_low = np.mean(rel[:, :, :12], axis=(1, 2))
    band_speech = np.mean(rel[:, :, 12:36], axis=(1, 2))
    band_presence = np.mean(rel[:, :, 36:52], axis=(1, 2))
    band_high = np.mean(rel[:, :, 52:], axis=(1, 2))

    feats = np.stack(
        [
            frame_std,
            frame_crest,
            frame_iqr,
            duty_cycle,
            flux_mean,
            flux_p90,
            band_low,
            band_speech,
            band_presence,
            band_high,
        ],
        axis=1,
    )
    return feats.astype(np.float32)


class YAMNetDistillationTeacher:
    """Combines frozen AudioSet YAMNet embeddings + gain-invariant dynamics into a Teacher."""

    def __init__(self) -> None:
        self.backbone = build_mel_input_yamnet()
        self.feat_mean: np.ndarray | None = None
        self.feat_std: np.ndarray | None = None
        self.classifier: tf.keras.Model | None = None

    def _extract_teacher_features(
        self, patches_nhwc: np.ndarray, batch_size: int = 128
    ) -> np.ndarray:
        yam_in = sanity_patch_to_yamnet_patch(patches_nhwc)
        embs, probs = self.backbone.predict(yam_in, batch_size=batch_size, verbose=0)
        dyn = extract_macro_acoustic_features(patches_nhwc)
        # Concatenate L2-normalized 1024-d YAMNet embedding + top semantic logits + 10-d dynamics
        emb_norm = embs / (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-8)
        return np.concatenate([emb_norm, probs, dyn], axis=1).astype(np.float32)

    def fit(
        self,
        train_patches: np.ndarray,
        train_labels: np.ndarray,
        val_patches: np.ndarray,
        val_labels: np.ndarray,
        sample_weights: np.ndarray | None = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Train regularized Teacher head and return calibrated soft targets for train & val."""
        print("Extracting pretrained AudioSet YAMNet teacher embeddings...")
        x_tr = self._extract_teacher_features(train_patches)
        x_va = self._extract_teacher_features(val_patches)

        self.feat_mean = np.mean(x_tr, axis=0, keepdims=True)
        self.feat_std = np.std(x_tr, axis=0, keepdims=True) + 1e-5
        x_tr_n = (x_tr - self.feat_mean) / self.feat_std
        x_va_n = (x_va - self.feat_mean) / self.feat_std

        inp = tf.keras.Input(shape=(x_tr_n.shape[1],))
        h = tf.keras.layers.Dropout(0.35)(inp)
        h = tf.keras.layers.Dense(
            96,
            activation="relu",
            kernel_regularizer=tf.keras.regularizers.l2(2e-3),
        )(h)
        h = tf.keras.layers.Dropout(0.30)(h)
        out = tf.keras.layers.Dense(
            1,
            activation="sigmoid",
            kernel_regularizer=tf.keras.regularizers.l2(2e-3),
        )(h)

        clf = tf.keras.Model(inp, out, name="yamnet_teacher_head")
        clf.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1.5e-3),
            loss="binary_crossentropy",
            metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
        )
        clf.fit(
            x_tr_n,
            train_labels,
            sample_weight=sample_weights,
            validation_data=(x_va_n, val_labels),
            epochs=35,
            batch_size=64,
            callbacks=[
                tf.keras.callbacks.EarlyStopping(
                    monitor="val_auc", mode="max", patience=8, restore_best_weights=True
                )
            ],
            verbose=0,
        )
        self.classifier = clf

        tr_soft = clf.predict(x_tr_n, batch_size=256, verbose=0).reshape(-1)
        va_soft = clf.predict(x_va_n, batch_size=256, verbose=0).reshape(-1)
        va_acc = float(np.mean((va_soft >= 0.5) == (val_labels >= 0.5)))
        print(f"YAMNet Teacher val patch accuracy: {va_acc * 100:.2f}%")
        return tr_soft.astype(np.float32), va_soft.astype(np.float32)

    def predict_soft(self, patches_nhwc: np.ndarray) -> np.ndarray:
        assert self.classifier is not None and self.feat_mean is not None and self.feat_std is not None
        x = self._extract_teacher_features(patches_nhwc)
        x_n = (x - self.feat_mean) / self.feat_std
        return self.classifier.predict(x_n, batch_size=256, verbose=0).reshape(-1).astype(np.float32)
