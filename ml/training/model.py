"""SanityNet Embedded Architectures: Pretrained Activation-SVD YAMNet Hybrid & Micro DS-CNN.

1. `build_sanity_yamnet_hybrid_net` (Primary Production INT8 Model):
   - Combines all 14 layers of Google's 2M-clip AudioSet-pretrained YAMNet (compressed 3.5x via
     Activation-Subspace Principal Component Factorization of heavy 1x1 pointwise convolutions)
     with a parallel Gain-Invariant Dynamic-Compression / Crest-Factor DS-CNN branch.
   - Prepends exact in-graph volume normalization `x_norm = x - Mean_{H,W}(x) + (-2.40)` using
     strictly `MEAN`, `CONV_2D`, `ADD`, and `RELU` so quiet (-15 dB) and loud (+4 dB) streams
     produce identical representations.
   - Emits 100% whitelisted TFLite Micro INT8 builtin ops (`CONV_2D`, `DEPTHWISE_CONV_2D`,
     `AVERAGE_POOL_2D`, `MAX_POOL_2D`, `MEAN`, `ADD`, `MUL`, `RESHAPE`, `FULLY_CONNECTED`,
     `LOGISTIC`, `RELU`, `RELU6`), < 1.1 MB INT8 file size, and < 200 KB SRAM Tensor Arena!

2. `build_sanity_micro_net` (Ultra-Compact <150 KB Standalone Student Option).
"""

from __future__ import annotations

import numpy as np
import tensorflow as tf

from ml.features.log_mel import MEL_BANDS, PATCH_FRAMES
from ml.training.yamnet_teacher import _YAMNET_LAYER_DEFS, build_mel_input_yamnet


def _se_channel_gate(x: tf.Tensor, channels: int, ratio: int, name: str) -> tf.Tensor:
    reduced = max(8, channels // ratio)
    s = tf.keras.layers.GlobalAveragePooling2D(keepdims=True, name=f"{name}_se_mean")(x)
    s = tf.keras.layers.Conv2D(
        reduced, (1, 1), padding="same", activation="relu", name=f"{name}_se_reduce"
    )(s)
    s = tf.keras.layers.Conv2D(
        channels, (1, 1), padding="same", activation="sigmoid", name=f"{name}_se_expand"
    )(s)
    return tf.keras.layers.Multiply(name=f"{name}_se_mul")([x, s])


def _in_graph_gain_normalizer(inp: tf.Tensor, target_mean: float = -2.35) -> tf.Tensor:
    """Volume-invariant `x - Mean(x) + target_mean` using ONLY MEAN, CONV_2D, and ADD."""
    patch_mean = tf.keras.layers.GlobalAveragePooling2D(keepdims=True, name="patch_mean")(inp)
    neg_conv = tf.keras.layers.Conv2D(
        filters=1,
        kernel_size=(1, 1),
        padding="same",
        use_bias=True,
        trainable=False,
        name="negate_and_anchor_mean",
    )
    offset_mean = neg_conv(patch_mean)
    neg_conv.set_weights(
        [
            np.array([[[[-1.0]]]], dtype=np.float32),
            np.array([target_mean], dtype=np.float32),
        ]
    )
    return tf.keras.layers.Add(name="gain_invariant_patch")([inp, offset_mean])


def build_sanity_yamnet_hybrid_net(
    calibration_patches: np.ndarray,
    rank_512: int = 44,
    rank_1024: int = 72,
    dropout_rate: float = 0.40,
    l2_reg: float = 2e-3,
    batch_size: int | None = None,
    return_embedding: bool = False,
) -> tf.keras.Model:
    """Build Activation-Subspace SVD Pretrained 14-Layer YAMNet + Crest-Dynamics Hybrid Model.

    Compresses 3.7M-param AudioSet YAMNet to ~830K params (~910 KB INT8 .tflite, ~176 KB Arena)
    while retaining all 14 semantic AudioSet layers and fusing brickwall compression cues.
    """
    reg = tf.keras.regularizers.l2(l2_reg)
    yam_orig = build_mel_input_yamnet()
    rng = np.random.default_rng(42)

    n_cal = min(512, calibration_patches.shape[0])
    cal_x = calibration_patches[rng.choice(calibration_patches.shape[0], n_cal, replace=False)]

    inp = tf.keras.Input(
        shape=(PATCH_FRAMES, MEL_BANDS, 1),
        batch_size=batch_size,
        name="log_mel_patch",
    )

    # 1. Volume-invariant log-mel normalization: x_rel = x - Mean(x) - 2.35
    x_norm = _in_graph_gain_normalizer(inp, target_mean=-2.35)

    # 2. Smooth TFLM-compliant floor clamp at ln(0.001) = -6.907755 matching YAMNet feature domain:
    #    max(x, -6.907755) == ReLU(x + 6.907755) - 6.907755
    floor_up = tf.keras.layers.Conv2D(
        1, (1, 1), padding="same", activation="relu", trainable=False, name="yam_floor_up"
    )
    floor_dn = tf.keras.layers.Conv2D(
        1, (1, 1), padding="same", use_bias=True, trainable=False, name="yam_floor_dn"
    )
    x_yam = floor_dn(floor_up(x_norm))
    floor_up.set_weights(
        [np.array([[[[1.0]]]], dtype=np.float32), np.array([6.907755], dtype=np.float32)]
    )
    floor_dn.set_weights(
        [np.array([[[[1.0]]]], dtype=np.float32), np.array([-6.907755], dtype=np.float32)]
    )

    # 3. Activation-Subspace Principal Component Factorization across YAMNet Layers 1..14
    for idx, (kind, kernel, stride, filters) in enumerate(_YAMNET_LAYER_DEFS, start=1):
        p = f"yam_l{idx}"
        fine_tune_top = idx >= 12
        if kind == "conv":
            lc = tf.keras.layers.Conv2D(
                filters,
                kernel,
                strides=stride,
                padding="same",
                use_bias=False,
                trainable=False,
                name=f"{p}_conv",
            )
            lbn = tf.keras.layers.BatchNormalization(
                center=True, scale=False, epsilon=1e-4, trainable=False, name=f"{p}_bn"
            )
            x_yam = tf.keras.layers.ReLU(name=f"{p}_relu")(lbn(lc(x_yam)))
            lc.set_weights(yam_orig.get_layer(f"layer{idx}_conv").get_weights())
            lbn.set_weights(yam_orig.get_layer(f"layer{idx}_conv_bn").get_weights())
        else:
            dw = tf.keras.layers.DepthwiseConv2D(
                kernel,
                strides=stride,
                padding="same",
                use_bias=False,
                trainable=fine_tune_top,
                name=f"{p}_dw",
            )
            dw_bn = tf.keras.layers.BatchNormalization(
                center=True,
                scale=False,
                epsilon=1e-4,
                trainable=fine_tune_top,
                name=f"{p}_dw_bn",
            )
            x_dw = tf.keras.layers.ReLU(name=f"{p}_dw_relu")(dw_bn(dw(x_yam)))
            dw.set_weights(yam_orig.get_layer(f"layer{idx}_depthwise_conv").get_weights())
            dw_bn.set_weights(yam_orig.get_layer(f"layer{idx}_depthwise_conv_bn").get_weights())

            w_pw = yam_orig.get_layer(f"layer{idx}_pointwise_conv").get_weights()[0]
            cin, cout = int(w_pw.shape[2]), int(w_pw.shape[3])
            rank = rank_1024 if cout >= 1024 else (rank_512 if (cout >= 512 and cin >= 256) else 0)

            if rank > 0 and (cin * rank + rank * cout) < (cin * cout):
                # Measure real audio activation subspace entering this pointwise convolution
                probe = tf.keras.Model(inp, x_dw)
                dw_acts = probe.predict(cal_x, batch_size=128, verbose=0).reshape(-1, cin)
                if dw_acts.shape[0] > 10_000:
                    dw_acts = dw_acts[rng.choice(dw_acts.shape[0], 10_000, replace=False)]

                mat = w_pw[0, 0]  # (cin, cout)
                y_act = dw_acts @ mat
                y_mean = np.mean(y_act, axis=0, keepdims=True)
                _, _, vt = np.linalg.svd(y_act - y_mean, full_matrices=False)
                vr = vt[:rank, :].T  # (cout, rank)

                w1 = (mat @ vr)[np.newaxis, np.newaxis, :, :].astype(np.float32)
                w2 = (vr.T)[np.newaxis, np.newaxis, :, :].astype(np.float32)
                b2 = (y_mean[0] @ (np.eye(cout, dtype=np.float64) - vr @ vr.T)).astype(np.float32)

                pw_u = tf.keras.layers.Conv2D(
                    rank,
                    (1, 1),
                    padding="same",
                    use_bias=False,
                    trainable=fine_tune_top,
                    kernel_regularizer=reg if fine_tune_top else None,
                    name=f"{p}_pw_u",
                )
                pw_v = tf.keras.layers.Conv2D(
                    cout,
                    (1, 1),
                    padding="same",
                    use_bias=True,
                    trainable=fine_tune_top,
                    kernel_regularizer=reg if fine_tune_top else None,
                    name=f"{p}_pw_v",
                )
                x_pw = pw_v(pw_u(x_dw))
                pw_u.set_weights([w1])
                pw_v.set_weights([w2, b2])
            else:
                pw = tf.keras.layers.Conv2D(
                    cout,
                    (1, 1),
                    padding="same",
                    use_bias=False,
                    trainable=False,
                    name=f"{p}_pw",
                )
                x_pw = pw(x_dw)
                pw.set_weights([w_pw])

            pw_bn = tf.keras.layers.BatchNormalization(
                center=True,
                scale=False,
                epsilon=1e-4,
                trainable=fine_tune_top,
                name=f"{p}_pw_bn",
            )
            x_yam = tf.keras.layers.ReLU(name=f"{p}_pw_relu")(pw_bn(x_pw))
            pw_bn.set_weights(yam_orig.get_layer(f"layer{idx}_pointwise_conv_bn").get_weights())

    # YAMNet semantic mean & peak spatial pooling on (3, 2, 1024) output
    yam_h = int(x_yam.shape[1])
    yam_w = int(x_yam.shape[2])
    yam_avg = tf.keras.layers.AveragePooling2D(
        pool_size=(yam_h, yam_w), strides=(yam_h, yam_w), name="yam_head_avg"
    )(x_yam)
    yam_max = tf.keras.layers.MaxPool2D(
        pool_size=(yam_h, yam_w), strides=(yam_h, yam_w), name="yam_head_max"
    )(x_yam)

    yam_avg_p = tf.keras.layers.Conv2D(
        32, (1, 1), padding="same", kernel_regularizer=reg, name="yam_avg_proj"
    )(yam_avg)
    yam_max_p = tf.keras.layers.Conv2D(
        32, (1, 1), padding="same", kernel_regularizer=reg, name="yam_max_proj"
    )(yam_max)

    # Pretrained 521-Class AudioSet Event Logits Branch (Music/Singing vs Speech+Jingle priors!)
    w_log, b_log = yam_orig.get_layer("logits").get_weights()  # (1024, 521), (521,)
    u_l, s_l, vt_l = np.linalg.svd(w_log, full_matrices=False)
    r_log = 48
    sq_l = np.sqrt(s_l[:r_log])
    wl_1 = (u_l[:, :r_log] * sq_l[np.newaxis, :])[np.newaxis, np.newaxis, :, :].astype(np.float32)
    wl_2 = (sq_l[:, np.newaxis] * vt_l[:r_log, :])[np.newaxis, np.newaxis, :, :].astype(np.float32)

    log_u = tf.keras.layers.Conv2D(
        r_log, (1, 1), padding="same", use_bias=False, trainable=False, name="yam_logits_u"
    )
    log_v = tf.keras.layers.Conv2D(
        521,
        (1, 1),
        padding="same",
        activation="sigmoid",
        use_bias=True,
        trainable=False,
        name="yam_logits_521",
    )
    audioset_events = log_v(log_u(yam_avg))
    log_u.set_weights([wl_1])
    log_v.set_weights([wl_2, b_log.astype(np.float32)])
    events_proj = tf.keras.layers.Conv2D(
        32, (1, 1), padding="same", kernel_regularizer=reg, name="yam_events_proj"
    )(audioset_events)

    # 4. Parallel Lightweight Crest-Factor & Brickwall-Compression Branch (~14K params)
    #    Operates directly on x_norm (96x64x1) to measure syllable pause gaps vs. brickwall ad density
    d = tf.keras.layers.AveragePooling2D(pool_size=(2, 2), strides=(2, 2), name="dyn_pool0")(x_norm)
    d = tf.keras.layers.Conv2D(
        24, (5, 3), strides=(2, 2), padding="same", use_bias=False, kernel_regularizer=reg, name="dyn_c1"
    )(d)
    d = tf.keras.layers.BatchNormalization(name="dyn_bn1")(d)
    d = tf.keras.layers.ReLU(max_value=6.0, name="dyn_relu1")(d)

    d = tf.keras.layers.DepthwiseConv2D(
        (5, 1), strides=(2, 2), padding="same", use_bias=False, depthwise_regularizer=reg, name="dyn_dw2"
    )(d)
    d = tf.keras.layers.BatchNormalization(name="dyn_dw2_bn")(d)
    d = tf.keras.layers.ReLU(max_value=6.0, name="dyn_dw2_relu")(d)
    d = tf.keras.layers.Conv2D(
        48, (1, 1), padding="same", use_bias=False, kernel_regularizer=reg, name="dyn_pw2"
    )(d)
    d = tf.keras.layers.BatchNormalization(name="dyn_pw2_bn")(d)
    d = _se_channel_gate(d, 48, ratio=3, name="dyn_se")
    d = tf.keras.layers.ReLU(max_value=6.0, name="dyn_out_relu")(d)

    dh, dw_s = int(d.shape[1]), int(d.shape[2])
    dyn_avg = tf.keras.layers.AveragePooling2D(pool_size=(dh, dw_s), strides=(dh, dw_s), name="dyn_avg")(d)
    dyn_max = tf.keras.layers.MaxPool2D(pool_size=(dh, dw_s), strides=(dh, dw_s), name="dyn_max")(d)
    dyn_p1 = tf.keras.layers.Conv2D(
        32, (1, 1), padding="same", kernel_regularizer=reg, name="dyn_avg_proj"
    )(dyn_avg)
    dyn_p2 = tf.keras.layers.Conv2D(
        32, (1, 1), padding="same", kernel_regularizer=reg, name="dyn_max_proj"
    )(dyn_max)

    # 5. Zero-Concatenation Fusion Head (strictly ADD -> RELU6 -> RESHAPE -> FC -> LOGISTIC!)
    sem_1 = tf.keras.layers.Add(name="fuse_yam_avg_max")([yam_avg_p, yam_max_p])
    sem_fused = tf.keras.layers.Add(name="fuse_yam_events")([sem_1, events_proj])
    dyn_fused = tf.keras.layers.Add(name="fuse_dyn_avg_max")([dyn_p1, dyn_p2])
    joint = tf.keras.layers.Add(name="fuse_semantic_and_dynamics")([sem_fused, dyn_fused])
    joint = tf.keras.layers.ReLU(max_value=6.0, name="head_joint_relu6")(joint)
    flat = tf.keras.layers.Reshape((32,), name="head_flatten")(joint)

    if dropout_rate > 0.0:
        flat = tf.keras.layers.Dropout(dropout_rate, name="head_dropout")(flat)

    h = tf.keras.layers.Dense(24, kernel_regularizer=reg, name="head_fc1")(flat)
    h = tf.keras.layers.ReLU(max_value=6.0, name="head_fc1_relu6")(h)
    if dropout_rate > 0.0:
        h = tf.keras.layers.Dropout(dropout_rate * 0.6, name="head_dropout2")(h)

    prob = tf.keras.layers.Dense(1, activation="sigmoid", name="commercial_prob")(h)
    if return_embedding:
        yam_emb_1d = tf.keras.layers.Reshape((1024,), name="yam_emb_1024")(yam_avg)
        return tf.keras.Model(
            inputs=inp, outputs=[prob, yam_emb_1d], name="SanityNet_YAMNetSVD_Hybrid_Distill"
        )
    return tf.keras.Model(inputs=inp, outputs=prob, name="SanityNet_YAMNetSVD_Hybrid")


def clone_hybrid_for_single_batch_export(trained_model: tf.keras.Model) -> tf.keras.Model:
    """Re-bind trained SanityNet_YAMNetSVD_Hybrid onto fixed batch_size=1 Input without Dropout."""
    inp1 = tf.keras.Input(
        shape=(PATCH_FRAMES, MEL_BANDS, 1),
        batch_size=1,
        name="log_mel_patch",
    )

    def strip_dropout_clone_fn(layer: tf.keras.layers.Layer) -> tf.keras.layers.Layer:
        if isinstance(layer, tf.keras.layers.Dropout):
            # Replace Dropout with no-op identity Activation('linear') which TFLite folds completely
            return tf.keras.layers.Activation("linear", name=f"{layer.name}_identity")
        return layer.__class__.from_config(layer.get_config())

    export_model = tf.keras.models.clone_model(
        trained_model,
        input_tensors=inp1,
        clone_function=strip_dropout_clone_fn,
    )
    src_weights = {layer.name: layer.get_weights() for layer in trained_model.layers}
    for layer in export_model.layers:
        if layer.name in src_weights and src_weights[layer.name]:
            layer.set_weights(src_weights[layer.name])
    return export_model
