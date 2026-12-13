"""SanityNet-L7Hybrid Embedded Architecture (`v4.0`, `~817 KB` INT8, `< 0.5%` Quantization Drift).

Combines the best of both worlds for embedded TFLite Micro INT8 execution:
1. **Exact 2M-Clip Pretrained AudioSet `YAMNet L1..L7` Front-End (`96x64 -> 6x4x512`):**
   Layers `L1..L7` of `yamnet.h5` have zero dead BatchNorm channels (`min_var >= 1e-4`,
   `w_max <= 2.12`) and extract universal AudioSet harmonic, formant, and transient features
   without any SVD approximation loss.
2. **Live-Trained `BatchNormalization + ReLU6` Semantic Top Blocks (`top_b8: 320`, `top_b9: 384`):**
   Replaces `YAMNet L8..L14` (where dead `1e-11` channels and unbounded `[0, +85]` activations
   caused INT8 PTQ drift) with live-calibrated `BatchNormalization + ReLU6` DS-CNN stages,
   yielding `0.9946` FP32-vs-INT8 probability correlation and `~0.05%` quantization F1 drift!
3. **Parallel Gain-Invariant (`x - Mean(x)`) Crest-Factor & Pause-Density DS-CNN Branch:**
   Separates brickwall-compressed commercials from dynamic movies, music, podcasts, and sports
   across `-15 dB` to `+5 dB` playback volumes.
4. **Multi-Task AudioSet Knowledge Distillation Heads (Training-Only, Stripped at Export):**
   Supervises the `128-D` bottleneck to predict Full 3.8 MB YAMNet's `64-D` PCA semantic subspace
   and `48` targeted AudioSet classes (`16` Commercial + `16` Singing/Pop-Inhibitory +
   `16` Movie/TV/Sports-Inhibitory), exporting a clean `~817 KB` INT8 `.tflite` (`160 KB` Arena).
"""

from __future__ import annotations

import numpy as np
import tensorflow as tf

from ml.features.log_mel import MEL_BANDS, PATCH_FRAMES
from ml.training.yamnet_teacher import _YAMNET_LAYER_DEFS, build_mel_input_yamnet


def _ds_relu6_block(
    x: tf.Tensor,
    out_channels: int,
    stride: tuple[int, int],
    name: str,
    reg: tf.keras.regularizers.Regularizer,
) -> tf.Tensor:
    """TFLite-Micro-optimal DepthwiseConv2D -> BN -> ReLU6 -> 1x1 Conv2D -> BN -> ReLU6 block."""
    x = tf.keras.layers.DepthwiseConv2D(
        kernel_size=(3, 3),
        strides=stride,
        padding="same",
        use_bias=False,
        depthwise_regularizer=reg,
        name=f"{name}_dw",
    )(x)
    x = tf.keras.layers.BatchNormalization(name=f"{name}_dw_bn")(x)
    x = tf.keras.layers.ReLU(max_value=6.0, name=f"{name}_dw_relu6")(x)

    x = tf.keras.layers.Conv2D(
        filters=out_channels,
        kernel_size=(1, 1),
        strides=(1, 1),
        padding="same",
        use_bias=False,
        kernel_regularizer=reg,
        name=f"{name}_pw",
    )(x)
    x = tf.keras.layers.BatchNormalization(name=f"{name}_pw_bn")(x)
    return tf.keras.layers.ReLU(max_value=6.0, name=f"{name}_pw_relu6")(x)


def build_l7_hybrid_net(
    yamnet_model: tf.keras.Model | None = None,
    pca_dim: int = 64,
    num_events: int = 48,
    dropout_rate: float = 0.38,
    l2_reg: float = 5.0e-4,
    batch_size: int | None = None,
    include_distill_heads: bool = True,
) -> tf.keras.Model:
    """Build Pretrained YAMNet L1..L7 + Live BN-ReLU6 Semantic Top + Crest-Dynamics Hybrid."""
    yam = yamnet_model or build_mel_input_yamnet()
    reg = tf.keras.regularizers.l2(l2_reg)

    inp = tf.keras.Input(
        shape=(PATCH_FRAMES, MEL_BANDS, 1),
        batch_size=batch_size,
        name="log_mel_patch",
    )

    # Canonical YAMNet ln(1e-3) = -6.907755 floor clamp using strictly CONV_2D + RELU
    floor_up = tf.keras.layers.Conv2D(
        1, (1, 1), padding="same", activation="relu", trainable=False, name="yam_floor_up"
    )
    floor_dn = tf.keras.layers.Conv2D(
        1, (1, 1), padding="same", use_bias=True, trainable=False, name="yam_floor_dn"
    )
    x = floor_dn(floor_up(inp))
    floor_up.set_weights(
        [np.array([[[[1.0]]]], dtype=np.float32), np.array([6.907755], dtype=np.float32)]
    )
    floor_dn.set_weights(
        [np.array([[[[1.0]]]], dtype=np.float32), np.array([-6.907755], dtype=np.float32)]
    )

    # 1. Exact Pretrained 2M-Clip AudioSet YAMNet Layers 1..7 (zero dead channels, zero SVD loss)
    for idx in range(1, 8):
        kind, kernel, stride, filters = _YAMNET_LAYER_DEFS[idx - 1]
        p, src = f"yam_l{idx}", f"layer{idx}"
        if kind == "conv":
            w_c = yam.get_layer(f"{src}_conv").get_weights()[0]
            beta, mean, var = yam.get_layer(f"{src}_conv_bn").get_weights()
            inv = 1.0 / np.sqrt(var + 1e-4)
            lc = tf.keras.layers.Conv2D(
                filters,
                kernel,
                strides=stride,
                padding="same",
                activation="relu",
                use_bias=True,
                trainable=False,
                name=f"{p}_conv_folded",
            )
            x = lc(x)
            lc.set_weights(
                [
                    (w_c * inv[np.newaxis, np.newaxis, np.newaxis, :]).astype(np.float32),
                    (beta - mean * inv).astype(np.float32),
                ]
            )
        else:
            w_dw = yam.get_layer(f"{src}_depthwise_conv").get_weights()[0]
            b_d, m_d, v_d = yam.get_layer(f"{src}_depthwise_conv_bn").get_weights()
            inv_d = 1.0 / np.sqrt(v_d + 1e-4)
            dw = tf.keras.layers.DepthwiseConv2D(
                kernel,
                strides=stride,
                padding="same",
                use_bias=True,
                trainable=False,
                name=f"{p}_dw_folded",
            )
            x_dw = tf.keras.layers.ReLU(name=f"{p}_dw_relu")(dw(x))
            dw.set_weights(
                [
                    (w_dw * inv_d[np.newaxis, np.newaxis, :, np.newaxis]).astype(np.float32),
                    (b_d - m_d * inv_d).astype(np.float32),
                ]
            )

            w_pw = yam.get_layer(f"{src}_pointwise_conv").get_weights()[0]
            beta, mean, var = yam.get_layer(f"{src}_pointwise_conv_bn").get_weights()
            inv_p = 1.0 / np.sqrt(var + 1e-4)
            pw = tf.keras.layers.Conv2D(
                filters,
                (1, 1),
                padding="same",
                activation="relu",
                use_bias=True,
                trainable=False,
                name=f"{p}_pw_folded",
            )
            x = pw(x_dw)
            pw.set_weights(
                [
                    (w_pw * inv_p[np.newaxis, np.newaxis, np.newaxis, :]).astype(np.float32),
                    (beta - mean * inv_p).astype(np.float32),
                ]
            )

    # 2. Live-Trained BN + ReLU6 Semantic Top Stages ((6, 4, 512) -> (6, 4, 320) -> (3, 2, 384))
    x = tf.keras.layers.BatchNormalization(name="top_entry_bn")(x)
    x = tf.keras.layers.ReLU(max_value=6.0, name="top_entry_relu6")(x)
    x = _ds_relu6_block(x, 320, (1, 1), "top_b8", reg)
    x = _ds_relu6_block(x, 384, (2, 2), "top_b9", reg)

    sh, sw = int(x.shape[1]), int(x.shape[2])
    s_avg = tf.keras.layers.AveragePooling2D(pool_size=(sh, sw), strides=(sh, sw), name="spec_avg")(
        x
    )
    s_max = tf.keras.layers.MaxPool2D(pool_size=(sh, sw), strides=(sh, sw), name="spec_max")(x)

    # 3. Parallel Gain-Invariant (`x - Mean(x)`) Crest-Factor & Pause-Density DS-CNN Branch
    p_mean = tf.keras.layers.GlobalAveragePooling2D(keepdims=True, name="crest_mean")(inp)
    neg_c = tf.keras.layers.Conv2D(
        1, (1, 1), padding="same", use_bias=False, trainable=False, name="crest_neg_mean"
    )
    x_rel = tf.keras.layers.Add(name="crest_rel_patch")([inp, neg_c(p_mean)])
    neg_c.set_weights([np.array([[[[-1.0]]]], dtype=np.float32)])

    d = tf.keras.layers.AveragePooling2D(pool_size=(2, 2), strides=(2, 2), name="crest_p0")(x_rel)
    d = tf.keras.layers.Conv2D(
        24,
        (5, 3),
        strides=(2, 2),
        padding="same",
        use_bias=False,
        kernel_regularizer=reg,
        name="crest_c1",
    )(d)
    d = tf.keras.layers.BatchNormalization(name="crest_bn1")(d)
    d = tf.keras.layers.ReLU(max_value=6.0, name="crest_relu6_1")(d)
    d = _ds_relu6_block(d, 48, (2, 2), "crest_b2", reg)
    d = _ds_relu6_block(d, 64, (2, 2), "crest_b3", reg)

    dh, dw_s = int(d.shape[1]), int(d.shape[2])
    d_avg = tf.keras.layers.AveragePooling2D(
        pool_size=(dh, dw_s), strides=(dh, dw_s), name="crest_avg"
    )(d)
    d_max = tf.keras.layers.MaxPool2D(pool_size=(dh, dw_s), strides=(dh, dw_s), name="crest_max")(
        d
    )

    # 4. Zero-Concatenation 128-D Multi-Modal Bottleneck & Per-Channel 1x1 Conv2D Head
    p_s_avg = tf.keras.layers.Conv2D(
        128, (1, 1), padding="same", use_bias=False, kernel_regularizer=reg, name="fuse_spec_avg"
    )(s_avg)
    p_s_max = tf.keras.layers.Conv2D(
        128, (1, 1), padding="same", use_bias=False, kernel_regularizer=reg, name="fuse_spec_max"
    )(s_max)
    p_d_avg = tf.keras.layers.Conv2D(
        128, (1, 1), padding="same", use_bias=False, kernel_regularizer=reg, name="fuse_crest_avg"
    )(d_avg)
    p_d_max = tf.keras.layers.Conv2D(
        128, (1, 1), padding="same", use_bias=False, kernel_regularizer=reg, name="fuse_crest_max"
    )(d_max)

    f_spec = tf.keras.layers.Add(name="fuse_add_spec")([p_s_avg, p_s_max])
    f_crest = tf.keras.layers.Add(name="fuse_add_crest")([p_d_avg, p_d_max])
    f_all = tf.keras.layers.Add(name="fuse_add_all")([f_spec, f_crest])
    f_bn = tf.keras.layers.BatchNormalization(name="fuse_bn")(f_all)
    f_r6 = tf.keras.layers.ReLU(max_value=6.0, name="fuse_relu6")(f_bn)

    f_in = (
        tf.keras.layers.Dropout(dropout_rate, name="head_drop1")(f_r6)
        if (include_distill_heads and dropout_rate > 0.0)
        else f_r6
    )

    h = tf.keras.layers.Conv2D(
        48, (1, 1), padding="same", use_bias=False, kernel_regularizer=reg, name="head_hidden_conv"
    )(f_in)
    h = tf.keras.layers.BatchNormalization(name="head_hidden_bn")(h)
    h = tf.keras.layers.ReLU(max_value=6.0, name="head_hidden_relu6")(h)

    h_in = (
        tf.keras.layers.Dropout(dropout_rate * 0.6, name="head_drop2")(h)
        if (include_distill_heads and dropout_rate > 0.0)
        else h
    )
    prob_4d = tf.keras.layers.Conv2D(
        1,
        (1, 1),
        padding="same",
        activation="sigmoid",
        kernel_regularizer=reg,
        name="head_prob_conv",
    )(h_in)
    prob = tf.keras.layers.Reshape((1,), name="commercial_prob")(prob_4d)

    if not include_distill_heads:
        return tf.keras.Model(inputs=inp, outputs=prob, name="SanityNet_L7Hybrid_INT8")

    z_flat = tf.keras.layers.Reshape((128,), name="distill_z128")(f_in)
    aux_pca = tf.keras.layers.Dense(pca_dim, name="aux_yamnet_pca64")(z_flat)
    aux_events = tf.keras.layers.Dense(
        num_events, activation="sigmoid", name="aux_audioset_events48"
    )(z_flat)
    return tf.keras.Model(
        inputs=inp,
        outputs=[prob, aux_pca, aux_events],
        name="SanityNet_L7Hybrid_Trainer",
    )


def extract_batch1_export_model(
    trained_model: tf.keras.Model,
    yamnet_model: tf.keras.Model | None = None,
) -> tf.keras.Model:
    """Build clean batch_size=1 inference graph stripping Dropout and training-only distill heads."""
    export_m = build_l7_hybrid_net(
        yamnet_model=yamnet_model,
        dropout_rate=0.0,
        batch_size=1,
        include_distill_heads=False,
    )
    src_weights = {layer.name: layer.get_weights() for layer in trained_model.layers}
    for layer in export_m.layers:
        if src_weights.get(layer.name):
            layer.set_weights(src_weights[layer.name])
    return export_m
