"""SanityNet v5.0 Embedded Architecture: Ultra-Low-FMR CLE YAMNet + 32-Band Modulation + 2-Layer ReLU6 Head.

Designed strictly for the amended BRD (`False Mute Rate < 1.0%`, `Mute Precision >= 90%`) while
preserving `< 1.0%` FP32-vs-INT8 quantization drift and 100% TFLite Micro compatibility:
1. Exact BN-folded AudioSet `YAMNet L1..L8` + distilled `L9..L12` (`r=38`) & `L13..L14` (`r=88`)
   semantic bottleneck (`< 1,465 KB` INT8 `.tflite`, `160 KB` Tensor Arena, 8 TFLM ops, 0 Flex ops).
2. Zero-Cancellation `head_conv1_emb` (`1024 -> 48`) on non-negative `yam_avg_pool` (`emb_4d`) with
   training quantization-noise injection (`GaussianNoise(0.03)`).
3. Zero-Cancellation Fused-`ReLU6` Pretrained AudioSet-48 Event Detectors (`ReLU6(z + 3.0)`).
4. Gain-Invariant 32-Band Temporal Peak-Minus-Mean Spectral Modulation Branch (`MaxPool2D((24,1)) -
   AvgPool2D((24,1))` on `x - Mean(x)`) + Crest-Factor DS-CNN branch (`c_max - c_avg`, `c_avg`),
   separating steady musical beats and film scores from brickwall-compressed commercial voiceovers.
5. Non-Linear 2-Layer `ReLU6` Classifier Head (`48 -> 24 -> 1`) allowing exact piecewise-linear
   `AND-NOT` inhibition (`PureMusic = ReLU6(w_mu * Music - w_sp * Speech)`) inside 32-bit `CONV_2D`
   accumulators without `MUL` scale-squaring quantization loss.
"""

from __future__ import annotations

import numpy as np
import tensorflow as tf

from ml.features.log_mel import MEL_BANDS, PATCH_FRAMES
from ml.training.yamnet_teacher import _YAMNET_LAYER_DEFS, build_mel_input_yamnet


def tk_reg(val: float) -> tf.keras.regularizers.Regularizer:
    return tf.keras.regularizers.l2(val)


def build_bn_folded_distillable_yamnet(
    calibration_patches: np.ndarray,
    rank_512: int = 36,
    rank_1024: int = 78,
    batch_size: int | None = None,
) -> tf.keras.Model:
    """Build BN-folded YAMNet backbone (L1..8 exact, L9..14 activation-SVD) -> (N, 1024)."""
    yam_orig = build_mel_input_yamnet()
    rng = np.random.default_rng(42)

    n_cal = min(512, calibration_patches.shape[0])
    cal_x = calibration_patches[rng.choice(calibration_patches.shape[0], n_cal, replace=False)]

    inp = tf.keras.Input(
        shape=(PATCH_FRAMES, MEL_BANDS, 1),
        batch_size=batch_size,
        name="log_mel_patch",
    )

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

    for idx, (kind, kernel, stride, filters) in enumerate(_YAMNET_LAYER_DEFS, start=1):
        p = f"yam_l{idx}"
        src = f"layer{idx}"
        if kind == "conv":
            w_c = yam_orig.get_layer(f"{src}_conv").get_weights()[0]
            beta, mean, var = yam_orig.get_layer(f"{src}_conv_bn").get_weights()
            inv = 1.0 / np.sqrt(var + 1e-4)
            lc = tf.keras.layers.Conv2D(
                filters,
                kernel,
                strides=stride,
                padding="same",
                use_bias=True,
                trainable=False,
                name=f"{p}_conv_folded",
            )
            x = tf.keras.layers.ReLU(name=f"{p}_conv_relu")(lc(x))
            lc.set_weights(
                [
                    (w_c * inv[np.newaxis, np.newaxis, np.newaxis, :]).astype(np.float32),
                    (beta - mean * inv).astype(np.float32),
                ]
            )
        else:
            w_dw = yam_orig.get_layer(f"{src}_depthwise_conv").get_weights()[0]
            b_d, m_d, v_d = yam_orig.get_layer(f"{src}_depthwise_conv_bn").get_weights()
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

            w_pw = yam_orig.get_layer(f"{src}_pointwise_conv").get_weights()[0]
            beta, mean, var = yam_orig.get_layer(f"{src}_pointwise_conv_bn").get_weights()
            inv_p = 1.0 / np.sqrt(var + 1e-4)
            m_folded = w_pw[0, 0] * inv_p[np.newaxis, :]
            b_folded = beta - mean * inv_p

            cin, cout = int(w_pw.shape[2]), int(w_pw.shape[3])
            rank = rank_1024 if cout >= 1024 else (rank_512 if idx >= 9 else 0)

            if rank > 0 and (cin * rank + rank * cout) < (cin * cout):
                probe = tf.keras.Model(inp, x_dw)
                dw_acts = probe.predict(cal_x, batch_size=128, verbose=0).reshape(-1, cin)
                if dw_acts.shape[0] > 10_000:
                    dw_acts = dw_acts[rng.choice(dw_acts.shape[0], 10_000, replace=False)]

                y_act = dw_acts @ m_folded + b_folded[np.newaxis, :]
                y_mean = np.mean(y_act, axis=0, keepdims=True)
                _, _, vt = np.linalg.svd(y_act - y_mean, full_matrices=False)
                vr = vt[:rank, :].T

                w1 = (m_folded @ vr)[np.newaxis, np.newaxis, :, :].astype(np.float32)
                w2 = (vr.T)[np.newaxis, np.newaxis, :, :].astype(np.float32)
                b2 = (
                    b_folded @ (vr @ vr.T)
                    + y_mean[0] @ (np.eye(cout, dtype=np.float64) - vr @ vr.T)
                ).astype(np.float32)

                pw_u = tf.keras.layers.Conv2D(
                    rank,
                    (1, 1),
                    padding="same",
                    use_bias=False,
                    trainable=True,
                    name=f"{p}_pw_u",
                )
                pw_v = tf.keras.layers.Conv2D(
                    cout,
                    (1, 1),
                    padding="same",
                    use_bias=True,
                    trainable=True,
                    name=f"{p}_pw_v",
                )
                x = tf.keras.layers.ReLU(name=f"{p}_pw_relu")(pw_v(pw_u(x_dw)))
                pw_u.set_weights([w1])
                pw_v.set_weights([w2, b2])
            else:
                pw = tf.keras.layers.Conv2D(
                    cout,
                    (1, 1),
                    padding="same",
                    use_bias=True,
                    trainable=False,
                    name=f"{p}_pw_folded",
                )
                x = tf.keras.layers.ReLU(name=f"{p}_pw_relu")(pw(x_dw))
                pw.set_weights(
                    [
                        m_folded[np.newaxis, np.newaxis, :, :].astype(np.float32),
                        b_folded.astype(np.float32),
                    ]
                )

    yh, yw = int(x.shape[1]), int(x.shape[2])
    avg_pool = tf.keras.layers.AveragePooling2D(
        pool_size=(yh, yw), strides=(yh, yw), name="yam_avg_pool"
    )(x)
    emb_1024 = tf.keras.layers.Reshape((1024,), name="yam_emb_1024")(avg_pool)
    return tf.keras.Model(inputs=inp, outputs=emb_1024, name="YAMNet_BNFolded_SVD")


def build_joint_classifier_graph(
    distilled_backbone: tf.keras.Model,
    audioset_sub_w: np.ndarray,
    audioset_sub_b: np.ndarray,
    dropout_rate: float = 0.38,
    l2_reg: float = 1.1e-2,
    batch_size: int | None = None,
    for_export: bool = False,
) -> tf.keras.Model:
    """Build unified graph fusing YAMNet + AudioSet-48 + 32-Band Spectral Modulation + 2-Layer ReLU6 Head."""
    reg = tk_reg(l2_reg)
    inp = tf.keras.Input(
        shape=(PATCH_FRAMES, MEL_BANDS, 1),
        batch_size=batch_size,
        name="log_mel_patch",
    )

    backbone_c = tf.keras.models.clone_model(distilled_backbone, input_tensors=inp)
    src_w = {layer.name: layer.get_weights() for layer in distilled_backbone.layers}
    for layer in backbone_c.layers:
        if src_w.get(layer.name):
            layer.set_weights(src_w[layer.name])
        layer.trainable = False

    emb_4d = backbone_c.get_layer("yam_avg_pool").output  # (B, 1, 1, 1024), non-negative

    # 1. Direct Zero-Cancellation Semantic Projection (1024 -> 48)
    if not for_export and dropout_rate > 0.0:
        emb_noisy = tf.keras.layers.GaussianNoise(0.03, name="head_int8_noise")(emb_4d)
        emb_in = tf.keras.layers.Dropout(dropout_rate, name="head_emb_drop")(emb_noisy)
    else:
        emb_in = emb_4d

    h_emb = tf.keras.layers.Conv2D(
        48, (1, 1), padding="same", kernel_regularizer=reg, name="head_conv1_emb"
    )(emb_in)

    # 2. Zero-Cancellation Pretrained AudioSet-48 Event Detectors: ReLU6(z + 3.0)
    evt_det = tf.keras.layers.Conv2D(
        audioset_sub_w.shape[1],
        (1, 1),
        padding="same",
        use_bias=True,
        trainable=False,
        name="audioset_top48_events",
    )
    evts = tf.keras.layers.ReLU(max_value=6.0, name="audioset_top48_relu6")(evt_det(emb_4d))
    evt_det.set_weights(
        [
            audioset_sub_w[np.newaxis, np.newaxis, :, :].astype(np.float32),
            (audioset_sub_b + 3.0).astype(np.float32),
        ]
    )
    h_evt = tf.keras.layers.Conv2D(
        48, (1, 1), padding="same", use_bias=False, kernel_regularizer=reg, name="head_conv1_evt"
    )(evts)

    # 3. Gain-Invariant Relative Log-Mel (`x - Mean_HW(x)`)
    p_mean = tf.keras.layers.GlobalAveragePooling2D(keepdims=True, name="crest_patch_mean")(inp)
    neg_c = tf.keras.layers.Conv2D(
        1, (1, 1), padding="same", use_bias=False, trainable=False, name="crest_neg_mean"
    )
    x_rel = tf.keras.layers.Add(name="crest_rel_input")([inp, neg_c(p_mean)])
    neg_c.set_weights([np.array([[[[-1.0]]]], dtype=np.float32)])

    # 3a. Direct 32-Band Temporal Peak-Minus-Mean Spectral Modulation (`(96,64,1) -> (24,32,1) -> (1,1,32)`)
    mod_sub = tf.keras.layers.AveragePooling2D(
        pool_size=(4, 2), strides=(4, 2), name="mod_p24x32"
    )(x_rel)  # (B, 24, 32, 1)
    mod_t_max = tf.keras.layers.MaxPool2D(
        pool_size=(24, 1), strides=(24, 1), name="mod_t_max"
    )(mod_sub)  # (B, 1, 32, 1)
    mod_t_avg = tf.keras.layers.AveragePooling2D(
        pool_size=(24, 1), strides=(24, 1), name="mod_t_avg"
    )(mod_sub)  # (B, 1, 32, 1)
    neg_mod = tf.keras.layers.Conv2D(
        1, (1, 1), padding="same", use_bias=False, trainable=False, name="mod_neg_one"
    )
    mod_diff_2d = tf.keras.layers.Add(name="mod_peak_minus_mean")([mod_t_max, neg_mod(mod_t_avg)])
    neg_mod.set_weights([np.array([[[[-1.0]]]], dtype=np.float32)])
    mod_diff_32 = tf.keras.layers.Reshape((1, 1, 32), name="mod_bands_32")(mod_diff_2d)
    mod_diff_r6 = tf.keras.layers.ReLU(max_value=6.0, name="mod_bands_r6")(mod_diff_32)
    h_mod = tf.keras.layers.Conv2D(
        48,
        (1, 1),
        padding="same",
        use_bias=False,
        kernel_regularizer=tk_reg(l2_reg * 0.6),
        name="mod_bands_proj",
    )(mod_diff_r6)

    # 3b. Parallel Temporal-Envelope Crest-Factor DS-CNN Branch
    d = tf.keras.layers.AveragePooling2D(pool_size=(2, 2), strides=(2, 2), name="crest_p0")(x_rel)
    d = tf.keras.layers.Conv2D(
        16,
        (5, 3),
        strides=(2, 2),
        padding="same",
        kernel_regularizer=tk_reg(l2_reg * 0.2),
        name="crest_c1",
    )(d)
    d = tf.keras.layers.ReLU(max_value=6.0, name="crest_r1")(d)
    d = tf.keras.layers.DepthwiseConv2D(
        (5, 1),
        strides=(2, 2),
        padding="same",
        depthwise_regularizer=tk_reg(l2_reg * 0.2),
        name="crest_dw2",
    )(d)
    d = tf.keras.layers.ReLU(max_value=6.0, name="crest_r2")(d)
    d = tf.keras.layers.Conv2D(
        24,
        (1, 1),
        padding="same",
        kernel_regularizer=tk_reg(l2_reg * 0.2),
        name="crest_pw2",
    )(d)
    d = tf.keras.layers.ReLU(max_value=6.0, name="crest_r3")(d)

    dh, dw_s = int(d.shape[1]), int(d.shape[2])
    c_avg = tf.keras.layers.AveragePooling2D(
        pool_size=(dh, dw_s), strides=(dh, dw_s), name="crest_avg"
    )(d)
    c_max = tf.keras.layers.MaxPool2D(
        pool_size=(dh, dw_s), strides=(dh, dw_s), name="crest_max"
    )(d)

    neg_avg_eye = tf.keras.layers.Conv2D(
        24, (1, 1), padding="same", use_bias=False, trainable=False, name="crest_neg_avg"
    )
    c_diff = tf.keras.layers.Add(name="crest_peak_minus_avg")([c_max, neg_avg_eye(c_avg)])
    neg_avg_eye.set_weights([-np.eye(24, dtype=np.float32)[np.newaxis, np.newaxis, :, :]])

    h_c_diff = tf.keras.layers.Conv2D(
        48, (1, 1), padding="same", use_bias=False, kernel_regularizer=reg, name="crest_diff_proj"
    )(c_diff)
    h_c_lvl = tf.keras.layers.Conv2D(
        48, (1, 1), padding="same", use_bias=False, kernel_regularizer=reg, name="crest_lvl_proj"
    )(c_avg)

    # 4. 2-Layer Non-Linear ReLU6 Fusion Head (48 -> 24 -> 1)
    #    Enables exact piecewise-linear AND-NOT inhibition (e.g. Music AND NOT Speech) in int32!
    sem = tf.keras.layers.Add(name="head_fuse_sem")([h_emb, h_evt])
    dyn_0 = tf.keras.layers.Add(name="head_fuse_dyn0")([h_c_diff, h_c_lvl])
    dyn = tf.keras.layers.Add(name="head_fuse_dyn")([dyn_0, h_mod])
    h1 = tf.keras.layers.Add(name="head_fuse_all")([sem, dyn])
    h1 = tf.keras.layers.ReLU(max_value=6.0, name="head_h1_relu6")(h1)

    if not for_export and dropout_rate > 0.0:
        h1 = tf.keras.layers.Dropout(dropout_rate * 0.45, name="head_h1_drop")(h1)

    h2 = tf.keras.layers.Conv2D(
        24,
        (1, 1),
        padding="same",
        kernel_regularizer=tk_reg(l2_reg * 0.7),
        name="head_h2_conv",
    )(h1)
    h2 = tf.keras.layers.ReLU(max_value=6.0, name="head_h2_relu6")(h2)

    if not for_export and dropout_rate > 0.0:
        h2 = tf.keras.layers.Dropout(dropout_rate * 0.25, name="head_out_drop")(h2)

    prob_4d = tf.keras.layers.Conv2D(
        1,
        (1, 1),
        padding="same",
        activation="sigmoid",
        kernel_regularizer=tk_reg(l2_reg * 0.7),
        name="head_prob_conv",
    )(h2)
    prob = tf.keras.layers.Reshape((1,), name="commercial_prob")(prob_4d)
    return tf.keras.Model(inputs=inp, outputs=prob, name="SanityNet_v5_UltraLowFMR_INT8")


def build_equalized_export_model(
    trained_model: tf.keras.Model,
    distilled_backbone: tf.keras.Model,
    audioset_sub_w: np.ndarray,
    audioset_sub_b: np.ndarray,
    calibration_patches: np.ndarray,
) -> tf.keras.Model:
    """Build batch=1 export graph and run Dead-Channel-Safe CLE + SVD balancing."""
    export_m = build_joint_classifier_graph(
        distilled_backbone=distilled_backbone,
        audioset_sub_w=audioset_sub_w,
        audioset_sub_b=audioset_sub_b,
        dropout_rate=0.0,
        l2_reg=1e-4,
        batch_size=1,
        for_export=True,
    )

    src_map = {layer.name: layer.get_weights() for layer in trained_model.layers}
    for layer in export_m.layers:
        if src_map.get(layer.name):
            layer.set_weights(src_map[layer.name])

    rng = np.random.default_rng(1234)
    n_cal = min(256, calibration_patches.shape[0])
    cal_sub = calibration_patches[
        rng.choice(calibration_patches.shape[0], size=n_cal, replace=False)
    ]
    layer_names = {layer.name for layer in export_m.layers}

    for idx in range(2, 15):
        p = f"yam_l{idx}"
        dw_layer = export_m.get_layer(f"{p}_dw_folded")
        dw_relu_out = export_m.get_layer(f"{p}_dw_relu").output
        has_svd = f"{p}_pw_u" in layer_names
        pw_first = export_m.get_layer(f"{p}_pw_u" if has_svd else f"{p}_pw_folded")

        act_dw = tf.keras.Model(export_m.input, dw_relu_out).predict(
            cal_sub, batch_size=1, verbose=0
        )
        p999 = np.percentile(act_dw, 99.9, axis=(0, 1, 2))
        active = p999[p999 > 0.10]
        target = float(np.median(active)) if active.size > 0 else 2.2
        s_dw = np.where(
            p999 > 0.08, np.clip(p999 / max(target, 0.5), 0.5, 10.0), 1.0
        ).astype(np.float64)

        w_dw, b_dw = dw_layer.get_weights()
        dw_layer.set_weights(
            [
                (w_dw.astype(np.float64) / s_dw[np.newaxis, np.newaxis, :, np.newaxis]).astype(
                    np.float32
                ),
                (b_dw.astype(np.float64) / s_dw).astype(np.float32),
            ]
        )
        pw_w_list = pw_first.get_weights()
        pw_w_list[0] = (
            pw_w_list[0].astype(np.float64) * s_dw[np.newaxis, np.newaxis, :, np.newaxis]
        ).astype(np.float32)
        pw_first.set_weights(pw_w_list)

        if has_svd:
            pw_u_layer = export_m.get_layer(f"{p}_pw_u")
            pw_v_layer = export_m.get_layer(f"{p}_pw_v")
            act_u = tf.keras.Model(export_m.input, pw_u_layer.output).predict(
                cal_sub, batch_size=1, verbose=0
            )
            p999_u = np.percentile(np.abs(act_u), 99.9, axis=(0, 1, 2))
            s_u = np.maximum(p999_u / 2.0, 0.15).astype(np.float64)

            w_u = pw_u_layer.get_weights()[0].astype(np.float64)
            w_v, b_v = pw_v_layer.get_weights()
            pw_u_layer.set_weights(
                [(w_u / s_u[np.newaxis, np.newaxis, np.newaxis, :]).astype(np.float32)]
            )
            pw_v_layer.set_weights(
                [
                    (w_v.astype(np.float64) * s_u[np.newaxis, np.newaxis, :, np.newaxis]).astype(
                        np.float32
                    ),
                    b_v,
                ]
            )

    l14_v = export_m.get_layer("yam_l14_pw_v")
    act_14 = tf.keras.Model(export_m.input, export_m.get_layer("yam_l14_pw_relu").output).predict(
        cal_sub, batch_size=1, verbose=0
    )
    p14 = np.percentile(act_14, 99.9, axis=(0, 1, 2))
    s14 = np.where(p14 > 0.08, np.clip(p14 / 2.2, 0.5, 10.0), 1.0).astype(np.float64)

    w14, b14 = l14_v.get_weights()
    l14_v.set_weights(
        [
            (w14.astype(np.float64) / s14[np.newaxis, np.newaxis, np.newaxis, :]).astype(
                np.float32
            ),
            (b14.astype(np.float64) / s14).astype(np.float32),
        ]
    )
    for consumer_name in ("head_conv1_emb", "audioset_top48_events"):
        c_layer = export_m.get_layer(consumer_name)
        cw = c_layer.get_weights()
        cw[0] = (cw[0].astype(np.float64) * s14[np.newaxis, np.newaxis, :, np.newaxis]).astype(
            np.float32
        )
        c_layer.set_weights(cw)

    ref_p = trained_model.predict(cal_sub[:32], batch_size=32, verbose=0).reshape(-1)
    eq_p = export_m.predict(cal_sub[:32], batch_size=1, verbose=0).reshape(-1)
    max_cle_diff = float(np.max(np.abs(ref_p - eq_p)))
    if max_cle_diff > 1e-4:
        raise RuntimeError(f"Cross-Layer Equalization FP32 parity check failed: {max_cle_diff}")

    return export_m
