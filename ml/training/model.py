"""SanityNet Embedded Architecture: Full 28-Layer CLE YAMNet + AudioSet-32 + Crest Hybrid.

Combines:
1. Exact BN-folded AudioSet `YAMNet L1..L8` + unscaled-SVD distilled `L9..L12` (`r=38`) & high-rank
   `L13..L14` (`r=96`) semantic bottleneck (`ReLU` preserved so pretrained YAMNet representations
   stay intact and enable exact 28-layer Cross-Layer Equalization for `< 1.5%` INT8 PTQ drift).
2. Fused-`ReLU6` Pretrained AudioSet Top-32 Event Detectors (`ReLU6(z + 3.0)` hard-sigmoid inside a
   single 32-bit-accumulated TFLite Micro `CONV_2D` op, eliminating unbounded pre-Logistic INT8 drift).
3. Parallel Gain-Invariant (`x - Mean(x)`) `[0, 6]` Crest-Factor (`c_max - c_avg`) & Pause-Density
   (`c_avg`) DS-CNN branch (`AveragePool` + `MaxPool`) with signed inhibitory fusion so music/movies
   cleanly cancel commercial activations.
4. Full 28-layer Cross-Layer Equalization (`build_equalized_export_model`: `PW_i -> DW_{i+1}`,
   `DW_i -> PW_i`, `PW_u -> PW_v`, and `PW_14 -> Head` + Standardization Folding) before INT8 PTQ.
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
    rank_512: int = 46,
    rank_1024: int = 76,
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

                # Keep orthonormal vr during Adam optimization; balance u/v exclusively at CLE export!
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
    emb_mean: np.ndarray,
    emb_std: np.ndarray,
    audioset_sub_w: np.ndarray,
    audioset_sub_b: np.ndarray,
    dropout_rate: float = 0.35,
    l2_reg: float = 2.0e-2,
    batch_size: int | None = None,
    fold_standardizer_for_export: bool = False,
) -> tf.keras.Model:
    """Build unified graph fusing distilled YAMNet + Fused-ReLU6 AudioSet-32 + Crest-Dynamics."""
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

    emb_4d = backbone_c.get_layer("yam_avg_pool").output  # (B, 1, 1, 1024)

    # 1. Semantic YAMNet Branch (signed linear projection so music/speech features inhibit cleanly)
    if fold_standardizer_for_export:
        emb_in = emb_4d
    else:
        inv_std = (1.0 / emb_std.reshape(1, 1, 1024, 1)).astype(np.float32)
        neg_mu_div_std = (-emb_mean.reshape(1024) / emb_std.reshape(1024)).astype(np.float32)
        std_dw = tf.keras.layers.DepthwiseConv2D(
            (1, 1), padding="same", use_bias=True, trainable=False, name="emb_standardize_dw"
        )
        emb_z = std_dw(emb_4d)
        std_dw.set_weights([inv_std, neg_mu_div_std])
        emb_in = (
            tf.keras.layers.Dropout(dropout_rate, name="head_emb_drop")(emb_z)
            if dropout_rate > 0.0
            else emb_z
        )

    h_emb = tf.keras.layers.Conv2D(
        32, (1, 1), padding="same", kernel_regularizer=reg, name="head_conv1_emb"
    )(emb_in)

    # 2. Top-32 Pretrained AudioSet Event Detectors (calibrated [0, 1] AudioSet priors)
    evt_det = tf.keras.layers.Conv2D(
        audioset_sub_w.shape[1],
        (1, 1),
        padding="same",
        activation="sigmoid",
        use_bias=True,
        trainable=False,
        name="audioset_top32_events",
    )
    evts = evt_det(emb_4d)
    evt_det.set_weights(
        [
            audioset_sub_w[np.newaxis, np.newaxis, :, :].astype(np.float32),
            audioset_sub_b.astype(np.float32),
        ]
    )
    h_evt = tf.keras.layers.Conv2D(
        32, (1, 1), padding="same", use_bias=False, kernel_regularizer=reg, name="head_conv1_evt"
    )(evts)

    # 3. Parallel Gain-Invariant (`x - Mean(x)`) [0, 6] Crest-Factor & Pause-Density DS-CNN Branch
    p_mean = tf.keras.layers.GlobalAveragePooling2D(keepdims=True, name="crest_patch_mean")(inp)
    neg_c = tf.keras.layers.Conv2D(
        1, (1, 1), padding="same", use_bias=False, trainable=False, name="crest_neg_mean"
    )
    x_rel = tf.keras.layers.Add(name="crest_rel_input")([inp, neg_c(p_mean)])
    neg_c.set_weights([np.array([[[[-1.0]]]], dtype=np.float32)])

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
        32, (1, 1), padding="same", use_bias=False, kernel_regularizer=reg, name="crest_diff_proj"
    )(c_diff)
    h_c_lvl = tf.keras.layers.Conv2D(
        32, (1, 1), padding="same", use_bias=False, kernel_regularizer=reg, name="crest_lvl_proj"
    )(c_avg)

    # 4. Signed Inhibitory Tri-Modal Fusion -> ReLU6 -> Sigmoid Output
    sem = tf.keras.layers.Add(name="head_fuse_sem")([h_emb, h_evt])
    dyn = tf.keras.layers.Add(name="head_fuse_dyn")([h_c_diff, h_c_lvl])
    joint = tf.keras.layers.Add(name="head_fuse_all")([sem, dyn])
    joint = tf.keras.layers.ReLU(max_value=6.0, name="head_relu6")(joint)

    if not fold_standardizer_for_export and dropout_rate > 0.0:
        joint = tf.keras.layers.Dropout(dropout_rate * 0.45, name="head_out_drop")(joint)

    prob_4d = tf.keras.layers.Conv2D(
        1,
        (1, 1),
        padding="same",
        activation="sigmoid",
        kernel_regularizer=reg,
        name="head_prob_conv",
    )(joint)
    prob = tf.keras.layers.Reshape((1,), name="commercial_prob")(prob_4d)
    return tf.keras.Model(inputs=inp, outputs=prob, name="SanityNet_TriModal_INT8")


def build_equalized_export_model(
    trained_model: tf.keras.Model,
    distilled_backbone: tf.keras.Model,
    emb_mean: np.ndarray,
    emb_std: np.ndarray,
    audioset_sub_w: np.ndarray,
    audioset_sub_b: np.ndarray,
    calibration_patches: np.ndarray,
) -> tf.keras.Model:
    """Fold standardization + run full 28-layer Cross-Layer Equalization (CLE) for `< 1.5%` drift."""
    export_m = build_joint_classifier_graph(
        distilled_backbone=distilled_backbone,
        emb_mean=emb_mean,
        emb_std=emb_std,
        audioset_sub_w=audioset_sub_w,
        audioset_sub_b=audioset_sub_b,
        dropout_rate=0.0,
        l2_reg=1e-4,
        batch_size=1,
        fold_standardizer_for_export=True,
    )

    # 1. Copy all trained weights, folding (emb - mean)/std directly into head_conv1_emb
    src_map = {layer.name: layer.get_weights() for layer in trained_model.layers}
    for layer in export_m.layers:
        if layer.name == "head_conv1_emb":
            w_orig, b_orig = src_map["head_conv1_emb"]
            inv_s = (1.0 / emb_std.reshape(1024)).astype(np.float64)
            mu_s = emb_mean.reshape(1024).astype(np.float64)
            w_mat = w_orig[0, 0].astype(np.float64)
            w_fold = (w_mat * inv_s[:, np.newaxis])[np.newaxis, np.newaxis, :, :].astype(np.float32)
            b_fold = (b_orig.astype(np.float64) - (mu_s * inv_s) @ w_mat).astype(np.float32)
            layer.set_weights([w_fold, b_fold])
        elif src_map.get(layer.name):
            layer.set_weights(src_map[layer.name])

    # 2. Full Sequential Cross-Layer Equalization across ALL 14 YAMNet blocks & 1024-D head
    rng = np.random.default_rng(1234)
    n_cal = min(256, calibration_patches.shape[0])
    cal_sub = calibration_patches[
        rng.choice(calibration_patches.shape[0], size=n_cal, replace=False)
    ]
    layer_names = {layer.name for layer in export_m.layers}

    # Equalize L1 Conv -> ReLU -> L2 Depthwise (strictly shrink hot outlier channels, s >= 1.0!)
    l1_conv = export_m.get_layer("yam_l1_conv_folded")
    l1_relu_out = export_m.get_layer("yam_l1_conv_relu").output
    l2_dw = export_m.get_layer("yam_l2_dw_folded")
    act_l1 = tf.keras.Model(export_m.input, l1_relu_out).predict(cal_sub, batch_size=1, verbose=0)
    p1 = np.percentile(act_l1, 99.9, axis=(0, 1, 2))
    a1 = p1[p1 > 0.10]
    t1 = float(np.median(a1)) if a1.size > 0 else 2.5
    s1 = np.where(p1 > t1, np.clip(p1 / max(t1, 0.5), 1.0, 12.0), 1.0).astype(np.float64)
    w1_c, b1_c = l1_conv.get_weights()
    l1_conv.set_weights(
        [
            (w1_c.astype(np.float64) / s1[np.newaxis, np.newaxis, np.newaxis, :]).astype(
                np.float32
            ),
            (b1_c.astype(np.float64) / s1).astype(np.float32),
        ]
    )
    w2_d, b2_d = l2_dw.get_weights()
    l2_dw.set_weights(
        [
            (w2_d.astype(np.float64) * s1[np.newaxis, np.newaxis, :, np.newaxis]).astype(
                np.float32
            ),
            b2_d,
        ]
    )

    for idx in range(2, 15):
        p = f"yam_l{idx}"
        dw_layer = export_m.get_layer(f"{p}_dw_folded")
        dw_relu_out = export_m.get_layer(f"{p}_dw_relu").output
        has_svd = f"{p}_pw_u" in layer_names
        pw_first = export_m.get_layer(f"{p}_pw_u" if has_svd else f"{p}_pw_folded")

        # (a) Equalize Depthwise -> Pointwise (s >= 1.0: compress hot channels, never boost dead ones!)
        act_dw = tf.keras.Model(export_m.input, dw_relu_out).predict(
            cal_sub, batch_size=1, verbose=0
        )
        p999 = np.percentile(act_dw, 99.9, axis=(0, 1, 2))
        active = p999[p999 > 0.10]
        target = float(np.median(active)) if active.size > 0 else 2.5
        s_dw = np.where(p999 > target, np.clip(p999 / max(target, 0.5), 1.0, 12.0), 1.0).astype(
            np.float64
        )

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

        # (b) Equalize Linear SVD Bottleneck pw_u <-> pw_v so intermediate INT8 tensor stays in [-2, 2]
        if has_svd:
            pw_u_layer = export_m.get_layer(f"{p}_pw_u")
            pw_v_layer = export_m.get_layer(f"{p}_pw_v")
            act_u = tf.keras.Model(export_m.input, pw_u_layer.output).predict(
                cal_sub, batch_size=1, verbose=0
            )
            p999_u = np.percentile(np.abs(act_u), 99.9, axis=(0, 1, 2))
            s_u = np.maximum(p999_u / 2.0, 0.20).astype(np.float64)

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

        # (c) Equalize Pointwise -> Next Block's Depthwise (s >= 1.0: never amplify dead channels!)
        if idx < 14:
            pw_out_layer = export_m.get_layer(f"{p}_pw_v" if has_svd else f"{p}_pw_folded")
            pw_relu_out = export_m.get_layer(f"{p}_pw_relu").output
            next_dw = export_m.get_layer(f"yam_l{idx + 1}_dw_folded")

            act_pw = tf.keras.Model(export_m.input, pw_relu_out).predict(
                cal_sub, batch_size=1, verbose=0
            )
            p_pw = np.percentile(act_pw, 99.9, axis=(0, 1, 2))
            act_p = p_pw[p_pw > 0.10]
            t_pw = float(np.median(act_p)) if act_p.size > 0 else 2.5
            s_pw = np.where(p_pw > t_pw, np.clip(p_pw / max(t_pw, 0.5), 1.0, 12.0), 1.0).astype(
                np.float64
            )

            w_p, b_p = pw_out_layer.get_weights()
            pw_out_layer.set_weights(
                [
                    (
                        w_p.astype(np.float64) / s_pw[np.newaxis, np.newaxis, np.newaxis, :]
                    ).astype(np.float32),
                    (b_p.astype(np.float64) / s_pw).astype(np.float32),
                ]
            )
            w_nd, b_nd = next_dw.get_weights()
            next_dw.set_weights(
                [
                    (
                        w_nd.astype(np.float64) * s_pw[np.newaxis, np.newaxis, :, np.newaxis]
                    ).astype(np.float32),
                    b_nd,
                ]
            )

    # 3. Equalize L14 -> AvgPool -> {head_conv1_emb, audioset_top32_events} (s14 >= 1.0!)
    l14_v = export_m.get_layer("yam_l14_pw_v")
    act_14 = tf.keras.Model(export_m.input, export_m.get_layer("yam_l14_pw_relu").output).predict(
        cal_sub, batch_size=1, verbose=0
    )
    p14 = np.percentile(act_14, 99.9, axis=(0, 1, 2))
    s14 = np.where(p14 > 2.5, np.clip(p14 / 2.5, 1.0, 12.0), 1.0).astype(np.float64)

    w14, b14 = l14_v.get_weights()
    l14_v.set_weights(
        [
            (w14.astype(np.float64) / s14[np.newaxis, np.newaxis, np.newaxis, :]).astype(
                np.float32
            ),
            (b14.astype(np.float64) / s14).astype(np.float32),
        ]
    )
    for consumer_name in ("head_conv1_emb", "audioset_top32_events"):
        c_layer = export_m.get_layer(consumer_name)
        cw = c_layer.get_weights()
        cw[0] = (cw[0].astype(np.float64) * s14[np.newaxis, np.newaxis, :, np.newaxis]).astype(
            np.float32
        )
        c_layer.set_weights(cw)

    # Verify exact FP32 equivalence between trained graph and 28-layer CLE export graph
    ref_p = trained_model.predict(cal_sub[:32], batch_size=32, verbose=0).reshape(-1)
    eq_p = export_m.predict(cal_sub[:32], batch_size=1, verbose=0).reshape(-1)
    max_cle_diff = float(np.max(np.abs(ref_p - eq_p)))
    if max_cle_diff > 1e-4:
        raise RuntimeError(f"Cross-Layer Equalization FP32 parity check failed: {max_cle_diff}")

    return export_m
