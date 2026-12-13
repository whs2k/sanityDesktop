# Sanity INT8 Offline Benchmark & Hardware Go/No-Go Scorecard

- **Model Artifact:** `ml/artifacts/sanity_ad_detector_int8.tflite` (`821.87 KB`)
- **TFLite Micro Tensor Arena:** `160.12 KB` (Operators: `ADD, AVERAGE_POOL_2D, CONV_2D, DEPTHWISE_CONV_2D, LOGISTIC, MAX_POOL_2D, MEAN, MUL, RESHAPE`)
- **Frozen Test Set:** `148` source-isolated clips + `8` continuous multi-minute streams (`940.8s` evaluated)

## 1. Section 5 Hardware Go/No-Go Gate Summary

| Metric | Measured (INT8) | P0 PoC Target | P2 / Hardware Go-Gate | P0 Status | P2 Go-Gate Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **False Mute Rate (FMR)** | `32.17%` | `< 5.0%` | `< 1.5%` | **FAIL** | **FAIL** |
| **Commercial Recall (Mute Coverage)** | `29.17%` | `>= 75.0%` | `>= 88.0%` | **FAIL** | **FAIL** |
| **Median Time-to-Mute** | `1.04s` | `< 3.0s` | `< 2.0s` | **PASS** | **PASS** |
| **Median Time-to-Unmute** | `1.93s` | `< 2.5s` | `< 1.5s` | **PASS** | **FAIL** |
| **Quantization F1 Drift (FP32 vs INT8)** | `0.56%` | `< 2.5%` | `< 1.5%` | **PASS** | **PASS** |
| **Desktop CPU Overhead (Apple Silicon)** | `0.08%` (`0.38 ms/hop`) | `< 10.0%` | `< 5.0%` | **PASS** | **PASS** |
| **Embedded Feasibility (TFLM Ops & Arena)** | `0 Flex ops, 160.12 KB` | `< 1,500 KB` | `< 1,000 KB` | **PASS** | **PASS** |

### Overall P0 MVP Gate: **FAIL** | Overall P2 Hardware Go-Gate: **FAIL**

## 2. Frozen Clip-Level Classification Metrics (FP32 vs. INT8)

| Checkpoint | Precision | Recall | F1 Score | Accuracy | TP / FP / FN / TN |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **FP32 `.tflite`** | `0.6667` | `0.5667` | `0.6126` | `0.7095` | `34 / 17 / 26 / 71` |
| **INT8 `.tflite`** | `0.6800` | `0.5667` | `0.6182` | `0.7162` | `34 / 16 / 26 / 72` |

## 3. Continuous-Stream Breakdown

| Stream ID | Duration (s) | False Mute Rate | Commercial Mute Coverage |
| :--- | :--- | :--- | :--- |
| `stream_01_movie_double_ad_pod` | `120.8s` | `39.41%` | `27.50%` |
| `stream_02_drama_loud_ad_pod` | `127.8s` | `43.09%` | `14.29%` |
| `stream_03_podcast_midroll_ads` | `120.8s` | `0.61%` | `60.00%` |
| `stream_04_dialogue_single_30s_ad` | `116.5s` | `6.01%` | `6.90%` |
| `stream_05_sports_broadcast_ad_break` | `118.8s` | `1.27%` | `33.71%` |
| `stream_06_music_show_hard_negative_break` | `112.8s` | `80.38%` | `39.47%` |
| `stream_07_quiet_volume_streaming_session` | `118.8s` | `0.00%` | `15.00%` |
| `stream_08_pure_content_no_ads_stress_test` | `110.0s` | `73.25%` | `N/A (pure content)` |
