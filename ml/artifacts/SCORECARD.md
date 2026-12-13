# Sanity INT8 Offline Benchmark & Hardware Go/No-Go Scorecard

- **Model Artifact:** `ml/artifacts/sanity_ad_detector_int8.tflite` (`1417.76 KB`)
- **TFLite Micro Tensor Arena:** `160.03 KB` (Operators: `ADD, AVERAGE_POOL_2D, CONV_2D, DEPTHWISE_CONV_2D, LOGISTIC, MAX_POOL_2D, MEAN, RESHAPE`)
- **Frozen Test Set:** `148` source-isolated clips + `8` continuous multi-minute streams (`940.8s` evaluated)

## 1. Section 5 Hardware Go/No-Go Gate Summary

| Metric | Measured (INT8) | P0 PoC Target | P2 / Hardware Go-Gate | P0 Status | P2 Go-Gate Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **False Mute Rate (FMR)** | `15.91%` | `< 5.0%` | `< 1.5%` | **FAIL** | **FAIL** |
| **Commercial Recall (Mute Coverage)** | `42.57%` | `>= 75.0%` | `>= 88.0%` | **FAIL** | **FAIL** |
| **Median Time-to-Mute** | `2.48s` | `< 3.0s` | `< 2.0s` | **PASS** | **FAIL** |
| **Median Time-to-Unmute** | `1.45s` | `< 2.5s` | `< 1.5s` | **PASS** | **PASS** |
| **Quantization F1 Drift (FP32 vs INT8)** | `10.90%` | `< 2.5%` | `< 1.5%` | **FAIL** | **FAIL** |
| **Desktop CPU Overhead (Apple Silicon)** | `0.09%` (`0.42 ms/hop`) | `< 10.0%` | `< 5.0%` | **PASS** | **PASS** |
| **Embedded Feasibility (TFLM Ops & Arena)** | `0 Flex ops, 160.03 KB` | `< 1,500 KB` | `< 1,000 KB` | **PASS** | **PASS** |

### Overall P0 MVP Gate: **FAIL** | Overall P2 Hardware Go-Gate: **FAIL**

## 2. Frozen Clip-Level Classification Metrics (FP32 vs. INT8)

| Checkpoint | Precision | Recall | F1 Score | Accuracy | TP / FP / FN / TN |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **FP32 `.tflite`** | `0.7857` | `0.7333` | `0.7586` | `0.8108` | `44 / 12 / 16 / 76` |
| **INT8 `.tflite`** | `0.6667` | `0.6333` | `0.6496` | `0.7230` | `38 / 19 / 22 / 69` |

## 3. Continuous-Stream Breakdown

| Stream ID | Duration (s) | False Mute Rate | Commercial Mute Coverage |
| :--- | :--- | :--- | :--- |
| `stream_01_movie_double_ad_pod` | `120.8s` | `1.76%` | `21.25%` |
| `stream_02_drama_loud_ad_pod` | `127.8s` | `6.08%` | `23.81%` |
| `stream_03_podcast_midroll_ads` | `120.8s` | `0.00%` | `45.88%` |
| `stream_04_dialogue_single_30s_ad` | `116.5s` | `6.01%` | `24.14%` |
| `stream_05_sports_broadcast_ad_break` | `118.8s` | `12.74%` | `74.16%` |
| `stream_06_music_show_hard_negative_break` | `112.8s` | `46.84%` | `53.95%` |
| `stream_07_quiet_volume_streaming_session` | `118.8s` | `0.00%` | `47.50%` |
| `stream_08_pure_content_no_ads_stress_test` | `110.0s` | `46.05%` | `N/A (pure content)` |
