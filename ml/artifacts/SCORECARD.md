# Sanity INT8 Offline Benchmark & Hardware Go/No-Go Scorecard

- **Model Artifact:** `ml/artifacts/sanity_ad_detector_int8.tflite` (`1458.64 KB`)
- **TFLite Micro Tensor Arena:** `160.03 KB` (Operators: `ADD, AVERAGE_POOL_2D, CONV_2D, DEPTHWISE_CONV_2D, LOGISTIC, MAX_POOL_2D, MEAN, RESHAPE`)
- **Frozen Test Set:** `148` source-isolated clips + `8` continuous multi-minute streams (`940.8s` evaluated)

## 1. Section 5 Hardware Go/No-Go Gate Summary

| Metric | Measured (INT8) | P0 PoC Target | P2 / Hardware Go-Gate | P0 Status | P2 Go-Gate Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **False Mute Rate (FMR)** | `0.50%` | `< 1.0%` | `< 0.5%` | **PASS** | **PASS** |
| **Stream Mute Precision** | `97.87%` | `>= 90.0%` | `>= 95.0%` | **PASS** | **PASS** |
| **Commercial Recall (Mute Coverage)** | `58.33%` | `>= 50.0%` | `>= 75.0%` | **PASS** | **FAIL** |
| **Median Time-to-Mute** | `2.81s` | `< 3.0s` | `< 2.0s` | **PASS** | **FAIL** |
| **Median Time-to-Unmute** | `0.33s` | `< 2.0s` | `< 1.5s` | **PASS** | **PASS** |
| **Quantization F1 Drift (FP32 vs INT8)** | `0.43%` | `< 2.5%` | `< 1.5%` | **PASS** | **PASS** |
| **Desktop CPU Overhead (Apple Silicon)** | `0.09%` (`0.42 ms/hop`) | `< 10.0%` | `< 5.0%` | **PASS** | **PASS** |
| **Embedded Feasibility (TFLM Ops & Arena)** | `0 Flex ops, 160.03 KB` | `< 1,500 KB` | `< 1,000 KB` | **PASS** | **PASS** |

### Overall P0 MVP Gate: **PASS** | Overall P2 Hardware Go-Gate: **FAIL**

## 2. Frozen Clip-Level Classification Metrics (FP32 vs. INT8)

| Checkpoint | Precision | Recall | F1 Score | Accuracy | TP / FP / FN / TN |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **FP32 `.tflite`** | `0.8125` | `0.8667` | `0.8387` | `0.8649` | `52 / 12 / 8 / 76` |
| **INT8 `.tflite`** | `0.8361` | `0.8500` | `0.8430` | `0.8716` | `51 / 10 / 9 / 78` |

## 3. Continuous-Stream Breakdown

| Stream ID | Duration (s) | False Mute Rate | Commercial Mute Coverage |
| :--- | :--- | :--- | :--- |
| `stream_01_movie_double_ad_pod` | `120.8s` | `0.00%` | `63.75%` |
| `stream_02_drama_loud_ad_pod` | `127.8s` | `0.00%` | `60.71%` |
| `stream_03_podcast_midroll_ads` | `120.8s` | `0.00%` | `58.82%` |
| `stream_04_dialogue_single_30s_ad` | `116.5s` | `1.64%` | `93.10%` |
| `stream_05_sports_broadcast_ad_break` | `118.8s` | `2.55%` | `37.08%` |
| `stream_06_music_show_hard_negative_break` | `112.8s` | `0.00%` | `89.47%` |
| `stream_07_quiet_volume_streaming_session` | `118.8s` | `0.00%` | `18.75%` |
| `stream_08_pure_content_no_ads_stress_test` | `110.0s` | `0.00%` | `N/A (pure content)` |
