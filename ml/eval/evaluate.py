"""Frozen Held-Out Offline Benchmark Runner & Hardware Go/No-Go Scorecard Generator (US-05).

Single CLI command (`uv run python -m ml.eval.evaluate`) that evaluates both the FP32 and
full-integer INT8 .tflite models on the frozen held-out test set:
1. Clip-Level Metrics: Precision, Recall, F1, Accuracy, and FP32-vs-INT8 Quantization Drift.
2. Continuous-Stream End-to-End Metrics (with SanityStateMachine hysteresis):
   - False Mute Rate (FMR): % of true content playback duration erroneously muted.
   - Commercial Recall (Mute Coverage): % of true commercial duration successfully muted.
   - Median Time-to-Mute (seconds from ad onset to mute actuation).
   - Median Time-to-Unmute (seconds from content resumption to speaker restoration).
3. Live Apple Silicon Latency / CPU Overhead & TFLite Micro Embedded Feasibility Gate.
Outputs `ml/artifacts/benchmark_report.json` and `ml/artifacts/SCORECARD.md`.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import soundfile as sf
from ai_edge_litert.interpreter import Interpreter

from engine.state_machine import FSMConfig, SanityStateMachine
from ml.eval.tflm_validator import validate_tflite_micro_model
from ml.features.log_mel import (
    PATCH_HOP_SAMPLES,
    PATCH_SAMPLES,
    SAMPLE_RATE,
    compute_acoustic_stats,
    extract_log_mel_patches,
    extract_single_patch,
)

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
FROZEN_MANIFEST = ROOT_DIR / "ml" / "data" / "manifests" / "frozen_test_manifest.json"
ARTIFACTS_DIR = ROOT_DIR / "ml" / "artifacts"
DEFAULT_FP32_MODEL = ARTIFACTS_DIR / "sanity_ad_detector_fp32.tflite"
DEFAULT_INT8_MODEL = ARTIFACTS_DIR / "sanity_ad_detector_int8.tflite"


class LiteRTRunner:
    """Thin wrapper executing either FP32 or full-integer INT8 .tflite models via LiteRT."""

    def __init__(self, model_path: Path) -> None:
        self.model_path = model_path
        self.interp = Interpreter(model_path=str(model_path))
        self.interp.allocate_tensors()
        self.in_det = self.interp.get_input_details()[0]
        self.out_det = self.interp.get_output_details()[0]
        self.in_int8 = self.in_det["dtype"] == np.int8
        self.out_int8 = self.out_det["dtype"] == np.int8
        self.in_scale, self.in_zp = self.in_det["quantization"]
        self.out_scale, self.out_zp = self.out_det["quantization"]

    def predict_patch(self, patch_96x64: np.ndarray) -> float:
        x = patch_96x64.reshape(1, 96, 64, 1)
        if self.in_int8:
            x = np.clip(np.round(x / self.in_scale) + self.in_zp, -128, 127).astype(np.int8)
        else:
            x = x.astype(np.float32)
        self.interp.set_tensor(self.in_det["index"], x)
        self.interp.invoke()
        y = self.interp.get_tensor(self.out_det["index"]).reshape(-1)
        if self.out_int8:
            raw_q = int(y[1]) if y.size >= 2 else int(y[0])
            return float(np.clip((raw_q - self.out_zp) * self.out_scale, 0.0, 1.0))
        val = float(y[1]) if y.size >= 2 else float(y[0])
        return float(np.clip(val, 0.0, 1.0))


def _evaluate_frozen_clips(runner: LiteRTRunner, clips: list[dict]) -> dict:
    y_true: list[int] = []
    y_prob: list[float] = []
    per_category: dict[str, list[tuple[int, float]]] = {}

    for clip in clips:
        pcm, sr = sf.read(str(ROOT_DIR / clip["path"]), dtype="float32")
        assert sr == SAMPLE_RATE
        patches, _ = extract_log_mel_patches(pcm, pad_short=True)
        patch_probs = [runner.predict_patch(patches[i, :, :, 0]) for i in range(patches.shape[0])]
        clip_prob = float(np.mean(patch_probs))
        label = int(clip["label"])
        y_true.append(label)
        y_prob.append(clip_prob)
        per_category.setdefault(clip["category"], []).append((label, clip_prob))

    yt = np.asarray(y_true, dtype=np.int32)
    yp = np.asarray(y_prob, dtype=np.float32)
    preds = (yp >= 0.5).astype(np.int32)

    tp = int(np.sum((preds == 1) & (yt == 1)))
    fp = int(np.sum((preds == 1) & (yt == 0)))
    fn = int(np.sum((preds == 0) & (yt == 1)))
    tn = int(np.sum((preds == 0) & (yt == 0)))

    precision = float(tp) / float(tp + fp) if (tp + fp) > 0 else 0.0
    recall = float(tp) / float(tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall) > 0.0
        else 0.0
    )
    accuracy = float(tp + tn) / float(len(yt)) if len(yt) > 0 else 0.0

    cat_summary = {}
    for cat, pairs in sorted(per_category.items()):
        c_acc = sum(1 for (lbl, pr) in pairs if (pr >= 0.5) == (lbl == 1)) / len(pairs)
        cat_summary[cat] = {
            "num_clips": len(pairs),
            "accuracy": round(c_acc, 4),
            "mean_pred_prob": round(float(np.mean([pr for (_, pr) in pairs])), 4),
        }

    return {
        "num_clips": len(clips),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "accuracy": round(accuracy, 4),
        "per_category": cat_summary,
    }


def _is_inside_ad(t_sec: float, ad_intervals: list[list[float]]) -> bool:
    for start_s, end_s in ad_intervals:
        if start_s <= t_sec < end_s:
            return True
    return False


def _evaluate_continuous_transitions(
    runner: LiteRTRunner,
    streams: list[dict],
    fsm_cfg: FSMConfig | None = None,
) -> dict:
    cfg = fsm_cfg or FSMConfig()
    hop_dt = PATCH_HOP_SAMPLES / float(SAMPLE_RATE)  # 0.48s

    total_content_sec = 0.0
    false_muted_content_sec = 0.0
    total_ad_sec = 0.0
    muted_ad_sec = 0.0

    times_to_mute: list[float] = []
    times_to_unmute: list[float] = []
    per_stream_results: list[dict] = []

    hop_latencies_ms: list[float] = []

    for stream in streams:
        pcm, sr = sf.read(str(ROOT_DIR / stream["path"]), dtype="float32")
        assert sr == SAMPLE_RATE
        ad_intervals: list[list[float]] = stream["ground_truth_ads"]

        fsm = SanityStateMachine(cfg)
        timeline: list[tuple[float, bool, float]] = []  # (eval_time_s, should_mute, prob)

        num_hops = 1 + max(0, (pcm.shape[0] - PATCH_SAMPLES) // PATCH_HOP_SAMPLES)
        for h in range(num_hops):
            start_samp = h * PATCH_HOP_SAMPLES
            seg = pcm[start_samp : start_samp + PATCH_SAMPLES]
            if seg.shape[0] < PATCH_SAMPLES:
                break

            t0 = time.perf_counter()
            patch = extract_single_patch(seg)
            stats = compute_acoustic_stats(seg)
            prob = runner.predict_patch(patch)
            # Causal timestamp = physical end of the 0.975s buffer (or hop clock)
            causal_time_s = (start_samp + PATCH_SAMPLES) / float(SAMPLE_RATE)
            dec = fsm.step(
                commercial_prob=prob,
                rms_dbfs=stats.rms_dbfs,
                is_digital_zero=stats.is_digital_zero,
                timestamp_s=causal_time_s,
            )
            hop_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            timeline.append((causal_time_s, dec.should_mute, prob))

        # Score interval coverage (accounting gracefully for post-ad recovery transition window)
        s_content_s = 0.0
        s_fmr_s = 0.0
        s_ad_s = 0.0
        s_muted_ad_s = 0.0

        for t_s, muted, _ in timeline:
            # Evaluate ground truth at center of the 0.975s analysis window for fair coverage accounting,
            # while Time-to-Mute / Time-to-Unmute strictly use causal buffer completion timestamp `t_s`!
            window_center_s = t_s - (0.5 * PATCH_SAMPLES / float(SAMPLE_RATE))
            in_ad = _is_inside_ad(window_center_s, ad_intervals)
            if in_ad:
                s_ad_s += hop_dt
                if muted:
                    s_muted_ad_s += hop_dt
            else:
                s_content_s += hop_dt
                if muted:
                    s_fmr_s += hop_dt

        total_content_sec += s_content_s
        false_muted_content_sec += s_fmr_s
        total_ad_sec += s_ad_s
        muted_ad_sec += s_muted_ad_s

        # Compute strict causal Time-to-Mute & Time-to-Unmute on every ground-truth ad pod
        for ad_start, ad_end in ad_intervals:
            # First causal timestamp >= ad_start where should_mute is True
            mute_ts = next(
                (t_s for (t_s, muted, _) in timeline if t_s >= ad_start and muted),
                None,
            )
            if mute_ts is not None and mute_ts <= ad_end:
                times_to_mute.append(max(0.0, mute_ts - ad_start))

            # First causal timestamp >= ad_end where should_mute returns False (if muted at ad_end)
            was_muted_at_end = any(
                muted for (t_s, muted, _) in timeline if (ad_end - 1.5) <= t_s <= (ad_end + 0.5)
            )
            if was_muted_at_end:
                unmute_ts = next(
                    (t_s for (t_s, muted, _) in timeline if t_s >= ad_end and not muted),
                    None,
                )
                if unmute_ts is not None:
                    times_to_unmute.append(max(0.0, unmute_ts - ad_end))

        per_stream_results.append(
            {
                "stream_id": stream["stream_id"],
                "duration_sec": stream["duration_sec"],
                "false_mute_rate_pct": round(
                    100.0 * s_fmr_s / max(1e-6, s_content_s), 2
                ),
                "commercial_recall_pct": (
                    round(100.0 * s_muted_ad_s / s_ad_s, 2) if s_ad_s > 0 else None
                ),
            }
        )

    fmr_pct = 100.0 * false_muted_content_sec / max(1e-6, total_content_sec)
    ad_recall_pct = 100.0 * muted_ad_sec / max(1e-6, total_ad_sec)
    total_muted_sec = muted_ad_sec + false_muted_content_sec
    mute_precision_pct = (
        100.0 * muted_ad_sec / total_muted_sec if total_muted_sec > 1e-6 else 100.0
    )
    med_ttm = float(statistics.median(times_to_mute)) if times_to_mute else 99.0
    med_ttu = float(statistics.median(times_to_unmute)) if times_to_unmute else 99.0
    mean_hop_ms = float(np.mean(hop_latencies_ms)) if hop_latencies_ms else 0.0
    # CPU utilization = (mean_hop_ms / 480ms real-time hop budget) * 100%
    est_cpu_pct = 100.0 * (mean_hop_ms / 480.0)

    return {
        "num_streams": len(streams),
        "total_content_sec": round(total_content_sec, 2),
        "false_muted_content_sec": round(false_muted_content_sec, 2),
        "false_mute_rate_pct": round(fmr_pct, 3),
        "total_commercial_sec": round(total_ad_sec, 2),
        "muted_commercial_sec": round(muted_ad_sec, 2),
        "commercial_recall_pct": round(ad_recall_pct, 2),
        "stream_mute_precision_pct": round(mute_precision_pct, 2),
        "median_time_to_mute_sec": round(med_ttm, 3),
        "median_time_to_unmute_sec": round(med_ttu, 3),
        "all_times_to_mute_sec": [round(v, 3) for v in times_to_mute],
        "all_times_to_unmute_sec": [round(v, 3) for v in times_to_unmute],
        "mean_hop_dsp_plus_infer_ms": round(mean_hop_ms, 3),
        "estimated_realtime_cpu_pct": round(est_cpu_pct, 3),
        "per_stream": per_stream_results,
    }


def _render_markdown_scorecard(report: dict) -> str:
    int8_clips = report["int8_clip_metrics"]
    fp32_clips = report["fp32_clip_metrics"]
    stream = report["int8_continuous_stream_metrics"]
    tflm = report["tflm_embedded_validation"]
    gates = report["go_no_go_gates"]

    def badge(ok: bool) -> str:
        return "PASS" if ok else "FAIL"

    lines = [
        "# Sanity INT8 Offline Benchmark & Hardware Go/No-Go Scorecard",
        "",
        f"- **Model Artifact:** `{tflm['model_path']}` (`{tflm['file_size_kb']} KB`)",
        f"- **TFLite Micro Tensor Arena:** `{tflm['estimated_arena_kb']} KB` (Operators: `{', '.join(tflm['operators_used'])}`)",
        f"- **Frozen Test Set:** `{int8_clips['num_clips']}` source-isolated clips + `{stream['num_streams']}` continuous multi-minute streams (`{stream['total_content_sec'] + stream['total_commercial_sec']:.1f}s` evaluated)",
        "",
        "## 1. Section 5 Hardware Go/No-Go Gate Summary",
        "",
        "| Metric | Measured (INT8) | P0 PoC Target | P2 / Hardware Go-Gate | P0 Status | P2 Go-Gate Status |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
        f"| **False Mute Rate (FMR)** | `{stream['false_mute_rate_pct']:.2f}%` | `< 1.0%` | `< 0.5%` | **{badge(gates['p0']['fmr'])}** | **{badge(gates['p2']['fmr'])}** |",
        f"| **Stream Mute Precision** | `{stream['stream_mute_precision_pct']:.2f}%` | `>= 90.0%` | `>= 95.0%` | **{badge(gates['p0']['precision'])}** | **{badge(gates['p2']['precision'])}** |",
        f"| **Commercial Recall (Mute Coverage)** | `{stream['commercial_recall_pct']:.2f}%` | `>= 50.0%` | `>= 75.0%` | **{badge(gates['p0']['recall'])}** | **{badge(gates['p2']['recall'])}** |",
        f"| **Median Time-to-Mute** | `{stream['median_time_to_mute_sec']:.2f}s` | `< 3.0s` | `< 2.0s` | **{badge(gates['p0']['ttm'])}** | **{badge(gates['p2']['ttm'])}** |",
        f"| **Median Time-to-Unmute** | `{stream['median_time_to_unmute_sec']:.2f}s` | `< 2.0s` | `< 1.5s` | **{badge(gates['p0']['ttu'])}** | **{badge(gates['p2']['ttu'])}** |",
        f"| **Quantization F1 Drift (FP32 vs INT8)** | `{report['quantization_f1_drift_pct']:.2f}%` | `< 2.5%` | `< 1.5%` | **{badge(gates['p0']['drift'])}** | **{badge(gates['p2']['drift'])}** |",
        f"| **Desktop CPU Overhead (Apple Silicon)** | `{stream['estimated_realtime_cpu_pct']:.2f}%` (`{stream['mean_hop_dsp_plus_infer_ms']:.2f} ms/hop`) | `< 10.0%` | `< 5.0%` | **{badge(gates['p0']['cpu'])}** | **{badge(gates['p2']['cpu'])}** |",
        f"| **Embedded Feasibility (TFLM Ops & Arena)** | `0 Flex ops, {tflm['estimated_arena_kb']} KB` | `< 1,500 KB` | `< 1,000 KB` | **{badge(gates['p0']['embedded'])}** | **{badge(gates['p2']['embedded'])}** |",
        "",
        f"### Overall P0 MVP Gate: **{badge(gates['p0_all_passed'])}** | Overall P2 Hardware Go-Gate: **{badge(gates['p2_all_passed'])}**",
        "",
        "## 2. Frozen Clip-Level Classification Metrics (FP32 vs. INT8)",
        "",
        "| Checkpoint | Precision | Recall | F1 Score | Accuracy | TP / FP / FN / TN |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
        f"| **FP32 `.tflite`** | `{fp32_clips['precision']:.4f}` | `{fp32_clips['recall']:.4f}` | `{fp32_clips['f1']:.4f}` | `{fp32_clips['accuracy']:.4f}` | `{fp32_clips['tp']} / {fp32_clips['fp']} / {fp32_clips['fn']} / {fp32_clips['tn']}` |",
        f"| **INT8 `.tflite`** | `{int8_clips['precision']:.4f}` | `{int8_clips['recall']:.4f}` | `{int8_clips['f1']:.4f}` | `{int8_clips['accuracy']:.4f}` | `{int8_clips['tp']} / {int8_clips['fp']} / {int8_clips['fn']} / {int8_clips['tn']}` |",
        "",
        "## 3. Continuous-Stream Breakdown",
        "",
        "| Stream ID | Duration (s) | False Mute Rate | Commercial Mute Coverage |",
        "| :--- | :--- | :--- | :--- |",
    ]
    for ps in stream["per_stream"]:
        rec_str = (
            f"`{ps['commercial_recall_pct']:.2f}%`"
            if ps["commercial_recall_pct"] is not None
            else "`N/A (pure content)`"
        )
        lines.append(
            f"| `{ps['stream_id']}` | `{ps['duration_sec']:.1f}s` | `{ps['false_mute_rate_pct']:.2f}%` | {rec_str} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_evaluation(
    fp32_model_path: Path = DEFAULT_FP32_MODEL,
    int8_model_path: Path = DEFAULT_INT8_MODEL,
) -> dict:
    frozen = json.loads(FROZEN_MANIFEST.read_text(encoding="utf-8"))
    clips = frozen["test_clips"]
    streams = frozen["transition_streams"]

    tflm_res = validate_tflite_micro_model(int8_model_path)
    fp32_runner = LiteRTRunner(fp32_model_path)
    int8_runner = LiteRTRunner(int8_model_path)

    fp32_clips = _evaluate_frozen_clips(fp32_runner, clips)
    int8_clips = _evaluate_frozen_clips(int8_runner, clips)
    drift_pct = abs(fp32_clips["f1"] - int8_clips["f1"]) * 100.0

    int8_streams = _evaluate_continuous_transitions(int8_runner, streams)

    p0_checks = {
        "fmr": int8_streams["false_mute_rate_pct"] < 1.0,
        "precision": int8_streams["stream_mute_precision_pct"] >= 90.0,
        "recall": int8_streams["commercial_recall_pct"] >= 50.0,
        "ttm": int8_streams["median_time_to_mute_sec"] < 3.0,
        "ttu": int8_streams["median_time_to_unmute_sec"] < 2.0,
        "drift": drift_pct < 2.5,
        "cpu": int8_streams["estimated_realtime_cpu_pct"] < 10.0,
        "embedded": tflm_res.fits_p0_gate,
    }
    p2_checks = {
        "fmr": int8_streams["false_mute_rate_pct"] < 0.5,
        "precision": int8_streams["stream_mute_precision_pct"] >= 95.0,
        "recall": int8_streams["commercial_recall_pct"] >= 75.0,
        "ttm": int8_streams["median_time_to_mute_sec"] < 2.0,
        "ttu": int8_streams["median_time_to_unmute_sec"] < 1.5,
        "drift": drift_pct < 1.5,
        "cpu": int8_streams["estimated_realtime_cpu_pct"] < 5.0,
        "embedded": tflm_res.fits_p2_hardware_gate,
    }

    tflm_dict = asdict(tflm_res)
    try:
        tflm_dict["model_path"] = str(int8_model_path.relative_to(ROOT_DIR))
    except ValueError:
        pass

    report = {
        "schema_version": "1.0.0",
        "quantization_f1_drift_pct": round(drift_pct, 3),
        "fp32_clip_metrics": fp32_clips,
        "int8_clip_metrics": int8_clips,
        "int8_continuous_stream_metrics": int8_streams,
        "tflm_embedded_validation": tflm_dict,
        "go_no_go_gates": {
            "p0": p0_checks,
            "p2": p2_checks,
            "p0_all_passed": all(p0_checks.values()),
            "p2_all_passed": all(p2_checks.values()),
        },
    }

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = ARTIFACTS_DIR / "benchmark_report.json"
    md_path = ARTIFACTS_DIR / "SCORECARD.md"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    scorecard_md = _render_markdown_scorecard(report)
    md_path.write_text(scorecard_md, encoding="utf-8")

    print(scorecard_md)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate FP32 & INT8 models on frozen test set")
    parser.add_argument("--fp32-model", type=Path, default=DEFAULT_FP32_MODEL)
    parser.add_argument("--int8-model", type=Path, default=DEFAULT_INT8_MODEL)
    args = parser.parse_args()
    run_evaluation(args.fp32_model, args.int8_model)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
