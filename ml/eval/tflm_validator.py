"""Automated TFLite Micro (ESP32-S3 / LiteRT) Operator & Tensor Arena Validator.

Enforces the strict hardware-portability contract from BRD Section 4.3 & Section 5:
1. Zero Flex / Select-TF / Custom operators.
2. Every operator strictly in the 16-op TFLite Micro Builtin Whitelist.
3. Full-integer INT8 weights & internal feature maps (no FP32 hidden activations).
4. Model file size < 1.5 MB (Hardware Go-Gate / stretch: < 400 KB).
5. Liveness-planned Tensor Arena < 1.0 MB (ESP32-S3 internal SRAM stretch: < 250 KB).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys
from typing import Dict, List, Tuple

import numpy as np
from tensorflow.lite.python import schema_py_generated as tfl_schema

# Exact 16-op whitelist from BRD Section 4.3
ALLOWED_TFLM_OPS: frozenset[str] = frozenset(
    {
        "CONV_2D",
        "DEPTHWISE_CONV_2D",
        "FULLY_CONNECTED",
        "AVERAGE_POOL_2D",
        "MAX_POOL_2D",
        "MEAN",
        "RESHAPE",
        "QUANTIZE",
        "DEQUANTIZE",
        "SOFTMAX",
        "LOGISTIC",
        "PAD",
        "ADD",
        "MUL",
        "RELU",
        "RELU6",
    }
)

_BUILTIN_CODE_TO_NAME: Dict[int, str] = {
    val: name
    for name, val in vars(tfl_schema.BuiltinOperator).items()
    if not name.startswith("_") and isinstance(val, int)
}

_TENSOR_TYPE_TO_NAME: Dict[int, str] = {
    val: name
    for name, val in vars(tfl_schema.TensorType).items()
    if not name.startswith("_") and isinstance(val, int)
}

_DTYPE_BYTE_SIZE: Dict[str, int] = {
    "FLOAT32": 4,
    "FLOAT16": 2,
    "INT32": 4,
    "UINT8": 1,
    "INT64": 8,
    "BOOL": 1,
    "INT16": 2,
    "INT8": 1,
    "UINT32": 4,
}


@dataclass(frozen=True)
class TFLMValidationResult:
    passed: bool
    model_path: str
    file_size_bytes: int
    file_size_kb: float
    num_subgraphs: int
    num_operators: int
    operators_used: List[str]
    disallowed_operators: List[str]
    has_flex_or_custom_ops: bool
    input_shape: List[int]
    input_dtype: str
    output_shape: List[int]
    output_dtype: str
    non_int8_activation_tensors: List[str]
    estimated_arena_bytes: int
    estimated_arena_kb: float
    fits_p0_gate: bool          # < 1.5 MB file, < 1.5 MB arena, 0 Flex ops
    fits_p2_hardware_gate: bool  # < 1.5 MB file, < 1.0 MB arena, 0 Flex ops
    fits_esp32_sram_stretch: bool  # < 400 KB file, < 250 KB arena, 0 Flex ops
    errors: List[str]


def _align16(n: int) -> int:
    return (n + 15) & ~15


def _greedy_arena_planner(
    intervals: List[Tuple[int, int, int]],
) -> int:
    """Simulate TFLite Micro's GreedyMemoryPlanner over (first_op, last_op, byte_size).

    Places largest lifetime buffers first at the lowest non-overlapping 16-byte aligned offset.
    """
    if not intervals:
        return 0
    # Sort descending by buffer byte_size (matches tflite::GreedyMemoryPlanner)
    sorted_bufs = sorted(intervals, key=lambda item: item[2], reverse=True)
    placed: List[Tuple[int, int, int, int]] = []  # (first_op, last_op, offset, size)

    for first_op, last_op, size in sorted_bufs:
        aligned_size = _align16(max(16, size))
        # Collect offsets of all placed buffers whose lifetime overlaps [first_op, last_op]
        overlapping = sorted(
            (off, off + sz)
            for (f_o, l_o, off, sz) in placed
            if not (l_o < first_op or f_o > last_op)
        )
        candidate_offset = 0
        for ov_start, ov_end in overlapping:
            if candidate_offset + aligned_size <= ov_start:
                break
            if ov_end > candidate_offset:
                candidate_offset = _align16(ov_end)
        placed.append((first_op, last_op, candidate_offset, aligned_size))

    peak_arena = max(off + sz for (_, _, off, sz) in placed)
    # Add 16 KB conservative TFLite Micro runtime metadata & conv im2col/scratchpad allowance
    return peak_arena + 16_384


def validate_tflite_micro_model(
    model_path: str | Path,
    max_file_bytes: int = 1_500_000,
    max_arena_bytes: int = 1_000_000,
) -> TFLMValidationResult:
    """Validate a .tflite file against Sanity's strict TFLite Micro INT8 contract."""
    path = Path(model_path)
    raw = path.read_bytes()
    file_size = len(raw)

    model = tfl_schema.Model.GetRootAs(raw, 0)
    errors: List[str] = []

    num_subgraphs = model.SubgraphsLength()
    if num_subgraphs != 1:
        errors.append(f"Expected exactly 1 subgraph for TFLite Micro, got {num_subgraphs}")

    # Resolve operator codes
    op_codes: List[Tuple[str, bool]] = []
    for i in range(model.OperatorCodesLength()):
        oc = model.OperatorCodes(i)
        builtin_code = oc.BuiltinCode()
        if builtin_code == 0:
            builtin_code = oc.DeprecatedBuiltinCode()
        name = _BUILTIN_CODE_TO_NAME.get(builtin_code, f"UNKNOWN_{builtin_code}")
        is_custom = (name in ("CUSTOM", "DELEGATE")) or (
            oc.CustomCode() is not None and len(oc.CustomCode()) > 0
        )
        if is_custom and oc.CustomCode():
            custom_name = oc.CustomCode().decode("utf-8", errors="replace")
            name = f"CUSTOM({custom_name})"
        op_codes.append((name, is_custom))

    sg = model.Subgraphs(0)
    num_ops = sg.OperatorsLength()
    ops_used_set: set[str] = set()
    disallowed: set[str] = set()
    has_flex_or_custom = False

    # Track tensor lifetimes for arena calculation
    first_use: Dict[int, int] = {}
    last_use: Dict[int, int] = {}

    for i in range(sg.InputsLength()):
        t_idx = int(sg.Inputs(i))
        first_use[t_idx] = 0
        last_use[t_idx] = 0

    for op_idx in range(num_ops):
        op = sg.Operators(op_idx)
        op_name, is_custom = op_codes[op.OpcodeIndex()]
        ops_used_set.add(op_name)
        if is_custom or "Flex" in op_name:
            has_flex_or_custom = True
            disallowed.add(op_name)
        elif op_name not in ALLOWED_TFLM_OPS:
            disallowed.add(op_name)

        for k in range(op.InputsLength()):
            t_idx = int(op.Inputs(k))
            if t_idx >= 0:
                first_use.setdefault(t_idx, op_idx)
                last_use[t_idx] = max(last_use.get(t_idx, op_idx), op_idx)
        for k in range(op.OutputsLength()):
            t_idx = int(op.Outputs(k))
            if t_idx >= 0:
                first_use.setdefault(t_idx, op_idx)
                last_use[t_idx] = max(last_use.get(t_idx, op_idx), op_idx)

    for i in range(sg.OutputsLength()):
        t_idx = int(sg.Outputs(i))
        first_use.setdefault(t_idx, 0)
        last_use[t_idx] = max(last_use.get(t_idx, num_ops - 1), num_ops - 1)

    if has_flex_or_custom:
        errors.append(f"Model contains Flex/Custom operators: {sorted(disallowed)}")
    if disallowed:
        errors.append(
            f"Operators outside TFLite Micro whitelist: {sorted(disallowed)} "
            f"(allowed: {sorted(ALLOWED_TFLM_OPS)})"
        )

    # Inspect tensors: check constant flash weights vs variable SRAM arena activations
    non_int8_activations: List[str] = []
    arena_intervals: List[Tuple[int, int, int]] = []

    io_indices = {int(sg.Inputs(i)) for i in range(sg.InputsLength())} | {
        int(sg.Outputs(i)) for i in range(sg.OutputsLength())
    }

    for t_idx in range(sg.TensorsLength()):
        tensor = sg.Tensors(t_idx)
        buf = model.Buffers(tensor.Buffer())
        has_inline_data = (buf is not None) and (not buf.DataIsNone()) and (buf.DataLength() > 0)
        has_offset_data = (buf is not None) and (buf.Size() > 0) and (buf.Offset() > 1)
        is_const = has_inline_data or has_offset_data
        t_type = _TENSOR_TYPE_TO_NAME.get(tensor.Type(), f"TYPE_{tensor.Type()}")
        shape = [int(tensor.Shape(d)) for d in range(tensor.ShapeLength())]
        t_name = (
            tensor.Name().decode("utf-8", errors="replace")
            if tensor.Name()
            else f"tensor_{t_idx}"
        )

        if not is_const and not tensor.IsVariable():
            num_elems = int(np.prod(shape)) if shape else 1
            byte_sz = num_elems * _DTYPE_BYTE_SIZE.get(t_type, 4)
            arena_intervals.append(
                (first_use.get(t_idx, 0), last_use.get(t_idx, num_ops - 1), byte_sz)
            )
            if t_type != "INT8":
                # Disallow FP32 internal hidden activations; even I/O must be INT8 in live contract
                tag = "io" if t_idx in io_indices else "hidden"
                non_int8_activations.append(f"{t_name} ({tag}, {t_type}, shape={shape})")

    if non_int8_activations:
        errors.append(
            f"Non-INT8 runtime activation tensors detected: {non_int8_activations}"
        )

    # Check canonical input (1, 96, 64, 1) INT8 and output INT8
    in_idx = int(sg.Inputs(0))
    out_idx = int(sg.Outputs(0))
    in_tensor = sg.Tensors(in_idx)
    out_tensor = sg.Tensors(out_idx)
    in_shape = [int(in_tensor.Shape(d)) for d in range(in_tensor.ShapeLength())]
    out_shape = [int(out_tensor.Shape(d)) for d in range(out_tensor.ShapeLength())]
    in_dtype = _TENSOR_TYPE_TO_NAME.get(in_tensor.Type(), "UNKNOWN")
    out_dtype = _TENSOR_TYPE_TO_NAME.get(out_tensor.Type(), "UNKNOWN")

    if in_shape != [1, 96, 64, 1]:
        errors.append(f"Canonical input shape must be [1, 96, 64, 1], got {in_shape}")
    if in_dtype != "INT8" or out_dtype != "INT8":
        errors.append(
            f"Full-integer INT8 I/O required, got input={in_dtype}, output={out_dtype}"
        )

    arena_bytes = _greedy_arena_planner(arena_intervals)
    if file_size > max_file_bytes:
        errors.append(f"File size {file_size} B exceeds limit {max_file_bytes} B")
    if arena_bytes > max_arena_bytes:
        errors.append(f"Estimated arena {arena_bytes} B exceeds limit {max_arena_bytes} B")

    fits_p0 = (
        not has_flex_or_custom
        and not disallowed
        and not non_int8_activations
        and file_size <= 1_500_000
        and arena_bytes <= 1_500_000
    )
    fits_p2 = fits_p0 and arena_bytes <= 1_000_000
    fits_esp32_sram = fits_p2 and file_size <= 400_000 and arena_bytes <= 250_000

    return TFLMValidationResult(
        passed=(len(errors) == 0),
        model_path=str(path),
        file_size_bytes=file_size,
        file_size_kb=round(file_size / 1024.0, 2),
        num_subgraphs=num_subgraphs,
        num_operators=num_ops,
        operators_used=sorted(ops_used_set),
        disallowed_operators=sorted(disallowed),
        has_flex_or_custom_ops=has_flex_or_custom,
        input_shape=in_shape,
        input_dtype=in_dtype,
        output_shape=out_shape,
        output_dtype=out_dtype,
        non_int8_activation_tensors=non_int8_activations,
        estimated_arena_bytes=arena_bytes,
        estimated_arena_kb=round(arena_bytes / 1024.0, 2),
        fits_p0_gate=fits_p0,
        fits_p2_hardware_gate=fits_p2,
        fits_esp32_sram_stretch=fits_esp32_sram,
        errors=errors,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate INT8 .tflite model for TFLite Micro")
    parser.add_argument("model_path", type=Path, help="Path to .tflite model artifact")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON report path")
    args = parser.parse_args()

    if not args.model_path.exists():
        print(f"ERROR: Model file not found: {args.model_path}", file=sys.stderr)
        return 1

    res = validate_tflite_micro_model(args.model_path)
    report_json = json.dumps(asdict(res), indent=2)
    print(report_json)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(report_json + "\n", encoding="utf-8")

    return 0 if res.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
