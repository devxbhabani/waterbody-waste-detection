"""Export trained YOLO11 model for edge deployment and benchmark accuracy vs speed & size.

Supports:
- Stripped PyTorch weights (removes optimizer state to reduce .pt size)
- ONNX FP32 export (with optional onnxslim simplification)
- ONNX FP16 export (when CUDA/FP16 hardware is available or explicitly requested)
- ONNX Runtime INT8 dynamic quantization (for lightweight CPU/edge deployment)
- Side-by-side benchmark on the test set: model size (MB), latency (ms), FPS, Precision, Recall, mAP@50, mAP@50-95

Usage:
    python scripts/export_model.py
    python scripts/export_model.py --weights models/best.pt --imgsz 640 --bench-images 50
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def resolve_weights(project_root: Path, requested: Path | None) -> Path:
    """Resolve input .pt weights path."""
    if requested is not None:
        p = requested if requested.is_absolute() else (project_root / requested)
        if not p.exists():
            raise FileNotFoundError(f"Weights not found: {p}")
        return p
    models_best = project_root / "models" / "best.pt"
    if models_best.exists():
        return models_best
    candidates = sorted(
        (project_root / "runs").rglob("best.pt"),
        key=lambda x: x.stat().st_mtime,
        reverse=True,
    )
    if candidates:
        return candidates[0]
    raise FileNotFoundError("No best.pt weights found in models/ or runs/.")


def export_stripped_pt(weights_path: Path, out_path: Path) -> Path:
    """Save an inference-only .pt copy without optimizer/EMA training state if present."""
    ckpt = torch.load(str(weights_path), map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict):
        for key in ("optimizer", "best_fitness", "updates"):
            if key in ckpt and key == "optimizer":
                ckpt[key] = None
        if "ema" in ckpt and ckpt["ema"] is not None and "model" in ckpt:
            ckpt["model"] = ckpt["ema"]
            ckpt["ema"] = None
        torch.save(ckpt, str(out_path))
    else:
        shutil.copy2(weights_path, out_path)
    return out_path


def benchmark_model_variant(
    label: str,
    model_path: Path,
    data_yaml: Path,
    test_images: list[Path],
    imgsz: int,
    conf: float,
    iou: float,
    device: str | int,
    eval_accuracy: bool = True,
) -> dict[str, Any]:
    """Benchmark model file size, inference latency/FPS, and optional test-set mAP."""
    size_mb = model_path.stat().st_size / (1024 * 1024)
    model = YOLO(str(model_path), task="detect")

    # Warm-up
    warm_img = cv2.imread(str(test_images[0]))
    for _ in range(3):
        model.predict(warm_img, imgsz=imgsz, conf=conf, iou=iou, device=device, verbose=False)

    latencies_ms: list[float] = []
    for img_path in test_images:
        img = cv2.imread(str(img_path))
        t0 = time.perf_counter()
        model.predict(img, imgsz=imgsz, conf=conf, iou=iou, device=device, verbose=False)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    mean_ms = float(np.mean(latencies_ms))
    p95_ms = float(np.percentile(latencies_ms, 95))
    fps = 1000.0 / mean_ms if mean_ms > 0 else 0.0

    row: dict[str, Any] = {
        "variant": label,
        "path": str(model_path),
        "size_mb": round(size_mb, 2),
        "mean_latency_ms": round(mean_ms, 2),
        "p95_latency_ms": round(p95_ms, 2),
        "fps": round(fps, 2),
        "precision": None,
        "recall": None,
        "mAP50": None,
        "mAP50_95": None,
    }

    if eval_accuracy:
        val_res = model.val(
            data=str(data_yaml),
            split="test",
            imgsz=imgsz,
            batch=1 if model_path.suffix == ".onnx" else 8,
            conf=0.001,
            iou=0.6,
            device=device,
            plots=False,
            verbose=False,
        )
        row["precision"] = round(float(val_res.box.mp), 4)
        row["recall"] = round(float(val_res.box.mr), 4)
        row["mAP50"] = round(float(val_res.box.map50), 4)
        row["mAP50_95"] = round(float(val_res.box.map), 4)

    return row


def quantize_onnx_dynamic_int8(onnx_fp32_path: Path, onnx_int8_path: Path) -> Path | None:
    """Apply ONNX Runtime dynamic INT8 quantization (weights quantized to 8-bit)."""
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic
    except ImportError as exc:
        logger.warning("onnxruntime quantization unavailable (%s); skipping INT8.", exc)
        return None

    try:
        quantize_dynamic(
            model_input=str(onnx_fp32_path),
            model_output=str(onnx_int8_path),
            weight_type=QuantType.QUInt8,
        )
        logger.info("Exported dynamic INT8 ONNX model to %s", onnx_int8_path)
        return onnx_int8_path
    except Exception as exc:
        logger.warning("ONNX dynamic INT8 quantization failed: %s", exc)
        return None


def export_and_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    """Export YOLO11 model variants and benchmark speed, size, and accuracy."""
    project_root = Path(__file__).resolve().parent.parent
    weights_path = resolve_weights(project_root, args.weights)
    data_yaml = args.data if args.data.is_absolute() else (project_root / args.data)
    models_dir = project_root / "models"
    results_dir = project_root / "results"
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    test_images_dir = project_root / "dataset" / "test" / "images"
    test_images = sorted(
        p for p in test_images_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if args.bench_images > 0:
        bench_subset = test_images[: args.bench_images]
    else:
        bench_subset = test_images

    cuda_ok = torch.cuda.is_available()
    bench_device: str | int = 0 if (args.device == "auto" and cuda_ok) else ("cpu" if args.device == "auto" else args.device)

    exported_paths: dict[str, str | None] = {"original_pt": str(weights_path)}

    # 1. Inference-stripped PyTorch weights
    stripped_pt = models_dir / "best_inference.pt"
    export_stripped_pt(weights_path, stripped_pt)
    exported_paths["inference_pt"] = str(stripped_pt)

    # 2. ONNX FP32 export
    model = YOLO(str(weights_path))
    logger.info("Exporting ONNX FP32 model (imgsz=%d, opset=%d)...", args.imgsz, args.opset)
    onnx_exported = Path(
        model.export(
            format="onnx",
            imgsz=args.imgsz,
            opset=args.opset,
            simplify=True,
            dynamic=False,
            half=False,
        )
    )
    onnx_fp32_dst = models_dir / "best.onnx"
    if onnx_exported.resolve() != onnx_fp32_dst.resolve():
        shutil.copy2(onnx_exported, onnx_fp32_dst)
    exported_paths["onnx_fp32"] = str(onnx_fp32_dst)

    # 3. ONNX FP16 export (supported on CUDA GPUs; report cleanly if CPU-only)
    onnx_fp16_dst: Path | None = None
    if cuda_ok or args.force_fp16:
        try:
            logger.info("Exporting ONNX FP16 model...")
            fp16_tmp = Path(
                model.export(
                    format="onnx",
                    imgsz=args.imgsz,
                    opset=args.opset,
                    simplify=True,
                    dynamic=False,
                    half=True,
                    device=0 if cuda_ok else "cpu",
                )
            )
            onnx_fp16_dst = models_dir / "best_fp16.onnx"
            shutil.copy2(fp16_tmp, onnx_fp16_dst)
            exported_paths["onnx_fp16"] = str(onnx_fp16_dst)
        except Exception as exc:
            logger.warning("FP16 ONNX export skipped (%s)", exc)
            exported_paths["onnx_fp16"] = None
    else:
        logger.info("Skipping FP16 export: CUDA GPU not detected on host (FP16 requires GPU/TensorRT/FP16 EP).")
        exported_paths["onnx_fp16"] = None

    # 4. ONNX Dynamic INT8 Quantization
    onnx_int8_dst = quantize_onnx_dynamic_int8(onnx_fp32_dst, models_dir / "best_int8.onnx")
    exported_paths["onnx_int8"] = str(onnx_int8_dst) if onnx_int8_dst else None

    # Benchmark all available variants
    benchmark_rows: list[dict[str, Any]] = []
    benchmark_rows.append(
        benchmark_model_variant(
            label="PyTorch (.pt original)",
            model_path=weights_path,
            data_yaml=data_yaml,
            test_images=bench_subset,
            imgsz=args.imgsz,
            conf=args.conf,
            iou=args.iou,
            device=bench_device,
            eval_accuracy=not args.skip_accuracy_eval,
        )
    )
    benchmark_rows.append(
        benchmark_model_variant(
            label="PyTorch (.pt stripped)",
            model_path=stripped_pt,
            data_yaml=data_yaml,
            test_images=bench_subset,
            imgsz=args.imgsz,
            conf=args.conf,
            iou=args.iou,
            device=bench_device,
            eval_accuracy=False,  # identical weights to original .pt
        )
    )
    benchmark_rows.append(
        benchmark_model_variant(
            label="ONNX FP32",
            model_path=onnx_fp32_dst,
            data_yaml=data_yaml,
            test_images=bench_subset,
            imgsz=args.imgsz,
            conf=args.conf,
            iou=args.iou,
            device="cpu",
            eval_accuracy=not args.skip_accuracy_eval,
        )
    )
    if onnx_int8_dst is not None and onnx_int8_dst.exists():
        try:
            benchmark_rows.append(
                benchmark_model_variant(
                    label="ONNX INT8 (dynamic)",
                    model_path=onnx_int8_dst,
                    data_yaml=data_yaml,
                    test_images=bench_subset,
                    imgsz=args.imgsz,
                    conf=args.conf,
                    iou=args.iou,
                    device="cpu",
                    eval_accuracy=not args.skip_accuracy_eval,
                )
            )
        except Exception as exc:
            logger.warning("Benchmarking ONNX INT8 failed (%s)", exc)

    bench_df = pd.DataFrame(benchmark_rows)
    bench_csv = results_dir / "model_export_benchmark.csv"
    bench_df.to_csv(bench_csv, index=False)

    summary = {
        "cuda_available": cuda_ok,
        "benchmark_device": str(bench_device),
        "benchmark_images_count": len(bench_subset),
        "exported_models": exported_paths,
        "benchmarks": benchmark_rows,
        "benchmark_csv": str(bench_csv),
    }
    (results_dir / "model_export_report.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    logger.info("Model export & benchmark complete. Saved to %s", results_dir / "model_export_report.json")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export and benchmark YOLO11 edge deployment formats.")
    parser.add_argument("--weights", type=Path, default=None, help="Path to trained best.pt")
    parser.add_argument("--data", type=Path, default=Path("configs/data.yaml"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--opset", type=int, default=12)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--bench-images", type=int, default=30, help="Number of test images for latency benchmark (0=all)")
    parser.add_argument("--force-fp16", action="store_true", help="Attempt FP16 ONNX export even without CUDA")
    parser.add_argument("--skip-accuracy-eval", action="store_true", help="Skip mAP evaluation during export")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        summary = export_and_benchmark(args)
        print(json.dumps(summary, indent=2))
        return 0
    except Exception as exc:
        logger.exception("Export/benchmark failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
