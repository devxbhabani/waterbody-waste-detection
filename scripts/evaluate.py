"""Evaluate a trained YOLO floating-garbage detection model on the held-out test split.

Computes:
- Precision, Recall, F1-score, mAP@50, mAP@50-95
- Per-class performance
- Confusion matrix & Precision-Recall / F1 curves
- Inference speed (FPS & ms/image) and model size (MB, parameters)
- Scale-stratified error analysis (small vs medium vs large objects, FP/FN samples)
- Training/validation loss curves and GT-vs-Prediction visualizations

Usage:
    python scripts/evaluate.py
    python scripts/evaluate.py --weights runs/detect/yolo11n_tudgv/weights/best.pt --conf 0.25 --iou 0.5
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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import plot_training_curves

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def resolve_weights_path(project_root: Path, requested: Path | None) -> Path:
    """Resolve weights path: explicit path -> models/best.pt -> latest runs/**/best.pt."""
    if requested is not None:
        p = requested if requested.is_absolute() else (project_root / requested)
        if p.exists():
            return p
        raise FileNotFoundError(f"Requested weights not found: {p}")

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

    raise FileNotFoundError(
        "No trained best.pt weights found in models/ or runs/. Train a model first."
    )


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between two [N, 4] and [M, 4] xyxy pixel arrays."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    ax1, ay1, ax2, ay2 = boxes_a[:, 0:1], boxes_a[:, 1:2], boxes_a[:, 2:3], boxes_a[:, 3:4]
    bx1, by1, bx2, by2 = boxes_b[:, 0], boxes_b[:, 1], boxes_b[:, 2], boxes_b[:, 3]

    ix1 = np.maximum(ax1, bx1)
    iy1 = np.maximum(ay1, by1)
    ix2 = np.minimum(ax2, bx2)
    iy2 = np.minimum(ay2, by2)

    iw = np.maximum(0.0, ix2 - ix1)
    ih = np.maximum(0.0, iy2 - iy1)
    inter = iw * ih

    area_a = np.maximum(0.0, (ax2 - ax1) * (ay2 - ay1))
    area_b = np.maximum(0.0, (bx2 - bx1) * (by2 - by1))
    union = np.maximum(1e-6, area_a + area_b - inter)
    return inter / union


def greedy_match_predictions(
    gt_boxes: np.ndarray,
    gt_cls: np.ndarray,
    pred_boxes: np.ndarray,
    pred_cls: np.ndarray,
    pred_conf: np.ndarray,
    iou_thresh: float = 0.5,
) -> tuple[list[bool], list[bool]]:
    """Greedily match predictions (sorted by confidence) to ground truth boxes of same class."""
    gt_matched = [False] * len(gt_boxes)
    pred_tp = [False] * len(pred_boxes)
    if len(gt_boxes) == 0 or len(pred_boxes) == 0:
        return gt_matched, pred_tp

    order = np.argsort(-pred_conf)
    ious = compute_iou_matrix(pred_boxes, gt_boxes)

    for p_idx in order:
        best_gt = -1
        best_iou = iou_thresh
        for g_idx in range(len(gt_boxes)):
            if gt_matched[g_idx] or int(gt_cls[g_idx]) != int(pred_cls[p_idx]):
                continue
            if ious[p_idx, g_idx] >= best_iou:
                best_iou = float(ious[p_idx, g_idx])
                best_gt = g_idx
        if best_gt >= 0:
            gt_matched[best_gt] = True
            pred_tp[p_idx] = True

    return gt_matched, pred_tp


def load_yolo_gt_xyxy(label_path: Path, img_w: int, img_h: int) -> tuple[np.ndarray, np.ndarray]:
    """Load YOLO TXT labels as (cls_ids, xyxy_pixels)."""
    if not label_path.exists():
        return np.zeros((0,), dtype=np.int64), np.zeros((0, 4), dtype=np.float32)
    lines = [ln.strip() for ln in label_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        return np.zeros((0,), dtype=np.int64), np.zeros((0, 4), dtype=np.float32)

    cls_list: list[int] = []
    box_list: list[list[float]] = []
    for ln in lines:
        parts = ln.split()
        cls_list.append(int(parts[0]))
        xc, yc, bw, bh = (float(x) for x in parts[1:5])
        x1 = (xc - bw / 2.0) * img_w
        y1 = (yc - bh / 2.0) * img_h
        x2 = (xc + bw / 2.0) * img_w
        y2 = (yc + bh / 2.0) * img_h
        box_list.append([x1, y1, x2, y2])
    return np.array(cls_list, dtype=np.int64), np.array(box_list, dtype=np.float32)


def draw_gt_vs_pred(
    img_bgr: np.ndarray,
    gt_boxes: np.ndarray,
    pred_boxes: np.ndarray,
    pred_cls: np.ndarray,
    pred_conf: np.ndarray,
    class_names: list[str],
) -> np.ndarray:
    """Draw Ground Truth (green) and Model Predictions (orange/cyan) on image."""
    vis = img_bgr.copy()
    for x1, y1, x2, y2 in gt_boxes.astype(int):
        cv2.rectangle(vis, (x1, y1), (x2, y2), (50, 220, 50), 2)

    for (x1, y1, x2, y2), cid, conf in zip(pred_boxes.astype(int), pred_cls, pred_conf):
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 165, 255), 2)
        cname = class_names[int(cid)] if int(cid) < len(class_names) else f"cls_{cid}"
        txt = f"{cname} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        ty = max(th + 4, y1 - 3)
        cv2.rectangle(vis, (x1, ty - th - 4), (x1 + tw + 6, ty + 2), (0, 165, 255), -1)
        cv2.putText(vis, txt, (x1 + 3, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)
    return vis


def run_error_and_speed_analysis(
    model: YOLO,
    test_images_dir: Path,
    test_labels_dir: Path,
    class_names: list[str],
    eval_dir: Path,
    imgsz: int,
    conf_thresh: float,
    iou_thresh: float,
    device: str | int,
) -> dict[str, Any]:
    """Measure test-set inference FPS, scale-stratified recall/FP/FN, and render sample predictions."""
    test_images = sorted(
        p for p in test_images_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if not test_images:
        raise FileNotFoundError(f"No test images found in {test_images_dir}")

    # Warm-up inference
    warmup_img = cv2.imread(str(test_images[0]))
    for _ in range(3):
        model.predict(warmup_img, imgsz=imgsz, conf=conf_thresh, iou=iou_thresh, device=device, verbose=False)

    scale_stats = {
        "small (<32^2 at 640px)": {"gt": 0, "tp": 0, "fn": 0},
        "medium (32^2-96^2 at 640px)": {"gt": 0, "tp": 0, "fn": 0},
        "large (>=96^2 at 640px)": {"gt": 0, "tp": 0, "fn": 0},
    }
    total_tp = 0
    total_fp = 0
    total_fn = 0
    per_image_errors: list[dict[str, Any]] = []
    latencies_ms: list[float] = []

    preds_dir = eval_dir / "sample_predictions"
    preds_dir.mkdir(parents=True, exist_ok=True)

    for img_path in test_images:
        img = cv2.imread(str(img_path))
        h_img, w_img = img.shape[:2]
        gt_cls, gt_boxes = load_yolo_gt_xyxy(test_labels_dir / f"{img_path.stem}.txt", w_img, h_img)

        t0 = time.perf_counter()
        res_list = model.predict(
            img, imgsz=imgsz, conf=conf_thresh, iou=iou_thresh, device=device, verbose=False
        )
        t1 = time.perf_counter()
        latencies_ms.append((t1 - t0) * 1000.0)

        boxes_obj = res_list[0].boxes
        if boxes_obj is not None and len(boxes_obj) > 0:
            pred_boxes = boxes_obj.xyxy.cpu().numpy()
            pred_cls = boxes_obj.cls.cpu().numpy().astype(np.int64)
            pred_conf = boxes_obj.conf.cpu().numpy()
        else:
            pred_boxes = np.zeros((0, 4), dtype=np.float32)
            pred_cls = np.zeros((0,), dtype=np.int64)
            pred_conf = np.zeros((0,), dtype=np.float32)

        gt_matched, pred_tp = greedy_match_predictions(
            gt_boxes, gt_cls, pred_boxes, pred_cls, pred_conf, iou_thresh=0.5
        )

        img_tp = sum(pred_tp)
        img_fp = len(pred_tp) - img_tp
        img_fn = len(gt_matched) - sum(gt_matched)
        total_tp += img_tp
        total_fp += img_fp
        total_fn += img_fn

        # Scale bucket breakdown (scaled to 640x640 equivalent)
        for g_idx, matched in enumerate(gt_matched):
            x1, y1, x2, y2 = gt_boxes[g_idx]
            area_640 = ((x2 - x1) / w_img * 640.0) * ((y2 - y1) / h_img * 640.0)
            if area_640 < 32 * 32:
                bucket = "small (<32^2 at 640px)"
            elif area_640 < 96 * 96:
                bucket = "medium (32^2-96^2 at 640px)"
            else:
                bucket = "large (>=96^2 at 640px)"
            scale_stats[bucket]["gt"] += 1
            if matched:
                scale_stats[bucket]["tp"] += 1
            else:
                scale_stats[bucket]["fn"] += 1

        per_image_errors.append(
            {
                "filename": img_path.name,
                "gt_count": len(gt_boxes),
                "pred_count": len(pred_boxes),
                "tp": img_tp,
                "fp": img_fp,
                "fn": img_fn,
                "img": img,
                "gt_boxes": gt_boxes,
                "pred_boxes": pred_boxes,
                "pred_cls": pred_cls,
                "pred_conf": pred_conf,
            }
        )

    # Compute scale recall
    for bucket, vals in scale_stats.items():
        gt = vals["gt"]
        vals["recall"] = round(vals["tp"] / gt, 4) if gt > 0 else None

    mean_latency_ms = float(np.mean(latencies_ms))
    fps = 1000.0 / mean_latency_ms if mean_latency_ms > 0 else 0.0

    # Render grid: 6 representative predictions + 3 hardest error cases (highest FP+FN)
    per_image_errors.sort(key=lambda r: (r["fp"] + r["fn"], -r["tp"]), reverse=True)
    hardest = per_image_errors[:4]
    accurate = sorted(per_image_errors, key=lambda r: (r["fp"] + r["fn"], -r["tp"]))[:5]
    chosen = accurate + hardest

    cols = 3
    rows = int(np.ceil(len(chosen) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(18, rows * 4.2))
    axes = np.atleast_2d(axes)
    for ax in axes.flatten():
        ax.axis("off")

    for idx, item in enumerate(chosen):
        vis = draw_gt_vs_pred(
            item["img"],
            item["gt_boxes"],
            item["pred_boxes"],
            item["pred_cls"],
            item["pred_conf"],
            class_names,
        )
        cv2.imwrite(str(preds_dir / f"pred_{item['filename']}"), vis)
        r, c = divmod(idx, cols)
        axes[r, c].imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
        axes[r, c].set_title(
            f"{item['filename']} | GT:{item['gt_count']} TP:{item['tp']} FP:{item['fp']} FN:{item['fn']}",
            fontsize=10,
        )

    fig.suptitle(
        "Test Set Predictions (Green = Ground Truth, Orange = Prediction)",
        fontsize=14,
        fontweight="bold",
    )
    plt.tight_layout()
    grid_path = eval_dir / "sample_predictions_grid.png"
    fig.savefig(grid_path, dpi=150)
    plt.close(fig)

    error_summary_rows = [
        {k: v for k, v in row.items() if k not in {"img", "gt_boxes", "pred_boxes", "pred_cls", "pred_conf"}}
        for row in per_image_errors
    ]
    pd.DataFrame(error_summary_rows).to_csv(eval_dir / "test_per_image_errors.csv", index=False)

    return {
        "test_images_evaluated": len(test_images),
        "conf_threshold": conf_thresh,
        "iou_threshold": iou_thresh,
        "mean_inference_ms": round(mean_latency_ms, 2),
        "fps": round(fps, 2),
        "at_conf_counts": {"TP": total_tp, "FP": total_fp, "FN": total_fn},
        "scale_stratified_recall": scale_stats,
        "hardest_test_images": error_summary_rows[:10],
        "sample_predictions_grid": str(grid_path),
    }


def evaluate_model(args: argparse.Namespace) -> dict[str, Any]:
    """Run full evaluation on the test split and archive plots & reports."""
    project_root = Path(__file__).resolve().parent.parent
    weights_path = resolve_weights_path(project_root, args.weights)
    data_yaml = args.data if args.data.is_absolute() else (project_root / args.data)
    eval_dir = project_root / "results" / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)

    device: str | int = (
        0 if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device)
    )
    logger.info("Evaluating weights %s on test split (device=%s)", weights_path, device)

    # Load data.yaml to locate test images/labels & class names
    data_cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    dataset_base = Path(data_cfg["path"])
    if not dataset_base.is_absolute():
        dataset_base = project_root / dataset_base
    test_images_dir = dataset_base / data_cfg["test"]
    test_labels_dir = test_images_dir.parent / "labels"
    names_raw = data_cfg["names"]
    class_names = (
        [names_raw[k] for k in sorted(names_raw.keys())]
        if isinstance(names_raw, dict)
        else list(names_raw)
    )

    model = YOLO(str(weights_path))
    param_count = sum(p.numel() for p in model.model.parameters())
    model_size_mb = weights_path.stat().st_size / (1024 * 1024)

    # Official Ultralytics test-split evaluation (generates PR curves & confusion matrix)
    val_res = model.val(
        data=str(data_yaml),
        split="test",
        imgsz=args.imgsz,
        batch=args.batch,
        conf=0.001,  # standard mAP evaluation threshold
        iou=0.6,
        device=device,
        project=str(project_root / "runs" / "detect"),
        name=args.name,
        exist_ok=True,
        plots=True,
        verbose=True,
    )

    # Extract standard metrics
    precision = float(val_res.box.mp)
    recall = float(val_res.box.mr)
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    map50 = float(val_res.box.map50)
    map50_95 = float(val_res.box.map)

    per_class_metrics: list[dict[str, Any]] = []
    for idx, cname in enumerate(class_names):
        p_c, r_c, ap50_c, ap_c = val_res.box.class_result(idx)
        f1_c = (2.0 * p_c * r_c / (p_c + r_c)) if (p_c + r_c) > 0 else 0.0
        per_class_metrics.append(
            {
                "class_id": idx,
                "class_name": cname,
                "precision": round(float(p_c), 4),
                "recall": round(float(r_c), 4),
                "f1_score": round(float(f1_c), 4),
                "mAP50": round(float(ap50_c), 4),
                "mAP50_95": round(float(ap_c), 4),
            }
        )

    # Copy Ultralytics-generated plots into results/evaluation/
    val_save_dir = Path(val_res.save_dir)
    for plot_name in (
        "confusion_matrix.png",
        "confusion_matrix_normalized.png",
        "BoxPR_curve.png",
        "BoxF1_curve.png",
        "BoxP_curve.png",
        "BoxR_curve.png",
        "PR_curve.png",
        "F1_curve.png",
        "P_curve.png",
        "R_curve.png",
    ):
        src = val_save_dir / plot_name
        if src.exists():
            shutil.copy2(src, eval_dir / plot_name)

    # Also plot training/validation curves if training run results.csv exists
    run_results_csv = weights_path.parent.parent / "results.csv"
    if run_results_csv.exists():
        plot_training_curves(
            run_results_csv, eval_dir / "training_and_validation_losses.png"
        )

    error_and_speed = run_error_and_speed_analysis(
        model=model,
        test_images_dir=test_images_dir,
        test_labels_dir=test_labels_dir,
        class_names=class_names,
        eval_dir=eval_dir,
        imgsz=args.imgsz,
        conf_thresh=args.conf,
        iou_thresh=args.iou,
        device=device,
    )

    report = {
        "weights_evaluated": str(weights_path),
        "model_size_mb": round(model_size_mb, 2),
        "parameters": int(param_count),
        "test_metrics": {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1_score": round(f1, 4),
            "mAP50": round(map50, 4),
            "mAP50_95": round(map50_95, 4),
        },
        "per_class_metrics": per_class_metrics,
        "ultralytics_speed_ms": {k: round(float(v), 2) for k, v in val_res.speed.items()},
        "error_and_speed_analysis": error_and_speed,
        "evaluation_dir": str(eval_dir),
    }

    (eval_dir / "evaluation_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    md_lines = [
        "# YOLO11 Test-Set Evaluation Report",
        "",
        f"- **Evaluated weights:** `{weights_path}`",
        f"- **Model size:** {report['model_size_mb']} MB ({param_count:,} parameters)",
        f"- **Test images:** {error_and_speed['test_images_evaluated']}",
        "",
        "## Overall Test Metrics",
        f"- **Precision:** {report['test_metrics']['precision']:.4f}",
        f"- **Recall:** {report['test_metrics']['recall']:.4f}",
        f"- **F1-score:** {report['test_metrics']['f1_score']:.4f}",
        f"- **mAP@50:** {report['test_metrics']['mAP50']:.4f}",
        f"- **mAP@50-95:** {report['test_metrics']['mAP50_95']:.4f}",
        f"- **End-to-end Inference Speed:** {error_and_speed['mean_inference_ms']} ms/img ({error_and_speed['fps']} FPS on {device})",
        "",
        "## Scale-Stratified Error Analysis (at conf=" + str(args.conf) + ")",
    ]
    for bucket, vals in error_and_speed["scale_stratified_recall"].items():
        md_lines.append(
            f"- **{bucket}:** GT={vals['gt']}, TP={vals['tp']}, FN={vals['fn']}, Recall={vals['recall']}"
        )
    (eval_dir / "evaluation_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    logger.info("Evaluation complete. Report saved to %s", eval_dir / "evaluation_report.json")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate trained YOLO model on TUD-GV test set.")
    parser.add_argument("--weights", type=Path, default=None, help="Path to trained .pt weights")
    parser.add_argument("--data", type=Path, default=Path("configs/data.yaml"), help="Path to data.yaml")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold for error/FPS analysis")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--name", type=str, default="eval_test")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        report = evaluate_model(args)
        print(json.dumps(report, indent=2))
        return 0
    except Exception as exc:
        logger.exception("Evaluation failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
