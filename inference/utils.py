"""Shared inference utilities for OpenCV-based floating garbage detection."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from ultralytics import YOLO

logger = logging.getLogger(__name__)

PALETTE = [
    (0, 215, 255),   # Amber/gold for litter
    (50, 220, 100),
    (255, 165, 0),
    (255, 105, 180),
]


def resolve_default_weights(project_root: Path, requested: Path | None = None) -> Path:
    """Resolve model weights (.pt or .onnx) relative to project root."""
    if requested is not None:
        p = requested if requested.is_absolute() else (project_root / requested)
        if not p.exists():
            raise FileNotFoundError(f"Model weights not found: {p}")
        return p

    for candidate in (
        project_root / "models" / "best.pt",
        project_root / "models" / "best.onnx",
    ):
        if candidate.exists():
            return candidate

    run_candidates = sorted(
        (project_root / "runs").rglob("best.pt"),
        key=lambda x: x.stat().st_mtime,
        reverse=True,
    )
    if run_candidates:
        return run_candidates[0]

    raise FileNotFoundError(
        "No trained model found in models/ or runs/. Run scripts/train.py first."
    )


def load_detector(weights_path: Path) -> YOLO:
    """Load a YOLO (.pt or .onnx) detection model via Ultralytics."""
    logger.info("Loading model weights: %s", weights_path)
    return YOLO(str(weights_path), task="detect")


def extract_detections(result: Any, class_names: dict[int, str] | list[str]) -> list[dict[str, Any]]:
    """Extract bounding boxes, confidence scores, and class names from a YOLO Result."""
    detections: list[dict[str, Any]] = []
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return detections

    xyxy_arr = boxes.xyxy.cpu().numpy()
    conf_arr = boxes.conf.cpu().numpy()
    cls_arr = boxes.cls.cpu().numpy().astype(int)

    for (x1, y1, x2, y2), conf, cls_id in zip(xyxy_arr, conf_arr, cls_arr):
        if isinstance(class_names, dict):
            label = class_names.get(cls_id, f"class_{cls_id}")
        else:
            label = class_names[cls_id] if 0 <= cls_id < len(class_names) else f"class_{cls_id}"
        detections.append(
            {
                "class_id": int(cls_id),
                "class_name": str(label),
                "confidence": float(conf),
                "bbox_xyxy": [float(x1), float(y1), float(x2), float(y2)],
            }
        )
    return detections


def draw_detections_overlay(
    frame_bgr: np.ndarray,
    detections: list[dict[str, Any]],
    fps: float | None = None,
    conf_thresh: float | None = None,
) -> np.ndarray:
    """Draw bounding boxes, class labels, confidence scores, count, and FPS on frame."""
    vis = frame_bgr.copy()
    for det in detections:
        x1, y1, x2, y2 = (int(round(v)) for v in det["bbox_xyxy"])
        cls_id = det["class_id"]
        label = det["class_name"]
        conf = det["confidence"]
        color = PALETTE[cls_id % len(PALETTE)]

        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        text = f"{label} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        ty = max(th + 6, y1 - 4)
        cv2.rectangle(vis, (x1, ty - th - 6), (x1 + tw + 8, ty + 2), color, -1)
        cv2.putText(
            vis,
            text,
            (x1 + 4, ty - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )

    # HUD banner at top-left
    hud_parts = [f"Detections: {len(detections)}"]
    if fps is not None:
        hud_parts.append(f"FPS: {fps:.1f}")
    if conf_thresh is not None:
        hud_parts.append(f"Conf >= {conf_thresh:.2f}")
    hud_text = " | ".join(hud_parts)

    (hw, hh), _ = cv2.getTextSize(hud_text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
    cv2.rectangle(vis, (10, 10), (22 + hw, 24 + hh), (20, 20, 20), -1)
    cv2.putText(
        vis,
        hud_text,
        (16, 18 + hh),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 180),
        2,
        cv2.LINE_AA,
    )
    return vis
