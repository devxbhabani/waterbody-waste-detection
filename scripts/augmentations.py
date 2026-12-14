"""Waterbody-realistic data augmentations preserving small-object visibility.

Provides:
1. Ultralytics-compatible on-the-fly photometric & sensor augmentation transform
   (mild blur, slight Gaussian noise, mild brightness/contrast jitter).
2. Safe bounding-box-preserving geometric augmentations (horizontal flip, small rotation,
   moderate scaling, and box-valid random cropping) for visualization/verification.
3. Preview generator rendering an augmentation gallery to results/visualizations/.

Usage:
    python scripts/augmentations.py
"""

from __future__ import annotations

import argparse
import logging
import random
import sys
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# Recommended Ultralytics augmentation hyperparameters tuned for small floating litter:
# - Preserves small objects (moderate mosaic/scale, no erasing, no upside-down flip)
# - Simulates realistic water surface lighting, ripples, and camera angle shifts
WATERBODY_YOLO_AUG_HYP: dict[str, Any] = {
    "hsv_h": 0.015,     # subtle water tint variation
    "hsv_s": 0.35,      # water/sun saturation shifts
    "hsv_v": 0.30,      # sun glare / cloud shadow brightness shifts
    "degrees": 8.0,     # small drone/camera roll rotations
    "translate": 0.08,  # gentle framing shift
    "scale": 0.25,      # moderate scaling (avoids shrinking tiny litter below visibility)
    "shear": 0.0,       # avoid unrealistic perspective shear
    "perspective": 0.0,
    "flipud": 0.0,      # water reflections have vertical orientation; keep flipud=0
    "fliplr": 0.5,      # horizontal mirroring is realistic on water
    "mosaic": 0.4,      # moderate mosaic to keep small objects intact
    "mixup": 0.0,       # mixup creates ghosted double-water artifacts
    "copy_paste": 0.0,
    "erasing": 0.0,     # avoid erasing tiny litter objects
    "close_mosaic": 15, # disable mosaic in final 15 epochs for clean small-box refinement
}


class WaterbodyPhotometricTransform:
    """Lightweight Ultralytics-compatible transform adding realistic waterbody sensor effects.

    Applies mild contrast/brightness variation, mild Gaussian blur (motion/ripple),
    and slight sensor noise without altering bounding-box geometry.
    """

    def __init__(
        self,
        p_contrast: float = 0.35,
        p_blur: float = 0.20,
        p_noise: float = 0.20,
        seed: int | None = None,
    ) -> None:
        self.p_contrast = p_contrast
        self.p_blur = p_blur
        self.p_noise = p_noise
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)

    def __call__(self, labels: dict[str, Any]) -> dict[str, Any]:
        img = labels.get("img")
        if img is None or not isinstance(img, np.ndarray) or img.ndim != 3:
            return labels

        out = img
        # Mild brightness/contrast adjustment (sun glare / shadow)
        if self.rng.random() < self.p_contrast:
            alpha = self.rng.uniform(0.85, 1.18)  # contrast
            beta = self.rng.uniform(-14.0, 14.0)  # brightness
            out = cv2.convertScaleAbs(out, alpha=alpha, beta=beta)

        # Mild blur (simulating drone vibration / gentle defocus)
        if self.rng.random() < self.p_blur:
            k = self.rng.choice([3])
            out = cv2.GaussianBlur(out, (k, k), sigmaX=self.rng.uniform(0.4, 0.9))

        # Slight Gaussian noise
        if self.rng.random() < self.p_noise:
            sigma = self.rng.uniform(2.0, 6.0)
            noise = self.np_rng.normal(0.0, sigma, size=out.shape).astype(np.float32)
            out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)

        labels["img"] = out
        return labels


def yolo_to_xyxy_pixels(
    boxes_yolo: np.ndarray, width: int, height: int
) -> np.ndarray:
    """Convert normalized [xc, yc, w, h] array to pixel [x1, y1, x2, y2]."""
    if len(boxes_yolo) == 0:
        return np.zeros((0, 4), dtype=np.float32)
    xyxy = np.zeros_like(boxes_yolo, dtype=np.float32)
    xyxy[:, 0] = (boxes_yolo[:, 0] - boxes_yolo[:, 2] / 2.0) * width
    xyxy[:, 1] = (boxes_yolo[:, 1] - boxes_yolo[:, 3] / 2.0) * height
    xyxy[:, 2] = (boxes_yolo[:, 0] + boxes_yolo[:, 2] / 2.0) * width
    xyxy[:, 3] = (boxes_yolo[:, 1] + boxes_yolo[:, 3] / 2.0) * height
    return xyxy


def xyxy_pixels_to_yolo(
    xyxy: np.ndarray, width: int, height: int
) -> np.ndarray:
    """Convert pixel [x1, y1, x2, y2] array to normalized [xc, yc, w, h]."""
    if len(xyxy) == 0:
        return np.zeros((0, 4), dtype=np.float32)
    yolo = np.zeros_like(xyxy, dtype=np.float32)
    yolo[:, 0] = ((xyxy[:, 0] + xyxy[:, 2]) / 2.0) / width
    yolo[:, 1] = ((xyxy[:, 1] + xyxy[:, 3]) / 2.0) / height
    yolo[:, 2] = (xyxy[:, 2] - xyxy[:, 0]) / width
    yolo[:, 3] = (xyxy[:, 3] - xyxy[:, 1]) / height
    return yolo


def safe_random_crop(
    img: np.ndarray,
    cls_ids: np.ndarray,
    boxes_yolo: np.ndarray,
    min_scale: float = 0.70,
    min_box_visibility: float = 0.70,
    min_box_px: float = 6.0,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Perform random cropping only when at least one valid bounding box remains intact."""
    if rng is None:
        rng = np.random.default_rng()
    h, w = img.shape[:2]
    if len(boxes_yolo) == 0:
        return img, cls_ids, boxes_yolo

    xyxy = yolo_to_xyxy_pixels(boxes_yolo, w, h)
    orig_areas = np.maximum(1.0, (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1]))

    for _ in range(25):
        scale = float(rng.uniform(min_scale, 0.95))
        crop_w = int(w * scale)
        crop_h = int(h * scale)
        x0 = int(rng.integers(0, max(1, w - crop_w + 1)))
        y0 = int(rng.integers(0, max(1, h - crop_h + 1)))
        x1, y1 = x0 + crop_w, y0 + crop_h

        ix1 = np.clip(xyxy[:, 0], x0, x1) - x0
        iy1 = np.clip(xyxy[:, 1], y0, y1) - y0
        ix2 = np.clip(xyxy[:, 2], x0, x1) - x0
        iy2 = np.clip(xyxy[:, 3], y0, y1) - y0

        iw = np.maximum(0.0, ix2 - ix1)
        ih = np.maximum(0.0, iy2 - iy1)
        inter_area = iw * ih
        keep = (
            (inter_area / orig_areas >= min_box_visibility)
            & (iw >= min_box_px)
            & (ih >= min_box_px)
        )
        if np.any(keep):
            cropped_img = img[y0:y1, x0:x1]
            kept_xyxy = np.stack([ix1[keep], iy1[keep], ix2[keep], iy2[keep]], axis=1)
            new_yolo = xyxy_pixels_to_yolo(kept_xyxy, crop_w, crop_h)
            return cropped_img, cls_ids[keep], new_yolo

    return img, cls_ids, boxes_yolo


def rotate_small_angle(
    img: np.ndarray,
    cls_ids: np.ndarray,
    boxes_yolo: np.ndarray,
    angle_deg: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rotate image by a small angle and recompute axis-aligned YOLO bounding boxes."""
    h, w = img.shape[:2]
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
    rot_img = cv2.warpAffine(img, mat, (w, h), borderMode=cv2.BORDER_REFLECT_101)

    if len(boxes_yolo) == 0:
        return rot_img, cls_ids, boxes_yolo

    xyxy = yolo_to_xyxy_pixels(boxes_yolo, w, h)
    new_xyxy: list[list[float]] = []
    kept_cls: list[int] = []

    for cid, (x1, y1, x2, y2) in zip(cls_ids, xyxy):
        corners = np.array([[x1, y1, 1], [x2, y1, 1], [x2, y2, 1], [x1, y2, 1]], dtype=np.float32)
        tc = (mat @ corners.T).T
        nx1 = float(np.clip(tc[:, 0].min(), 0, w))
        ny1 = float(np.clip(tc[:, 1].min(), 0, h))
        nx2 = float(np.clip(tc[:, 0].max(), 0, w))
        ny2 = float(np.clip(tc[:, 1].max(), 0, h))
        if (nx2 - nx1) >= 4.0 and (ny2 - ny1) >= 4.0:
            new_xyxy.append([nx1, ny1, nx2, ny2])
            kept_cls.append(int(cid))

    if not new_xyxy:
        return img, cls_ids, boxes_yolo
    return rot_img, np.array(kept_cls, dtype=np.int64), xyxy_pixels_to_yolo(
        np.array(new_xyxy, dtype=np.float32), w, h
    )


def draw_boxes(img_bgr: np.ndarray, boxes_yolo: np.ndarray) -> np.ndarray:
    """Draw normalized YOLO boxes onto an image copy."""
    vis = img_bgr.copy()
    h, w = vis.shape[:2]
    for xc, yc, bw, bh in boxes_yolo:
        x1 = max(0, int((xc - bw / 2.0) * w))
        y1 = max(0, int((yc - bh / 2.0) * h))
        x2 = min(w - 1, int((xc + bw / 2.0) * w))
        y2 = min(h - 1, int((yc + bh / 2.0) * h))
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 215, 255), 3)
    return vis


def render_augmentation_preview(
    train_dir: Path, output_path: Path, seed: int = 42
) -> Path:
    """Render a 2x3 preview grid demonstrating realistic waterbody augmentations."""
    images = sorted((train_dir / "images").glob("*.jpg"))
    if not images:
        raise FileNotFoundError(f"No training images found in {train_dir / 'images'}")

    sample_img_path = images[min(len(images) // 3, len(images) - 1)]
    sample_lbl_path = train_dir / "labels" / f"{sample_img_path.stem}.txt"

    img = cv2.imread(str(sample_img_path))
    rows = [
        [float(x) for x in ln.split()]
        for ln in sample_lbl_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    arr = np.array(rows, dtype=np.float32)
    cls_ids = arr[:, 0].astype(np.int64)
    boxes = arr[:, 1:5]

    rng = np.random.default_rng(seed)

    # 1. Original
    orig_vis = draw_boxes(img, boxes)

    # 2. Horizontal flip
    flip_img = cv2.flip(img, 1)
    flip_boxes = boxes.copy()
    flip_boxes[:, 0] = 1.0 - flip_boxes[:, 0]
    flip_vis = draw_boxes(flip_img, flip_boxes)

    # 3. Small rotation (+7 deg)
    rot_img, _, rot_boxes = rotate_small_angle(img, cls_ids, boxes, angle_deg=7.0)
    rot_vis = draw_boxes(rot_img, rot_boxes)

    # 4. Safe random crop
    crop_img, _, crop_boxes = safe_random_crop(img, cls_ids, boxes, min_scale=0.72, rng=rng)
    crop_vis = draw_boxes(crop_img, crop_boxes)

    # 5. Brightness / Contrast / Saturation shift
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.25, 0, 255)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * 1.12, 0, 255)
    bcs_img = cv2.convertScaleAbs(cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR), alpha=1.12, beta=6)
    bcs_vis = draw_boxes(bcs_img, boxes)

    # 6. Mild blur + slight sensor noise
    blur_img = cv2.GaussianBlur(img, (3, 3), sigmaX=0.8)
    noise = rng.normal(0.0, 5.0, size=blur_img.shape).astype(np.float32)
    bn_img = np.clip(blur_img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    bn_vis = draw_boxes(bn_img, boxes)

    panels = [
        ("Original", orig_vis),
        ("Horizontal Flip", flip_vis),
        ("Small Rotation (+7 deg)", rot_vis),
        ("Safe Random Crop (>=70% box)", crop_vis),
        ("Brightness / Contrast / Sat", bcs_vis),
        ("Mild Blur + Slight Noise", bn_vis),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(18, 8.5))
    fig.suptitle(
        f"Waterbody-Realistic Augmentations Preview ({sample_img_path.name})",
        fontsize=14,
        fontweight="bold",
    )
    for ax, (title, bgr) in zip(axes.flatten(), panels):
        ax.imshow(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        ax.set_title(title, fontsize=11)
        ax.axis("off")

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    logger.info("Saved augmentation preview to %s", output_path)
    return output_path


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Generate waterbody augmentation preview.")
    parser.add_argument("--train-dir", type=Path, default=project_root / "dataset" / "train")
    parser.add_argument(
        "--output",
        type=Path,
        default=project_root / "results" / "visualizations" / "augmentation_preview.png",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        render_augmentation_preview(args.train_dir, args.output, seed=args.seed)
        return 0
    except Exception as exc:
        logger.exception("Failed to render augmentation preview: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
