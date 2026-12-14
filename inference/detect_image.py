"""Run floating garbage detection on a single image or a directory of images.

Usage:
    python inference/detect_image.py --source dataset/test/images/exp14_pic130.jpg --save
    python inference/detect_image.py --source dataset/test/images --output-dir results/predictions --save --show
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import (
    draw_detections_overlay,
    extract_detections,
    load_detector,
    resolve_default_weights,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def run_image_detection(args: argparse.Namespace) -> list[dict]:
    """Detect floating garbage in an image file or folder of images."""
    project_root = Path(__file__).resolve().parent.parent
    weights_path = resolve_default_weights(project_root, args.weights)
    model = load_detector(weights_path)

    source_path = args.source if args.source.is_absolute() else (project_root / args.source)
    if not source_path.exists():
        raise FileNotFoundError(f"Source image/directory not found: {source_path}")

    if source_path.is_dir():
        image_paths = sorted(
            p for p in source_path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
    else:
        image_paths = [source_path]

    if not image_paths:
        raise FileNotFoundError(f"No supported images found at {source_path}")

    output_dir = args.output_dir if args.output_dir.is_absolute() else (project_root / args.output_dir)
    if args.save:
        output_dir.mkdir(parents=True, exist_ok=True)

    all_records: list[dict] = []
    for img_path in image_paths:
        img = cv2.imread(str(img_path))
        if img is None:
            logger.warning("Failed to read image %s; skipping.", img_path)
            continue

        t0 = time.perf_counter()
        results = model.predict(
            img,
            imgsz=args.imgsz,
            conf=args.conf,
            iou=args.iou,
            device=None if args.device == "auto" else args.device,
            verbose=False,
        )
        dt = time.perf_counter() - t0
        fps = 1.0 / dt if dt > 0 else 0.0

        res = results[0]
        detections = extract_detections(res, res.names)
        vis = draw_detections_overlay(img, detections, fps=fps, conf_thresh=args.conf)

        logger.info(
            "%s -> %d objects detected (%.1f ms, %.1f FPS)",
            img_path.name,
            len(detections),
            dt * 1000.0,
            fps,
        )

        record = {
            "image": str(img_path),
            "inference_ms": round(dt * 1000.0, 2),
            "fps": round(fps, 2),
            "num_detections": len(detections),
            "detections": detections,
        }
        all_records.append(record)

        if args.save:
            out_img = output_dir / f"det_{img_path.name}"
            cv2.imwrite(str(out_img), vis)

        if args.show:
            cv2.imshow("Floating Garbage Detection - Image", vis)
            key = cv2.waitKey(0) & 0xFF
            if key in (ord("q"), 27):
                break

    if args.show:
        cv2.destroyAllWindows()

    if args.save:
        json_out = output_dir / "image_detections.json"
        json_out.write_text(json.dumps(all_records, indent=2), encoding="utf-8")
        logger.info("Saved image detection results to %s", output_dir)

    return all_records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Detect floating garbage in image(s).")
    parser.add_argument("--source", type=Path, required=True, help="Image file or folder path")
    parser.add_argument("--weights", type=Path, default=None, help="Path to .pt or .onnx weights")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold")
    parser.add_argument("--device", type=str, default="auto", help="Device (auto, cpu, 0)")
    parser.add_argument("--output-dir", type=Path, default=Path("results/inference_images"))
    parser.add_argument("--save", action="store_true", help="Save annotated images and JSON report")
    parser.add_argument("--show", action="store_true", help="Display annotated image window")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        run_image_detection(args)
        return 0
    except Exception as exc:
        logger.exception("Image detection failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
