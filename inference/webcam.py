"""Real-time webcam floating garbage detection using OpenCV and YOLO11.

Controls:
    q / ESC : Quit
    s       : Save snapshot of current annotated frame

Usage:
    python inference/webcam.py
    python inference/webcam.py --camera-id 0 --conf 0.3 --iou 0.45 --save
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from datetime import datetime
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


def run_webcam(args: argparse.Namespace) -> int:
    """Run live webcam inference loop with FPS counter and optional recording."""
    project_root = Path(__file__).resolve().parent.parent
    weights_path = resolve_default_weights(project_root, args.weights)
    model = load_detector(weights_path)

    cap = cv2.VideoCapture(args.camera_id)
    if not cap.isOpened():
        raise RuntimeError(
            f"Unable to open webcam index {args.camera_id}. Check camera connection or permissions."
        )

    if args.width > 0:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    if args.height > 0:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    logger.info("Webcam opened (%dx%d). Press 'q' or ESC to quit, 's' to save snapshot.", actual_w, actual_h)

    output_dir = args.output_dir if args.output_dir.is_absolute() else (project_root / args.output_dir)
    writer = None
    if args.save:
        output_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = output_dir / f"webcam_{stamp}.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, 20.0, (actual_w, actual_h))
        logger.info("Recording webcam output to %s", out_path)

    ema_fps = 0.0
    frame_count = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                logger.warning("Failed to grab frame from webcam.")
                break
            frame_count += 1

            t0 = time.perf_counter()
            results = model.predict(
                frame,
                imgsz=args.imgsz,
                conf=args.conf,
                iou=args.iou,
                device=None if args.device == "auto" else args.device,
                verbose=False,
            )
            dt = time.perf_counter() - t0
            inst_fps = 1.0 / dt if dt > 0 else 0.0
            ema_fps = inst_fps if ema_fps == 0.0 else (0.85 * ema_fps + 0.15 * inst_fps)

            res = results[0]
            detections = extract_detections(res, res.names)
            vis = draw_detections_overlay(frame, detections, fps=ema_fps, conf_thresh=args.conf)

            if writer is not None:
                writer.write(vis)

            cv2.imshow("Floating Garbage Detection - Live Webcam (q: quit, s: snapshot)", vis)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("s"):
                output_dir.mkdir(parents=True, exist_ok=True)
                snap_path = output_dir / f"snapshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                cv2.imwrite(str(snap_path), vis)
                logger.info("Saved snapshot to %s", snap_path)

            if args.max_frames > 0 and frame_count >= args.max_frames:
                break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()

    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Live webcam floating garbage detection.")
    parser.add_argument("--camera-id", type=int, default=0, help="OpenCV camera index (default: 0)")
    parser.add_argument("--width", type=int, default=1280, help="Requested webcam width")
    parser.add_argument("--height", type=int, default=720, help="Requested webcam height")
    parser.add_argument("--weights", type=Path, default=None, help="Path to .pt or .onnx weights")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output-dir", type=Path, default=Path("results/webcam"))
    parser.add_argument("--save", action="store_true", help="Record annotated video to output-dir")
    parser.add_argument("--max-frames", type=int, default=0, help="Optional frame limit (0=unlimited)")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        return run_webcam(args)
    except Exception as exc:
        logger.exception("Webcam detection failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
