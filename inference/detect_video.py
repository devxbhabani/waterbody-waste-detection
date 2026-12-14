"""Run real-time floating garbage detection on a video file using OpenCV and YOLO.

Usage:
    python inference/detect_video.py --source path/to/river.mp4 --save
    python inference/detect_video.py --source path/to/river.mp4 --conf 0.3 --iou 0.45 --show --save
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


def run_video_detection(args: argparse.Namespace) -> dict:
    """Process a video frame-by-frame with live boxes, labels, confidence, and FPS."""
    project_root = Path(__file__).resolve().parent.parent
    weights_path = resolve_default_weights(project_root, args.weights)
    model = load_detector(weights_path)

    source_path = args.source if args.source.is_absolute() else (project_root / args.source)
    if not source_path.exists():
        raise FileNotFoundError(f"Video file not found: {source_path}")

    cap = cv2.VideoCapture(str(source_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {source_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    output_dir = args.output_dir if args.output_dir.is_absolute() else (project_root / args.output_dir)
    writer = None
    out_video_path = None
    if args.save:
        output_dir.mkdir(parents=True, exist_ok=True)
        out_video_path = output_dir / f"det_{source_path.stem}.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_video_path), fourcc, src_fps, (width, height))

    frame_idx = 0
    total_detections = 0
    ema_fps = 0.0
    frame_logs: list[dict] = []

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1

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
            total_detections += len(detections)

            vis = draw_detections_overlay(frame, detections, fps=ema_fps, conf_thresh=args.conf)

            if writer is not None:
                writer.write(vis)

            if args.save:
                frame_logs.append(
                    {
                        "frame": frame_idx,
                        "fps": round(inst_fps, 2),
                        "num_detections": len(detections),
                        "detections": detections,
                    }
                )

            if args.show:
                cv2.imshow("Floating Garbage Detection - Video (press q to quit)", vis)
                if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                    logger.info("Playback interrupted by user.")
                    break

            if args.max_frames > 0 and frame_idx >= args.max_frames:
                break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()

    summary = {
        "source_video": str(source_path),
        "frames_processed": frame_idx,
        "total_source_frames": total_frames,
        "total_detections": total_detections,
        "avg_fps": round(ema_fps, 2),
        "saved_video": str(out_video_path) if out_video_path else None,
    }
    if args.save:
        (output_dir / f"det_{source_path.stem}_summary.json").write_text(
            json.dumps({**summary, "frames": frame_logs}, indent=2), encoding="utf-8"
        )
        logger.info("Saved annotated video to %s", out_video_path)

    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Detect floating garbage in a video file.")
    parser.add_argument("--source", type=Path, required=True, help="Input video file path")
    parser.add_argument("--weights", type=Path, default=None, help="Path to .pt or .onnx weights")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output-dir", type=Path, default=Path("results/inference_videos"))
    parser.add_argument("--save", action="store_true", help="Save annotated video and JSON log")
    parser.add_argument("--show", action="store_true", help="Display live video window")
    parser.add_argument("--max-frames", type=int, default=0, help="Optional cap on processed frames (0=all)")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        summary = run_video_detection(args)
        print(json.dumps(summary, indent=2))
        return 0
    except Exception as exc:
        logger.exception("Video detection failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
