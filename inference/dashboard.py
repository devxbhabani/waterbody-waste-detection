"""Web dashboard (White & Green theme) for live floating garbage detection feeds.

Serves an interactive MJPEG + JSON telemetry web UI using Python's built-in
HTTP server (no extra web framework required), making it lightweight for both
desktop workstations and Raspberry Pi 5 deployments.

Supports:
- Webcam input (--source 0)
- Video file input (--source path/to/video.mp4)
- Image or folder slideshow feed (--source dataset/test/images or --source test)
- Live model switching (.pt / .onnx), confidence/IoU sliders, pause/resume, snapshots

Usage:
    python inference/dashboard.py
    python inference/dashboard.py --source 0 --weights models/best.onnx --host 0.0.0.0 --port 8050
    python inference/dashboard.py --source dataset/test/images --conf 0.50
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import logging
import platform
import sys
import threading
import time
from collections import deque
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import psutil
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import extract_detections, load_detector, resolve_default_weights

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def read_pi_temperature_c() -> float | None:
    """Read Raspberry Pi SoC temperature if available via Linux thermal sysfs."""
    thermal_file = Path("/sys/class/thermal/thermal_zone0/temp")
    try:
        if thermal_file.exists():
            milli_c = float(thermal_file.read_text(encoding="utf-8").strip())
            return round(milli_c / 1000.0, 1)
    except Exception:
        pass
    return None


def draw_eco_overlay(
    frame_bgr: np.ndarray,
    detections: list[dict[str, Any]],
    fps: float,
    conf_thresh: float,
) -> np.ndarray:
    """Draw crisp green/white bounding boxes and HUD matching the dashboard theme."""
    vis = frame_bgr.copy()
    box_green = (74, 197, 34)       # Vibrant emerald green (BGR)
    label_bg = (36, 115, 21)        # Deep forest green (BGR)
    white = (255, 255, 255)

    for det in detections:
        x1, y1, x2, y2 = (int(round(v)) for v in det["bbox_xyxy"])
        txt = f"{det['class_name']} {det['confidence']:.2f}"
        cv2.rectangle(vis, (x1, y1), (x2, y2), box_green, 2)
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        ty = max(th + 6, y1 - 4)
        cv2.rectangle(vis, (x1, ty - th - 6), (x1 + tw + 8, ty + 2), label_bg, -1)
        cv2.putText(
            vis,
            txt,
            (x1 + 4, ty - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            white,
            2,
            cv2.LINE_AA,
        )

    hud = f"AquaWatch | Litter: {len(detections)} | {fps:.1f} FPS | Conf >= {conf_thresh:.2f}"
    (hw, hh), _ = cv2.getTextSize(hud, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)
    cv2.rectangle(vis, (12, 12), (24 + hw, 26 + hh), (255, 255, 255), -1)
    cv2.rectangle(vis, (12, 12), (24 + hw, 26 + hh), box_green, 2)
    cv2.putText(
        vis,
        hud,
        (18, 20 + hh),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (20, 83, 45),
        2,
        cv2.LINE_AA,
    )
    return vis


def is_ip_or_url(value: str) -> bool:
    """Return True if value looks like an IPv4 address, host:port, or HTTP/RTSP stream URL."""
    s = value.strip()
    if s.lower().startswith(("http://", "https://", "rtsp://", "esp32:")):
        return True
    host = s.split("/", 1)[0].split(":", 1)[0]
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


class ESP32CamCapture:
    """Non-blocking ESP32-CAM MJPEG / snapshot stream reader supporting bare IP input.

    Automatically probes common ESP32-CAM firmware endpoints:
      - http://<ip>:81/stream (Arduino CameraWebServer default)
      - http://<ip>/stream
      - http://<ip>/mjpeg/1
      - http://<ip>/video
      - http://<ip>/capture | /cam-hi.jpg | /jpg (JPEG polling fallback)
    """

    def __init__(self, ip_or_url: str, timeout: float = 5.0) -> None:
        self.raw_spec = ip_or_url.strip()
        if self.raw_spec.lower().startswith("esp32:"):
            self.raw_spec = self.raw_spec.split(":", 1)[1].strip()
        self.timeout = timeout
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._latest_frame: np.ndarray | None = None
        self.active_url: str = self._build_candidates()[0]
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()

    def _build_candidates(self) -> list[str]:
        s = self.raw_spec
        if s.lower().startswith(("http://", "https://")):
            # If user passed full URL with path (e.g. http://192.168.1.45:81/stream), try it first
            if "/" in s.split("://", 1)[1]:
                return [s]
            base = s.rstrip("/")
        else:
            base = f"http://{s.rstrip('/')}"

        # Strip :port when building :81 fallback if no explicit path was given
        host_port = base.split("://", 1)[1]
        if ":" in host_port:
            return [
                f"{base}/stream",
                f"{base}/mjpeg/1",
                f"{base}/video",
                f"{base}/capture",
                f"{base}/jpg",
            ]
        return [
            f"{base}:81/stream",
            f"{base}/stream",
            f"{base}/mjpeg/1",
            f"{base}/video",
            f"{base}/capture",
            f"{base}/cam-hi.jpg",
            f"{base}/jpg",
        ]

    def _stream_mjpeg(self, url: str) -> bool:
        """Read continuous MJPEG stream and decode latest JPEG frames by SOI/EOI markers."""
        with requests.get(url, stream=True, timeout=(3.0, 6.0)) as resp:
            if resp.status_code != 200:
                return False
            ctype = resp.headers.get("Content-Type", "").lower()
            if "image/jpeg" in ctype and "multipart" not in ctype:
                # Single-frame JPEG endpoint
                arr = np.frombuffer(resp.content, dtype=np.uint8)
                frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if frame is not None:
                    with self._lock:
                        self._latest_frame = frame
                    self.active_url = url
                    return True
                return False

            buf = bytearray()
            got_any = False
            for chunk in resp.iter_content(chunk_size=8192):
                if self._stop.is_set():
                    return True
                if not chunk:
                    continue
                buf.extend(chunk)
                # Keep only latest complete JPEG frame in buffer to minimize lag
                while True:
                    soi = buf.find(b"\xff\xd8")
                    if soi == -1:
                        if len(buf) > 65536:
                            del buf[:-2]
                        break
                    eoi = buf.find(b"\xff\xd9", soi + 2)
                    if eoi == -1:
                        if soi > 0:
                            del buf[:soi]
                        break
                    jpg_bytes = bytes(buf[soi : eoi + 2])
                    del buf[: eoi + 2]
                    arr = np.frombuffer(jpg_bytes, dtype=np.uint8)
                    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if frame is not None:
                        with self._lock:
                            self._latest_frame = frame
                        self.active_url = url
                        got_any = True
            return got_any

    def _poll_snapshot(self, url: str) -> bool:
        """Poll a single-image snapshot URL continuously while stream is active."""
        ok_once = False
        while not self._stop.is_set():
            resp = requests.get(url, timeout=3.0)
            if resp.status_code != 200:
                return ok_once
            arr = np.frombuffer(resp.content, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is None:
                return ok_once
            with self._lock:
                self._latest_frame = frame
            self.active_url = url
            ok_once = True
            time.sleep(0.03)
        return ok_once

    def _reader_loop(self) -> None:
        candidates = self._build_candidates()
        while not self._stop.is_set():
            connected = False
            for url in candidates:
                if self._stop.is_set():
                    break
                try:
                    logger.info("Connecting to ESP32-CAM endpoint: %s", url)
                    if url.endswith(("/capture", "/cam-hi.jpg", "/jpg")):
                        connected = self._poll_snapshot(url)
                    else:
                        connected = self._stream_mjpeg(url)
                    if connected:
                        break
                except Exception as exc:
                    logger.debug("ESP32-CAM probe failed for %s: %s", url, exc)
            if not connected:
                logger.warning("Waiting for ESP32-CAM at %s; retrying in 2s...", self.raw_spec)
                time.sleep(2.0)

    def read(self) -> tuple[bool, np.ndarray | None]:
        with self._lock:
            if self._latest_frame is None:
                return False, None
            return True, self._latest_frame.copy()

    def isOpened(self) -> bool:
        return not self._stop.is_set()

    def release(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)


class FeedController:
    """Thread-safe inference loop and state manager for the dashboard."""

    def __init__(
        self,
        project_root: Path,
        source: str,
        weights_path: Path,
        imgsz: int = 640,
        conf: float = 0.50,
        iou: float = 0.45,
        device: str = "auto",
        slideshow_interval: float = 1.5,
    ) -> None:
        self.project_root = project_root
        self.imgsz = imgsz
        self.conf = conf
        self.iou = iou
        self.device = device
        self.slideshow_interval = slideshow_interval

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._paused = False

        self.weights_path = weights_path
        self.model = load_detector(weights_path)

        self.source_spec = source
        self._source_mode = "folder"
        self._cap: cv2.VideoCapture | None = None
        self._image_list: list[Path] = []
        self._image_idx = 0
        self._last_slide_time = 0.0
        self._current_raw_frame: np.ndarray | None = None
        self._current_frame_label = "--"

        self._latest_jpeg: bytes | None = None
        self._frame_seq: int = 0
        self._latest_annotated: np.ndarray | None = None
        self._detections: list[dict[str, Any]] = []
        self._fps = 0.0
        self._latency_ms = 0.0
        self._frames_processed = 0
        self._total_detections = 0
        self._peak_count = 0
        self._count_history: deque[int] = deque(maxlen=60)

        self._open_source(source)
        self._thread = threading.Thread(target=self._run_loop, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=3.0)
        with self._lock:
            if self._cap is not None:
                self._cap.release()
                self._cap = None

    def _resolve_source_path(self, source: str) -> tuple[str, Path | int | str]:
        s = source.strip()
        if s.lower() in {"test", "demo"}:
            return "folder", self.project_root / "dataset" / "test" / "images"
        if s.lower() in {"cam", "webcam", "camera"}:
            return "camera", 0
        if s.isdigit():
            return "camera", int(s)
        if s.lower().startswith("webcam:"):
            return "camera", int(s.split(":", 1)[1])
        if is_ip_or_url(s):
            if s.lower().startswith("rtsp://"):
                return "video", s
            return "esp32", s
        p = Path(s)
        if not p.is_absolute():
            p = self.project_root / p
        if not p.exists():
            raise FileNotFoundError(f"Feed source not found: {p}")
        if p.is_dir():
            return "folder", p
        if p.suffix.lower() in IMAGE_EXTS:
            return "image", p
        return "video", p

    def _open_source(self, source: str) -> None:
        mode, target = self._resolve_source_path(source)
        if self._cap is not None:
            self._cap.release()
            self._cap = None

        self._source_mode = mode
        self.source_spec = source
        self._image_list = []
        self._image_idx = 0
        self._last_slide_time = 0.0

        if mode == "camera":
            idx = int(target)
            if platform.system() == "Windows":
                cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
                if not cap.isOpened():
                    cap.release()
                    cap = cv2.VideoCapture(idx)
            else:
                cap = cv2.VideoCapture(idx)
            if not cap.isOpened():
                raise RuntimeError(f"Cannot open camera index {target}")
            self._cap = cap
            self._current_frame_label = f"Camera {target}"
        elif mode == "esp32":
            self._cap = ESP32CamCapture(str(target))
            self._current_frame_label = f"ESP32-CAM ({target})"
        elif mode == "video":
            cap = cv2.VideoCapture(str(target))
            if not cap.isOpened():
                raise RuntimeError(f"Cannot open video file {target}")
            self._cap = cap
            self._current_frame_label = Path(target).name
        elif mode == "image":
            self._image_list = [Path(target)]
            self._current_frame_label = Path(target).name
        elif mode == "folder":
            imgs = sorted(
                p
                for p in Path(target).iterdir()
                if p.is_file() and p.suffix.lower() in IMAGE_EXTS
            )
            if not imgs:
                raise FileNotFoundError(f"No images found in folder {target}")
            self._image_list = imgs
            self._current_frame_label = imgs[0].name

        logger.info("Feed source opened: mode=%s, source=%s", mode, source)

    def _grab_next_frame(self) -> tuple[np.ndarray | None, str]:
        if self._source_mode in {"camera", "video", "esp32"} and self._cap is not None:
            ret, frame = self._cap.read()
            if not ret and self._source_mode == "video":
                # Loop video cleanly
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, frame = self._cap.read()
            if not ret:
                return None, self._current_frame_label
            if self._source_mode == "camera":
                label = f"Cam Frame #{self._frames_processed + 1}"
            elif self._source_mode == "esp32":
                label = f"ESP32 #{self._frames_processed + 1}"
            else:
                label = f"{Path(self.source_spec).name} #{int(self._cap.get(cv2.CAP_PROP_POS_FRAMES))}"
            return frame, label

        if self._source_mode in {"image", "folder"} and self._image_list:
            now = time.monotonic()
            if self._current_raw_frame is None or (
                self._source_mode == "folder"
                and (now - self._last_slide_time) >= self.slideshow_interval
            ):
                img_path = self._image_list[self._image_idx % len(self._image_list)]
                self._image_idx += 1
                self._last_slide_time = now
                frame = cv2.imread(str(img_path))
                if frame is not None:
                    self._current_raw_frame = frame
                    self._current_frame_label = img_path.name
            return (
                self._current_raw_frame.copy() if self._current_raw_frame is not None else None,
                self._current_frame_label,
            )

        return None, "--"

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            with self._lock:
                paused = self._paused
                conf = self.conf
                iou = self.iou
                model = self.model

            if paused:
                time.sleep(0.1)
                continue

            frame, label = self._grab_next_frame()
            if frame is None:
                time.sleep(0.05)
                continue

            t0 = time.perf_counter()
            results = model.predict(
                frame,
                imgsz=self.imgsz,
                conf=conf,
                iou=iou,
                device=None if self.device == "auto" else self.device,
                verbose=False,
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            inst_fps = 1000.0 / dt_ms if dt_ms > 0 else 0.0

            res = results[0]
            detections = extract_detections(res, res.names)

            with self._lock:
                self._fps = inst_fps if self._fps == 0.0 else (0.8 * self._fps + 0.2 * inst_fps)
                self._latency_ms = dt_ms
                self._frames_processed += 1
                self._total_detections += len(detections)
                self._peak_count = max(self._peak_count, len(detections))
                self._detections = detections
                self._current_frame_label = label
                self._count_history.append(len(detections))
                vis = draw_eco_overlay(frame, detections, fps=self._fps, conf_thresh=conf)
                self._latest_annotated = vis

                ok, jpg = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                if ok:
                    self._latest_jpeg = jpg.tobytes()
                    self._frame_seq += 1
                fps_snap = self._fps

            self.on_frame_processed(label, detections, fps_snap, dt_ms)

            # Light pacing for static image slideshow mode so CPU stays cool
            if self._source_mode in {"image", "folder"}:
                time.sleep(0.12)

    def on_frame_processed(
        self,
        frame_label: str,
        detections: list[dict[str, Any]],
        fps: float,
        latency_ms: float,
    ) -> None:
        """Hook for subclasses to record per-frame real-time telemetry."""
        return

    def get_latest_jpeg(self) -> bytes | None:
        with self._lock:
            return self._latest_jpeg

    def get_latest_jpeg_with_seq(self) -> tuple[bytes | None, int]:
        with self._lock:
            return self._latest_jpeg, self._frame_seq

    def get_stats(self) -> dict[str, Any]:
        models_dir = self.project_root / "models"
        available_models = sorted(
            p.name
            for p in models_dir.iterdir()
            if p.is_file() and p.suffix.lower() in {".pt", ".onnx"}
        ) if models_dir.exists() else [self.weights_path.name]

        with self._lock:
            return {
                "paused": self._paused,
                "conf": self.conf,
                "iou": self.iou,
                "device": self.device,
                "active_model_name": self.weights_path.name,
                "available_models": available_models,
                "source_display": f"{self._source_mode}: {self.source_spec}",
                "frame_label": self._current_frame_label,
                "current_count": len(self._detections),
                "peak_count": self._peak_count,
                "total_detections": self._total_detections,
                "frames_processed": self._frames_processed,
                "fps": round(self._fps, 2),
                "latency_ms": round(self._latency_ms, 2),
                "detections": self._detections,
                "count_history": list(self._count_history),
                "cpu_pct": round(psutil.cpu_percent(interval=None), 1),
                "ram_pct": round(psutil.virtual_memory().percent, 1),
                "pi_temp_c": read_pi_temperature_c(),
            }

    def update_config(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if "conf" in payload:
                self.conf = float(max(0.01, min(0.99, payload["conf"])))
            if "iou" in payload:
                self.iou = float(max(0.05, min(0.95, payload["iou"])))
            if "paused" in payload:
                self._paused = bool(payload["paused"])

        if "weights" in payload and payload["weights"]:
            candidate = self.project_root / "models" / str(payload["weights"])
            if not candidate.exists():
                candidate = Path(str(payload["weights"]))
            if not candidate.exists():
                return {"ok": False, "error": f"Model not found: {payload['weights']}"}
            new_model = load_detector(candidate)
            with self._lock:
                self.model = new_model
                self.weights_path = candidate

        if "source" in payload and payload["source"] is not None:
            try:
                with self._lock:
                    self._current_raw_frame = None
                    self._open_source(str(payload["source"]))
            except Exception as exc:
                return {"ok": False, "error": str(exc)}

        return {"ok": True}

    def save_snapshot(self) -> dict[str, Any]:
        snap_dir = self.project_root / "results" / "dashboard_snapshots"
        snap_dir.mkdir(parents=True, exist_ok=True)
        with self._lock:
            frame = self._latest_annotated.copy() if self._latest_annotated is not None else None
        if frame is None:
            return {"ok": False, "error": "No frame available yet"}
        filename = f"snapshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
        out_path = snap_dir / filename
        cv2.imwrite(str(out_path), frame)
        return {"ok": True, "filename": filename, "path": str(out_path)}


def make_handler(controller: FeedController, html_bytes: bytes) -> type[BaseHTTPRequestHandler]:
    """Bind FeedController and HTML template into an HTTP request handler class."""

    class DashboardHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            # Suppress noisy per-poll HTTP access logs
            return

        def _send_json(self, data: dict[str, Any], status: int = HTTPStatus.OK) -> None:
            body = json.dumps(data).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path in {"/", "/index.html"}:
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
                return

            if self.path == "/api/stats":
                self._send_json(controller.get_stats())
                return

            if self.path.startswith("/frame.jpg"):
                jpg = controller.get_latest_jpeg()
                if jpg is None:
                    self.send_response(HTTPStatus.SERVICE_UNAVAILABLE)
                    self.end_headers()
                    return
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpg)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(jpg)
                self.wfile.flush()
                return

            if self.path.startswith("/video_feed"):
                self.send_response(HTTPStatus.OK)
                self.send_header(
                    "Content-Type", "multipart/x-mixed-replace; boundary=frame"
                )
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                last_seq = -1
                try:
                    while True:
                        jpg, seq = controller.get_latest_jpeg_with_seq()
                        if jpg is not None and seq != last_seq:
                            last_seq = seq
                            self.wfile.write(b"--frame\r\n")
                            self.wfile.write(b"Content-Type: image/jpeg\r\n")
                            self.wfile.write(f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii"))
                            self.wfile.write(jpg)
                            self.wfile.write(b"\r\n")
                            self.wfile.flush()
                        time.sleep(0.03)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    return

            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                payload = json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError:
                self._send_json({"ok": False, "error": "Invalid JSON"}, status=HTTPStatus.BAD_REQUEST)
                return

            if self.path == "/api/config":
                self._send_json(controller.update_config(payload))
                return

            if self.path == "/api/snapshot":
                self._send_json(controller.save_snapshot())
                return

            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

    return DashboardHandler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run AquaWatch White & Green Floating Garbage Detection Dashboard."
    )
    parser.add_argument(
        "--source",
        type=str,
        default="test",
        help="Feed source: '0' (webcam), video.mp4 path, image folder, or 'test' (default: test)",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=None,
        help="Path to .pt or .onnx model weights (default: auto-resolve models/best.pt or best.onnx)",
    )
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind host (use 0.0.0.0 for LAN/Pi 5)")
    parser.add_argument("--port", type=int, default=8050, help="HTTP server port (default: 8050)")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.50)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument(
        "--slideshow-interval",
        type=float,
        default=1.5,
        help="Seconds between images when source is a folder (default: 1.5)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    project_root = Path(__file__).resolve().parent.parent
    html_path = Path(__file__).resolve().parent / "dashboard.html"
    if not html_path.exists():
        raise FileNotFoundError(f"Dashboard template missing: {html_path}")

    weights_path = resolve_default_weights(project_root, args.weights)
    html_bytes = html_path.read_bytes()

    controller = FeedController(
        project_root=project_root,
        source=args.source,
        weights_path=weights_path,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        slideshow_interval=args.slideshow_interval,
    )
    controller.start()

    server = ThreadingHTTPServer((args.host, args.port), make_handler(controller, html_bytes))
    display_host = "localhost" if args.host == "0.0.0.0" else args.host
    logger.info("AquaWatch Dashboard live at http://%s:%d (bound %s:%d)", display_host, args.port, args.host, args.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Shutting down dashboard...")
    finally:
        server.server_close()
        controller.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
