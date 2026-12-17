"""Dashboard 2: AquaWatch Fleet & AI Monitoring Dashboard (White & Green Theme).

Extends the core YOLO11 FeedController from dashboard.py with:
- Real-time time-series history (wall-clock timestamps, object count, FPS, latency)
- Live host telemetry via psutil (CPU, RAM, disk, battery %, uptime, Pi 5 temperature)
- Live GPS & external hardware telemetry endpoint (POST /api/telemetry)
- Vessel/mission control endpoint (POST /api/control) with optional webhook forwarding

Usage:
    python inference/dashboard2.py
    python inference/dashboard2.py --source test --weights models/best.onnx --port 8051
    python inference/dashboard2.py --source 0 --weights models/best.onnx --host 0.0.0.0 --port 8051
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from collections import deque
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import psutil
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dashboard import FeedController, read_pi_temperature_c
from utils import resolve_default_weights

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


class TelemetryFeedController(FeedController):
    """FeedController enriched with real-time time-series, GPS/vessel state, and system telemetry."""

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
        control_webhook: str = "",
        gps_gpsd: str = "",
        gps_serial: str = "",
        gps_baud: int = 9600,
        auto_geo: bool = True,
    ) -> None:
        self._tele_lock = threading.Lock()
        self._time_series: deque[dict[str, Any]] = deque(maxlen=60)
        self._frames_with_litter = 0

        # Real-time vessel / GPS / external telemetry state
        # Priority: 0=none, 1=IP Approx, 2=Windows Location, 3=Browser GPS / Manual, 4=Hardware GPS
        self._lat: float | None = None
        self._lon: float | None = None
        self._gps_source: str | None = None
        self._gps_location_label: str | None = None
        self._gps_priority: int = 0
        self._track_history: deque[dict[str, float]] = deque(maxlen=200)
        self._hotspot_points: deque[dict[str, Any]] = deque(maxlen=100)
        self._ext_battery_pct: float | None = None
        self._ext_telemetry_ts: float | None = None
        self._mission_active = False
        self._last_command = "Idle"
        self._command_log: deque[dict[str, str]] = deque(maxlen=50)
        self._control_webhook = control_webhook
        self._gps_gpsd = gps_gpsd
        self._gps_serial = gps_serial
        self._gps_baud = gps_baud
        self._auto_geo = auto_geo

        super().__init__(
            project_root=project_root,
            source=source,
            weights_path=weights_path,
            imgsz=imgsz,
            conf=conf,
            iou=iou,
            device=device,
            slideshow_interval=slideshow_interval,
        )

    def start(self) -> None:
        super().start()
        if self._gps_gpsd:
            threading.Thread(target=self._gpsd_worker, daemon=True).start()
        if self._gps_serial:
            threading.Thread(target=self._nmea_serial_worker, daemon=True).start()
        if self._auto_geo:
            threading.Thread(target=self._auto_geolocate_worker, daemon=True).start()

    @staticmethod
    def _nmea_to_decimal(coord: str, direction: str) -> float | None:
        if not coord or not direction or "." not in coord:
            return None
        dot = coord.index(".")
        deg_len = dot - 2
        if deg_len <= 0:
            return None
        deg = float(coord[:deg_len])
        minutes = float(coord[deg_len:])
        val = deg + minutes / 60.0
        if direction in {"S", "W"}:
            val = -val
        return round(val, 6)

    def _set_location(
        self,
        lat: float,
        lon: float,
        source: str,
        priority: int,
        label: str | None = None,
    ) -> None:
        with self._tele_lock:
            if priority < self._gps_priority:
                return
            self._gps_priority = priority
            self._lat = lat
            self._lon = lon
            self._gps_source = source
            if label:
                self._gps_location_label = label
            elif priority >= 3:
                self._gps_location_label = f"{lat:.5f}, {lon:.5f} ({source})"
            if not self._track_history or (
                abs(self._track_history[-1]["lat"] - lat) > 1e-6
                or abs(self._track_history[-1]["lon"] - lon) > 1e-6
            ):
                self._track_history.append({"lat": lat, "lon": lon})

    def _auto_geolocate_worker(self) -> None:
        """Obtain real initial host coordinates (Windows Location API -> IP Geolocation fallback)."""
        if platform.system() == "Windows":
            try:
                cmd = (
                    "Add-Type -AssemblyName System.Device; "
                    "$w = New-Object System.Device.Location.GeoCoordinateWatcher; "
                    "$w.TryStart($false, [TimeSpan]::FromMilliseconds(4000)) | Out-Null; "
                    "Start-Sleep -Milliseconds 1000; "
                    "if ($w.Position.Location.IsUnknown -eq $false) { "
                    "Write-Output ($w.Position.Location.Latitude.ToString() + ',' + $w.Position.Location.Longitude.ToString()) }; "
                    "$w.Stop()"
                )
                out = subprocess.check_output(
                    ["powershell", "-NoProfile", "-Command", cmd],
                    text=True,
                    timeout=8,
                ).strip()
                if "," in out and "NaN" not in out:
                    lat_s, lon_s = out.split(",", 1)
                    lat, lon = float(lat_s), float(lon_s)
                    self._set_location(lat, lon, "Windows GPS", priority=2, label=f"{lat:.5f}, {lon:.5f} (Windows Location)")
                    logger.info("Acquired Windows Location: %.5f, %.5f", lat, lon)
                    return
            except Exception:
                pass

        try:
            resp = requests.get("https://ipinfo.io/json", timeout=5)
            if resp.status_code == 200:
                data = resp.json()
                loc = data.get("loc", "")
                if "," in loc:
                    lat_s, lon_s = loc.split(",", 1)
                    lat, lon = float(lat_s), float(lon_s)
                    city = data.get("city", "")
                    region = data.get("region", "")
                    country = data.get("country", "")
                    place = ", ".join(p for p in (city, region, country) if p)
                    label = f"{place} (IP Approx)" if place else "IP Approx"
                    self._set_location(lat, lon, "IP Approx", priority=1, label=label)
                    logger.info("Acquired real IP geolocation: %s (%.4f, %.4f)", place, lat, lon)
        except Exception as exc:
            logger.debug("Auto IP geolocation unavailable: %s", exc)

    def _gpsd_worker(self) -> None:
        """Stream real GNSS coordinates from a local/remote gpsd daemon (e.g. Raspberry Pi 5)."""
        host, _, port_s = self._gps_gpsd.partition(":")
        port = int(port_s) if port_s else 2947
        while not self._stop_event.is_set():
            try:
                with socket.create_connection((host, port), timeout=5) as sock:
                    sock.sendall(b'?WATCH={"enable":true,"json":true}\n')
                    buf = b""
                    while not self._stop_event.is_set():
                        chunk = sock.recv(4096)
                        if not chunk:
                            break
                        buf += chunk
                        while b"\n" in buf:
                            line, buf = buf.split(b"\n", 1)
                            try:
                                msg = json.loads(line.decode("utf-8", errors="ignore"))
                                if msg.get("class") == "TPV" and "lat" in msg and "lon" in msg:
                                    lat, lon = float(msg["lat"]), float(msg["lon"])
                                    self._set_location(lat, lon, "Hardware GPS (gpsd)", priority=4)
                                    with self._tele_lock:
                                        self._ext_telemetry_ts = time.time()
                            except Exception:
                                pass
            except Exception as exc:
                logger.warning("gpsd connection failed (%s); retrying in 5s...", exc)
                time.sleep(5)

    def _nmea_serial_worker(self) -> None:
        """Stream real NMEA-0183 sentences from a USB/UART GPS receiver (e.g. NEO-6M/8M)."""
        try:
            import serial  # type: ignore
        except ImportError:
            logger.warning("pyserial not installed; cannot read %s. Install via 'pip install pyserial'.", self._gps_serial)
            return

        while not self._stop_event.is_set():
            try:
                with serial.Serial(self._gps_serial, self._gps_baud, timeout=2) as ser:
                    logger.info("Connected to NMEA GPS serial port %s @ %d", self._gps_serial, self._gps_baud)
                    while not self._stop_event.is_set():
                        raw = ser.readline().decode("ascii", errors="ignore").strip()
                        if raw.startswith(("$GPGGA", "$GNGGA")):
                            parts = raw.split(",")
                            if len(parts) >= 6 and parts[6] != "0":
                                lat = self._nmea_to_decimal(parts[2], parts[3])
                                lon = self._nmea_to_decimal(parts[4], parts[5])
                                if lat is not None and lon is not None:
                                    self._set_location(lat, lon, "Hardware GPS (NMEA)", priority=4)
                                    with self._tele_lock:
                                        self._ext_telemetry_ts = time.time()
                        elif raw.startswith(("$GPRMC", "$GNRMC")):
                            parts = raw.split(",")
                            if len(parts) >= 7 and parts[2] == "A":
                                lat = self._nmea_to_decimal(parts[3], parts[4])
                                lon = self._nmea_to_decimal(parts[5], parts[6])
                                if lat is not None and lon is not None:
                                    self._set_location(lat, lon, "Hardware GPS (NMEA)", priority=4)
                                    with self._tele_lock:
                                        self._ext_telemetry_ts = time.time()
            except Exception as exc:
                logger.warning("NMEA serial error (%s); retrying in 5s...", exc)
                time.sleep(5)

    def on_frame_processed(
        self,
        frame_label: str,
        detections: list[dict[str, Any]],
        fps: float,
        latency_ms: float,
    ) -> None:
        now_str = datetime.now().strftime("%H:%M:%S")
        count = len(detections)
        with self._tele_lock:
            if count > 0:
                self._frames_with_litter += 1
                if self._lat is not None and self._lon is not None:
                    self._hotspot_points.append(
                        {"lat": self._lat, "lon": self._lon, "count": count, "time": now_str}
                    )
            self._time_series.append(
                {
                    "time": now_str,
                    "frame": frame_label,
                    "count": count,
                    "fps": round(fps, 2),
                    "latency_ms": round(latency_ms, 1),
                }
            )

    def update_telemetry(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Update real-time GPS or external hardware telemetry (ESP32 / Pixhawk / Browser)."""
        if "lat" in payload and "lon" in payload:
            lat = float(payload["lat"])
            lon = float(payload["lon"])
            src = str(payload.get("gps_source", "External GPS"))
            prio = 4 if "external" in src.lower() or "hardware" in src.lower() else 3
            self._set_location(lat, lon, src, priority=prio)
        with self._tele_lock:
            if "battery_pct" in payload and payload["battery_pct"] is not None:
                self._ext_battery_pct = float(payload["battery_pct"])
            self._ext_telemetry_ts = time.time()
        return {"ok": True}

    def handle_control(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Process vessel or mission control commands."""
        cmd = str(payload.get("command", "")).strip()
        if not cmd:
            return {"ok": False, "error": "Missing command"}

        now_str = datetime.now().strftime("%H:%M:%S")
        with self._tele_lock:
            if cmd == "start_mission":
                self._mission_active = True
            elif cmd in {"pause_mission", "stop", "return_home"}:
                self._mission_active = False
            self._last_command = cmd
            status_msg = "Executed locally"

            if self._control_webhook:
                try:
                    req = urllib.request.Request(
                        self._control_webhook,
                        data=json.dumps({"command": cmd, "time": now_str}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    urllib.request.urlopen(req, timeout=2)
                    status_msg = "Forwarded to webhook"
                except Exception as exc:
                    status_msg = f"Webhook error: {exc}"

            self._command_log.append(
                {"time": now_str, "command": cmd, "status": status_msg}
            )
        return {"ok": True, "command": cmd, "status": status_msg}

    def get_stats(self) -> dict[str, Any]:
        base = super().get_stats()
        vm = psutil.virtual_memory()
        batt = psutil.sensors_battery()

        with self._tele_lock:
            ext_active = (
                self._ext_telemetry_ts is not None
                and (time.time() - self._ext_telemetry_ts) < 30.0
            )
            battery_pct = (
                self._ext_battery_pct
                if self._ext_battery_pct is not None
                else (float(batt.percent) if batt is not None else None)
            )
            power_plugged = bool(batt.power_plugged) if batt is not None else True

            base.update(
                {
                    "server_time": datetime.now().strftime("%H:%M:%S"),
                    "ram_used_gb": round(vm.used / (1024**3), 2),
                    "ram_total_gb": round(vm.total / (1024**3), 2),
                    "battery_pct": battery_pct,
                    "power_plugged": power_plugged,
                    "pi_temp_c": read_pi_temperature_c(),
                    "frames_with_litter": self._frames_with_litter,
                    "time_series": list(self._time_series),
                    "lat": self._lat,
                    "lon": self._lon,
                    "gps_source": self._gps_source,
                    "gps_location_label": self._gps_location_label,
                    "gps_priority": self._gps_priority,
                    "track_history": list(self._track_history),
                    "hotspot_points": list(self._hotspot_points),
                    "mission_active": self._mission_active,
                    "last_command": self._last_command,
                    "command_log": list(self._command_log),
                    "external_telemetry_active": ext_active,
                }
            )
        return base


def make_handler(
    controller: TelemetryFeedController, html_bytes: bytes, static_dir: Path
) -> type[BaseHTTPRequestHandler]:
    """Build HTTP request handler for Dashboard 2."""

    class Dashboard2Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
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
            req_path = self.path.split("?", 1)[0]

            if req_path in {"/", "/index.html"}:
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
                return

            if req_path.startswith("/static/"):
                rel = req_path[len("/static/"):]
                target = (static_dir / rel).resolve()
                if str(target).startswith(str(static_dir.resolve())) and target.is_file():
                    ctype = "application/javascript" if target.suffix == ".js" else (
                        "text/css" if target.suffix == ".css" else "application/octet-stream"
                    )
                    data = target.read_bytes()
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", f"{ctype}; charset=utf-8")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                self._send_json({"error": "Asset not found"}, status=HTTPStatus.NOT_FOUND)
                return

            if req_path == "/api/stats":
                self._send_json(controller.get_stats())
                return

            if req_path == "/frame.jpg":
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

            if req_path == "/video_feed":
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
            if self.path == "/api/telemetry":
                self._send_json(controller.update_telemetry(payload))
                return
            if self.path == "/api/control":
                self._send_json(controller.handle_control(payload))
                return

            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

    return Dashboard2Handler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run AquaWatch Dashboard 2 (White & Green Fleet + AI Monitor)."
    )
    parser.add_argument(
        "--source",
        type=str,
        default="test",
        help="Feed source ('cam'/'0', 'demo'/'test', ESP32 IP, video, or folder)",
    )
    parser.add_argument(
        "--esp32-ip",
        type=str,
        default="",
        help="ESP32-CAM IP address or stream URL (e.g. 192.168.1.45)",
    )
    parser.add_argument("--weights", type=Path, default=None, help="Path to .pt or .onnx weights")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind host (0.0.0.0 for LAN/Pi 5)")
    parser.add_argument("--port", type=int, default=8051, help="HTTP server port (default: 8051)")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.50)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--slideshow-interval", type=float, default=1.5)
    parser.add_argument(
        "--control-webhook",
        type=str,
        default="",
        help="Optional HTTP URL to forward boat/drone control commands",
    )
    parser.add_argument(
        "--gps-gpsd",
        type=str,
        default="",
        help="Optional gpsd host:port for real GNSS receiver (e.g. 127.0.0.1:2947 on Raspberry Pi 5)",
    )
    parser.add_argument(
        "--gps-serial",
        type=str,
        default="",
        help="Optional serial NMEA GPS port (e.g. /dev/ttyUSB0 or COM3)",
    )
    parser.add_argument("--gps-baud", type=int, default=9600, help="Serial GPS baud rate (default: 9600)")
    parser.add_argument(
        "--no-auto-geo",
        action="store_true",
        help="Disable automatic Windows/IP geolocation fallback on startup",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    project_root = Path(__file__).resolve().parent.parent
    html_path = Path(__file__).resolve().parent / "dashboard2.html"
    if not html_path.exists():
        raise FileNotFoundError(f"Dashboard 2 HTML missing: {html_path}")

    weights_path = resolve_default_weights(project_root, args.weights)
    html_bytes = html_path.read_bytes()

    source_spec = f"esp32:{args.esp32_ip.strip()}" if args.esp32_ip.strip() else args.source
    static_dir = Path(__file__).resolve().parent / "static"

    controller = TelemetryFeedController(
        project_root=project_root,
        source=source_spec,
        weights_path=weights_path,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        slideshow_interval=args.slideshow_interval,
        control_webhook=args.control_webhook,
        gps_gpsd=args.gps_gpsd,
        gps_serial=args.gps_serial,
        gps_baud=args.gps_baud,
        auto_geo=not args.no_auto_geo,
    )
    controller.start()

    server = ThreadingHTTPServer(
        (args.host, args.port), make_handler(controller, html_bytes, static_dir)
    )
    display_host = "localhost" if args.host == "0.0.0.0" else args.host
    logger.info(
        "AquaWatch Dashboard 2 live at http://%s:%d (bound %s:%d)",
        display_host,
        args.port,
        args.host,
        args.port,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Shutting down Dashboard 2...")
    finally:
        server.server_close()
        controller.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
