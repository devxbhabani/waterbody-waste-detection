# Raspberry Pi 5 Setup Guide — Floating Garbage Detection (TUD-GV + YOLO11)

This guide explains how to clone this repository from GitHub onto a **Raspberry Pi 5**, set up the Python environment, download and preprocess the full **TUD-GV Floating Litter Detection Dataset**, evaluate/export edge-optimized models, and run real-time detection using a USB camera, drone video feed, or Raspberry Pi Camera Module.

---

## 1. Prerequisites & Hardware Checklist

- **Board:** Raspberry Pi 5 (4 GB or 8 GB RAM recommended; active cooler strongly recommended for sustained inference or training).
- **OS:** **Raspberry Pi OS (64-bit / `aarch64`)** — Bookworm or newer. Verify architecture before starting:
  ```bash
  uname -m
  # Expected output: aarch64
  ```
- **Storage:** At least **6 GB free space** on microSD or NVMe SSD (the dataset archives + extracted + processed + split folders require ~3.5 GB total, plus Python packages and model weights).
- **Camera (for live detection):**
  - USB Webcam / USB UVC drone receiver, **or**
  - Official Raspberry Pi Camera Module (CSI) connected to `CAM0` / `CAM1`.

---

## 2. Before Pushing to GitHub (From Your Development PC)

GitHub rejects individual files over **100 MB** (`images.zip` is ~801 MB, and extracted `dataset/` is ~2.5+ GB). **Do not commit `dataset/` or `runs/` to GitHub**—download the dataset fresh on the Raspberry Pi 5 using `scripts/download_dataset.py`.

1. Ensure you do **not** push `dataset/` or `runs/` (create a `.gitignore` if needed):
   ```gitignore
   dataset/
   runs/
   __pycache__/
   *.pyc
   .venv/
   ```
2. Keep the lightweight trained/exported weights in `models/` if you want immediate inference on Pi 5 without retraining:
   - `models/best_inference.pt` (~5.2 MB)
   - `models/best.onnx` (~10.1 MB — recommended for Pi 5 CPU inference)
   - `models/best_int8.onnx` (~2.9 MB — smallest footprint)
   - `models/classes.txt`
3. Push your code and `models/` to GitHub:
   ```bash
   git add configs/ inference/ scripts/ models/ requirements.txt README.md README_RASPBERRY_PI_5.md .gitignore
   git commit -m "Add floating garbage detection pipeline and Pi 5 setup guide"
   git push origin main
   ```

---

## 3. System Dependencies on Raspberry Pi 5

SSH into your Raspberry Pi 5 (or open a terminal on the Pi desktop) and update the system packages:

```bash
sudo apt update && sudo apt upgrade -y

sudo apt install -y \
  git \
  python3 \
  python3-pip \
  python3-venv \
  python3-dev \
  build-essential \
  libgl1 \
  libglib2.0-0 \
  libopenblas-dev \
  ffmpeg \
  v4l-utils
```

### Optional: If Using an Official CSI Raspberry Pi Camera Module
On Raspberry Pi OS Bookworm/Trixie, install `picamera2` and `libcamera-tools` (`rpicam-apps`) via `apt` so `libcamerify` works cleanly with OpenCV:

```bash
sudo apt install -y python3-picamera2 libcamera-tools
```

---

## 4. Clone the Repository & Create the Python Environment

```bash
cd ~
git clone <YOUR_GITHUB_REPO_URL>
cd floating-garbage-detection
```

*(If your repo root wraps `floating-garbage-detection/` inside a parent folder, `cd` into `floating-garbage-detection/` before running the commands below.)*

Create a virtual environment (using `--system-site-packages` is helpful if you installed `python3-picamera2` via `apt`):

```bash
python3 -m venv .venv --system-site-packages
source .venv/bin/activate

pip install --upgrade pip wheel setuptools
```

### Install Python Packages (ARM64 / Pi 5)

Install all project dependencies:

```bash
pip install -r requirements.txt
```

> **Headless Pi 5 (SSH without desktop GUI):** If `opencv-python` conflicts with `opencv-python-headless` or Qt display plugins on a Lite OS image, you can keep `opencv-python-headless` and run scripts without `--show` (use `--save` instead):
> ```bash
> pip uninstall -y opencv-python && pip install opencv-python-headless
> ```

Verify core imports on Pi 5:

```bash
python -c "import torch, ultralytics, cv2, onnxruntime; print('Torch:', torch.__version__, '| Ultralytics:', ultralytics.__version__, '| ORT:', onnxruntime.__version__)"
```

---

## 5. Download & Prepare the Complete TUD-GV Dataset on Pi 5

Verify you have sufficient free disk space first:

```bash
df -h .
```

Run Phases 1–4 in sequence from inside `floating-garbage-detection/`:

### Step 1: Download & Extract Dataset from Zenodo (`~802 MB`)
```bash
python scripts/download_dataset.py
```
This downloads `images.zip` (`801.38 MB`), `labels_txt.zip` (`0.39 MB`), and `classes.txt` from Zenodo record `13730228`, verifies MD5 checksums, and extracts them into `dataset/original/`.

*(If your network drops mid-download, re-run the exact same command—`download_dataset.py` supports HTTP `Range` resume and skips already verified files.)*

### Step 2: Inspect Dataset Structure & Integrity
```bash
python scripts/inspect_dataset.py
```
Verifies all `1,501` images (`1920x1080` RGB `.jpg`), `8,181` YOLO boxes, corruption checks, and sequence patterns (`results/dataset_inspection_report.md`).

### Step 3: Validate/Convert Annotations & Clean Dataset
```bash
python scripts/convert_annotations.py
python scripts/preprocess.py
```
Builds the separate cleaned dataset in `dataset/processed/` and generates distribution reports and sample bounding-box grids in `results/visualizations/`.

### Step 4: Create Leak-Free 70/20/10 Splits & `configs/data.yaml`
```bash
python scripts/split_dataset.py --seed 42
python scripts/augmentations.py
```
Creates sequence-disjoint `dataset/train/` (1,049 images), `dataset/val/` (303 images), and `dataset/test/` (149 images), plus `configs/data.yaml`.

---

## 6. Model Setup: Pretrained Inference vs. Training on Pi 5

### Option A (Recommended): Use Exported Weights Pushed from PC/GPU
If `models/best.onnx` or `models/best.pt` is already in your GitHub repository, you can immediately run evaluation, benchmarking, and live detection on the Pi 5 without waiting hours for CPU training.

### Option B: Train or Fine-Tune Directly on Raspberry Pi 5
Training 100 epochs of YOLO11n at `640×640` on a CPU-only ARM board takes many hours (~10–20+ min/epoch depending on cooling and RAM). If you still want to run training on the Pi 5:

1. **Ensure adequate swap (especially on 4 GB Pi 5)** so training doesn't hit an out-of-memory kill:
   ```bash
   free -h
   ```
2. **Use `workers=0` and a small batch size (`--batch 4`)** (which `scripts/train.py` auto-selects when RAM is tight, or pass explicitly):
   ```bash
   python scripts/train.py --model yolo11n.pt --epochs 100 --imgsz 640 --batch 4 --workers 0 --patience 20 --seed 42
   ```
3. To resume if interrupted or rebooted:
   ```bash
   python scripts/train.py --resume --name yolo11n_tudgv
   ```

---

## 7. Evaluate & Optimize for Raspberry Pi 5 Edge Inference

### Evaluate on the Held-Out Test Set (149 Images)
```bash
# Using PyTorch weights:
python scripts/evaluate.py --weights models/best.pt --conf 0.25 --iou 0.45

# Or using ONNX FP32 (faster on Pi 5 CPU):
python scripts/evaluate.py --weights models/best.onnx --batch 1 --conf 0.25 --iou 0.45
```
Reports, confusion matrix, PR/F1 curves, and scale-stratified error breakdown are saved to `results/evaluation/`.

### Export & Benchmark ONNX / INT8 Models on Pi 5
```bash
python scripts/export_model.py --weights models/best.pt --imgsz 640 --bench-images 30
```
Compare `models/best.pt`, `models/best_inference.pt`, `models/best.onnx` (ONNX FP32), and `models/best_int8.onnx` (dynamic INT8) directly on your Pi 5 hardware (`results/model_export_benchmark.csv`).

### Bonus Tip: NCNN Export for Fastest Pi 5 ARM64 FPS
Ultralytics also supports **NCNN**, which is heavily optimized for ARM Cortex-A76 (Raspberry Pi 5 CPU):
```bash
yolo export model=models/best.pt format=ncnn imgsz=640
```
You can then pass `--weights models/best_ncnn_model` to any inference script (`detect_image.py`, `detect_video.py`, `webcam.py`) for even higher FPS!

---

## 8. Running Real-Time Detection on Raspberry Pi 5

Use `--weights models/best.onnx` (faster CPU inference on Pi 5) and `--conf 0.50` (reduces false positives from water glare and floating twigs/leaves).

### 1. Image Detection
```bash
# Headless (saves annotated output + JSON to results/inference_images/):
python inference/detect_image.py \
  --source dataset/test/images/exp14_pic191.jpg \
  --weights models/best.onnx \
  --conf 0.50 --iou 0.45 --save

# With Pi Desktop GUI window:
python inference/detect_image.py \
  --source dataset/test/images/exp14_pic191.jpg \
  --weights models/best.onnx \
  --conf 0.50 --iou 0.45 --save --show
```

### 2. Video File Detection
```bash
python inference/detect_video.py \
  --source path/to/river_clip.mp4 \
  --weights models/best.onnx \
  --conf 0.50 --iou 0.45 --save
```
Add `--show` if running on the Raspberry Pi Desktop display.

### 3. Live Camera Detection

**USB Webcam / USB Drone Receiver:**
Check your camera device index first:
```bash
v4l2-ctl --list-devices
```
Run live detection (`q` or `ESC` to quit, `s` to save a snapshot):
```bash
python inference/webcam.py \
  --camera-id 0 \
  --width 1280 --height 720 \
  --weights models/best.onnx \
  --conf 0.50 --iou 0.45 --save
```

**Official Raspberry Pi CSI Camera Module:**
Wrap `webcam.py` with `libcamerify` so OpenCV `VideoCapture(0)` receives frames from `libcamera`:
```bash
libcamerify python inference/webcam.py \
  --camera-id 0 \
  --width 1280 --height 720 \
  --weights models/best.onnx \
  --conf 0.50 --iou 0.45 --save
```

### 4. Live White & Green Web Dashboards (Remote Browser Monitoring)
Run either **Dashboard 1** (`inference/dashboard.py` on port `8050`) or **Dashboard 2 — Fleet & AI Control Center** (`inference/dashboard2.py` on port `8051`) on the Raspberry Pi 5 and view the live feed from any laptop or phone on the same Wi-Fi/LAN at `http://<PI_IP_ADDRESS>:8051`:

```bash
# Find your Pi 5 LAN IP address:
hostname -I

# Dashboard 2 (Control Center: Live AI Feed, GPS Map, Boat Controls, System Health, Impact):
python inference/dashboard2.py --source test --weights models/best.onnx --host 0.0.0.0 --port 8051 --conf 0.50

# Dashboard 2 with live USB webcam or USB drone receiver:
python inference/dashboard2.py --source cam --weights models/best.onnx --host 0.0.0.0 --port 8051 --conf 0.50

# Dashboard 2 with ESP32-CAM IP feed (replace with your ESP32-CAM IP):
python inference/dashboard2.py --esp32-ip 192.168.1.45 --weights models/best.onnx --host 0.0.0.0 --port 8051 --conf 0.50

# Dashboard 2 with official Raspberry Pi CSI Camera:
libcamerify python inference/dashboard2.py --source 0 --weights models/best.onnx --host 0.0.0.0 --port 8051 --conf 0.50

# (Optional) Compact Dashboard 1 on port 8050:
python inference/dashboard.py --source 0 --weights models/best.onnx --host 0.0.0.0 --port 8050 --conf 0.50
```
Dashboard 2 features:
- Clean **white & green** sidebar layout with live MJPEG stream and green bounding boxes (no water quality section).
- Real-time hero cards: Vessel/Feed Status, Battery/Power level, Session Litter Detected + estimated kg, and GPS coordinates (sync via **Browser GPS** button or stream from ESP32/Pixhawk to `POST /api/telemetry`).
- Interactive **Live Location** map with zoom/pan, vessel trail, and automatic litter hotspot markers.
- **Boat & Mission Controls** (directional D-pad, Start/Pause Mission, Return Home, optional `--control-webhook` forwarding via `POST /api/control`), live **System Health** (including **Raspberry Pi 5 SoC temperature `°C`, CPU %, and RAM %**), and **Environmental Impact** ring.
- Live **Confidence** and **IoU** threshold sliders, model selector (`best.onnx`, `best_int8.onnx`, `best.pt`), and snapshot saving (`results/dashboard_snapshots/`).

---

## 9. Troubleshooting on Raspberry Pi 5

| Issue | Fix |
|---|---|
| `qt.qpa.xcb: could not connect to display` over SSH | Omit `--show` and use `--save`, or run with `DISPLAY=:0` on a connected monitor. |
| `Unable to open webcam index 0` with Pi CSI Camera | Ensure `python3-picamera2` and `libcamera-tools` are installed, test with `rpicam-hello`, and launch via `libcamerify python inference/webcam.py ...`. |
| Low FPS on Pi 5 CPU | Switch `--weights` from `models/best.pt` to `models/best.onnx` or export NCNN (`yolo export model=models/best.pt format=ncnn imgsz=640`), or reduce `--imgsz 416` for faster throughput (note: smaller `imgsz` reduces tiny-litter recall). |
| Thermal throttling during long runs | Check CPU temperature with `vcgencmd measure_temp`; attach the Pi 5 Active Cooler if temperatures exceed `80°C`. |
| False positives on water glare / leaves / twigs | Increase `--conf` to `0.50–0.65` and fine-tune on local hard-negative river/pond images before field deployment. |
