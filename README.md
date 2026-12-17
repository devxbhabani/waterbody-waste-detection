# Floating Garbage Detection on Waterbodies (TUD-GV + YOLO11)

A complete, reproducible end-to-end computer vision and MLOps pipeline for detecting floating garbage and litter on waterbodies (rivers, lakes, ponds, canals) using the **TUD-GV Floating Litter Detection Dataset** and **YOLO11n** (with optional **YOLO11s** comparison), optimized for edge and drone deployment.

---

## 1. Project Structure

```text
floating-garbage-detection/
├── dataset/
│   ├── original/          # Downloaded raw Zenodo archives + extracted images/labels_txt/classes.txt
│   ├── processed/         # Cleaned, validated dataset + metadata CSVs (kept separate from original)
│   ├── train/             # 70% sequence-disjoint training split
│   ├── val/               # 20% sequence-disjoint validation split
│   └── test/              # 10% sequence-disjoint held-out test split
├── configs/
│   └── data.yaml          # Ultralytics YOLO dataset configuration
├── scripts/
│   ├── download_dataset.py     # Zenodo download with MD5 verification & Zip-Slip safe extraction
│   ├── inspect_dataset.py      # Deep inspection (formats, boxes, corruption, SHA256/dHash duplicates)
│   ├── convert_annotations.py  # Auto-detects YOLO/COCO/VOC and writes normalized YOLO TXT labels
│   ├── preprocess.py           # Cleans data, builds class/bbox reports, renders visual grids
│   ├── split_dataset.py        # Leak-free sequence-grouped 70/20/10 splitter + data.yaml generator
│   ├── augmentations.py        # Waterbody-realistic augmentations + preview generator
│   ├── train.py                # Hardware-aware YOLO11n/YOLO11s training + loss curve exporter
│   ├── evaluate.py             # Test-set metrics, confusion matrix, PR curves, scale error analysis
│   └── export_model.py         # Stripped .pt, ONNX FP32/FP16, INT8 quantization & FPS/mAP benchmark
├── inference/
│   ├── utils.py                # Shared OpenCV detection overlay, FPS HUD, and weight resolver
│   ├── detect_image.py         # Single image / folder inference
│   ├── detect_video.py         # Video file inference with optional MP4 + JSON saving
│   ├── webcam.py               # Real-time webcam detection (press 'q' to quit, 's' for snapshot)
│   ├── dashboard.py            # Live web monitoring server (MJPEG feed + JSON telemetry API)
│   ├── dashboard.html          # White & green themed live detection dashboard UI (Dashboard 1)
│   ├── dashboard2.py           # Fleet & AI Control Center server (GPS, controls, health, impact)
│   └── dashboard2.html         # White & green sidebar Control Center UI (Dashboard 2)
├── runs/                       # Ultralytics training and validation run artifacts
├── models/                     # Saved weights (best.pt, best_inference.pt, best.onnx, best_int8.onnx)
├── results/                    # Inspection, split, evaluation, and benchmark reports + plots
├── requirements.txt
├── README.md
└── README_RASPBERRY_PI_5.md    # Raspberry Pi 5 setup, dataset download & deployment guide
```

---

## 2. Installation

Python 3.10+ (verified on Python 3.13.14) is recommended.

```bash
cd floating-garbage-detection
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

If you have an NVIDIA GPU, install the CUDA-enabled PyTorch wheel matching your CUDA driver from [pytorch.org](https://pytorch.org/get-started/locally/) before or after installing `requirements.txt`.

---

## 3. Verified TUD-GV Dataset Findings

Inspected directly from Zenodo record `13730228`:

- **Total images:** `1,501` `.jpg` images (`1920 × 1080`, 3-channel RGB, `0` corrupted/unreadable).
- **Annotation format:** `YOLO_TXT` (`1,501` `.txt` files matched 1-to-1 by stem, `0` orphan or empty files).
- **Classes (`classes.txt`):** `1` class (`0: litter`).
- **Annotated objects:** `8,181` normalized `[0, 1]` bounding boxes (`0` invalid, `0` out-of-bounds, `0` zero-area).
- **Objects per image:** min `1`, max `14`, mean `5.45`, median `5.0`.
- **Object scale distribution (scaled to 640×640):**
  - Small (`< 32² px`): `4,745` (`58.0%`)
  - Medium (`32²–96² px`): `3,388` (`41.4%`)
  - Large (`>= 96² px`): `48` (`0.6%`)
- **Sequence structure & leakage prevention:** Filenames belong to `30` distinct experiment/video sequence prefixes (`exp1`..`exp122`). Splitting is strictly grouped by `sequence_prefix` (seed `42`) with zero cross-split sequence overlap:
  - **Train:** `1,049` images (`69.89%`), `5,714` annotations (`69.84%`), `21` sequences
  - **Val:** `303` images (`20.19%`), `1,654` annotations (`20.22%`), `7` sequences
  - **Test:** `149` images (`9.93%`), `813` annotations (`9.94%`), `2` sequences (`exp14`, `exp18`)

---

## 4. Pipeline Commands (End-to-End)

Run all commands from inside `floating-garbage-detection/`:

### Phase 1: Download & Inspect Dataset
```bash
python scripts/download_dataset.py
python scripts/inspect_dataset.py
```

### Phase 2 & 3: Validate/Convert Annotations, Clean Dataset & Visualize
```bash
python scripts/convert_annotations.py
python scripts/preprocess.py
```

### Phase 4: Leak-Free 70/20/10 Split & Augmentation Preview
```bash
python scripts/split_dataset.py --seed 42
python scripts/augmentations.py
```

### Phase 5: Train YOLO11n (or YOLO11s)
`scripts/train.py` automatically detects CUDA vs CPU, chooses batch size and dataloader workers safely for available VRAM/RAM, injects waterbody-realistic photometric augmentations (`WaterbodyPhotometricTransform`), applies early stopping (`patience=20`), and archives weights/logs.

```bash
# Primary lightweight model (YOLO11n, 100 epochs, 640x640, early stopping 20)
python scripts/train.py --model yolo11n.pt --epochs 100 --imgsz 640 --patience 20 --seed 42

# Resume an interrupted run
python scripts/train.py --resume --name yolo11n_tudgv

# Optional comparison experiment with YOLO11s
python scripts/train.py --model yolo11s.pt --epochs 100 --imgsz 640 --name yolo11s_tudgv
```

### Phase 6: Evaluate on Held-Out Test Split
```bash
python scripts/evaluate.py --weights models/best.pt --conf 0.25 --iou 0.45
```
*Tip:* Once full 100-epoch training finishes, copy/let `train.py` update `models/best.pt` and re-run `scripts/evaluate.py` to generate final test metrics, confusion matrix, PR curves, and scale-stratified error analysis.

### Phase 7: Real-Time Inference (Image, Video, Webcam)
```bash
# Single image or folder of images
python inference/detect_image.py --source dataset/test/images/exp14_pic191.jpg --conf 0.50 --iou 0.45 --save --show

# Video file
python inference/detect_video.py --source path/to/waterbody_video.mp4 --conf 0.50 --iou 0.45 --save --show

# Live webcam (press 'q' or ESC to quit, 's' to save a snapshot)
python inference/webcam.py --camera-id 0 --conf 0.50 --iou 0.45 --save

# Live White & Green Web Dashboard 1 (open http://127.0.0.1:8050 in browser)
python inference/dashboard.py --source test --weights models/best.onnx --conf 0.50 --port 8050
# Or stream directly from webcam:
python inference/dashboard.py --source 0 --weights models/best.onnx --conf 0.50 --port 8050

# Live White & Green Fleet + AI Control Center — Dashboard 2 (open http://127.0.0.1:8051)
# 1) Demo feed (cycles held-out test waterbody frames):
python inference/dashboard2.py --source demo --weights models/best.onnx --conf 0.50 --port 8051
# 2) Actual live camera feed (webcam / USB camera):
python inference/dashboard2.py --source cam --weights models/best.onnx --conf 0.50 --port 8051
# 3) ESP32-CAM live IP feed (just pass the ESP32 IP; auto-probes :81/stream, /stream, /capture):
python inference/dashboard2.py --esp32-ip 192.168.1.45 --weights models/best.onnx --conf 0.50 --port 8051
# 4) Custom video file feed:
python inference/dashboard2.py --source path/to/video.mp4 --weights models/best.onnx --conf 0.50 --port 8051
```
Both dashboards require no extra web framework and provide a **white & green monitoring UI** with live MJPEG bounding-box video, confidence/IoU sliders, model switching (`best.onnx`, `best_int8.onnx`, `best.pt`), and one-click snapshots (`results/dashboard_snapshots/`).
- **Dashboard 1 (`dashboard.py`)**: Compact stream + KPI + live detection table view.
- **Dashboard 2 (`dashboard2.py`)**: Sidebar navigation (`Dashboard`, `Live AI Feed`, `Live Map`, `Analytics`, `Boat Control`, `Settings`), top 4 hero cards (Status, Real Host/External Battery, Session Litter Count, GPS Location), dual real-time Litter Count + FPS chart, interactive waterbody GPS & hotspot map, D-pad & mission controls (`POST /api/control`), live System Health, Environmental Impact gauge, and external hardware telemetry ingestion (`POST /api/telemetry`).

You can also pass `--weights models/best.onnx` to any inference script for faster CPU inference.

For deploying on a **Raspberry Pi 5**, see [README_RASPBERRY_PI_5.md](README_RASPBERRY_PI_5.md).

### Phase 8: Edge Export & Benchmarking
```bash
python scripts/export_model.py --weights models/best.pt --imgsz 640 --bench-images 30
```

---

## 5. Observed Checkpoint & Edge Export Benchmarks

> **Note:** On the CPU-only host used during development (AMD Ryzen 5 7520U, no CUDA GPU, ~1.1 GB free RAM), 100-epoch training (`batch=4`, `workers=0`) takes ~10–14 min/epoch. The metrics below were measured on the **Epoch-4 checkpoint** (`Val mAP@50 = 0.9066`, `mAP@50-95 = 0.5944`) while training resumed from Epoch 6 onward; re-run `evaluate.py` and `export_model.py` once all 100 epochs (or early stopping) complete.

### Held-Out Test Set Evaluation (Epoch-4 Checkpoint, 149 images / 813 objects)
- **Precision:** `0.9014` | **Recall:** `0.7425` | **F1-Score:** `0.8143`
- **mAP@50:** `0.7993` | **mAP@50-95:** `0.4984`
- **Scale-stratified recall (`conf=0.25`):** Small `<32²`: `0.7362` (`466/633`), Medium `32²–96²`: `0.9222` (`166/180`)
- **Key error modes observed:**
  1. Small floating fragments (`<32² px` at `640×640`) account for `92.3%` (`167/181`) of missed detections at `conf=0.25`.
  2. False positives dropped 75% from Epoch 1 (`845` -> `211` at `conf=0.25`), with remaining false alarms concentrated around floating twigs/leaves and sunlit concrete bank edges; tuning `--conf` near the F1 peak suppresses most background noise.

### Edge Export Comparison (CPU Benchmark on 30 Test Images, Full 149-Image Test Val)
| Variant | Size (MB) | Mean Latency (ms) | FPS (CPU) | Precision | Recall | mAP@50 | mAP@50-95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch (`best.pt`) | 15.30 | 289.49 | 3.45 | **0.9014** | **0.7425** | 0.7993 | 0.4984 |
| PyTorch stripped (`best_inference.pt`) | 5.22 | 278.71 | 3.59 | — | — | — | — |
| **ONNX FP32 (`best.onnx`)** | 10.11 | **122.64** | **8.15** | 0.8655 | 0.7368 | 0.7959 | 0.5056 |
| ONNX INT8 dynamic (`best_int8.onnx`) | **2.87** | 177.07 | 5.65 | 0.8608 | 0.7208 | **0.8004** | **0.5118** |

*FP16 ONNX/TensorRT export is automatically enabled when `--device 0` / CUDA is available.*

---

## 6. Research Limitations & Deployment Considerations

1. **Single-class taxonomy:** TUD-GV labels all waste under one generic class (`litter`). It does not distinguish plastic bottles, polythene bags, styrofoam, glass, or metal—multi-class waste categorization requires additional labeled data.
2. **Domain & environment gap:** TUD-GV captures controlled/semi-controlled European canal/flume viewpoints with predominantly overhead angles and clean water backgrounds. Indian rivers, lakes, ponds, and drainage canals often contain dense **water hyacinth/algae**, **turbid muddy water**, **strong sun glint/specular reflections**, **bridge shadows**, **boats**, and **floating religious/organic offerings** that are underrepresented in TUD-GV.
3. **Validation accuracy ≠ real-world reliability:** High validation or test mAP on TUD-GV sequences does not guarantee low false-positive rates on unseen regional waterbodies. Before field deployment on drones or fixed cameras, collect and fine-tune on local hard-negative frames (floating vegetation, foam, glare, shadows) and calibrate the confidence threshold on site-specific footage.
