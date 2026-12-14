"""Train YOLO11n (or YOLO11s) on the cleaned & split TUD-GV Floating Litter dataset.

Features:
- Automatic GPU/CPU detection and RAM/VRAM-aware batch size and worker selection
- Transfer learning from pretrained YOLO11 weights (yolo11n.pt or yolo11s.pt)
- Waterbody-realistic augmentations (Ultralytics config + on-the-fly photometric transform)
- Early stopping (patience=20), fixed random seed (42), and checkpoint/log saving
- Generates training & validation loss curves from results.csv upon completion

Usage:
    python scripts/train.py
    python scripts/train.py --model yolo11s.pt --epochs 100 --name yolo11s_tudgv
    python scripts/train.py --resume
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import shutil
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import psutil
import torch
import yaml
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent))
from augmentations import WATERBODY_YOLO_AUG_HYP, WaterbodyPhotometricTransform

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def select_hardware_profile(
    requested_batch: int = -1,
    requested_workers: int = -1,
    requested_device: str = "auto",
) -> dict[str, Any]:
    """Automatically select device, batch size, and dataloader workers from hardware."""
    cpu_count = os.cpu_count() or 4
    vm = psutil.virtual_memory()
    avail_ram_gb = vm.available / (1024**3)
    total_ram_gb = vm.total / (1024**3)

    cuda_available = torch.cuda.is_available()
    use_cuda = cuda_available and requested_device.lower() != "cpu"

    if use_cuda:
        device: str | int = 0 if requested_device == "auto" else requested_device
        props = torch.cuda.get_device_properties(0)
        vram_gb = props.total_memory / (1024**3)
        gpu_name = props.name

        if requested_batch > 0:
            batch = requested_batch
        elif vram_gb >= 12.0:
            batch = 32
        elif vram_gb >= 6.0:
            batch = 16
        else:
            batch = 8

        workers = requested_workers if requested_workers >= 0 else min(4, max(1, cpu_count // 2))
        amp = True
    else:
        device = "cpu"
        vram_gb = 0.0
        gpu_name = "None (CPU)"

        if requested_batch > 0:
            batch = requested_batch
        elif avail_ram_gb >= 4.0:
            batch = 8
        else:
            batch = 4

        # On Windows CPU with limited available RAM, workers=0 avoids multiprocessing spawn memory spikes
        if requested_workers >= 0:
            workers = requested_workers
        elif platform.system() == "Windows" and avail_ram_gb < 4.0:
            workers = 0
        else:
            workers = min(2, max(0, cpu_count // 4))
        amp = False

    return {
        "device": device,
        "cuda_available": cuda_available,
        "gpu_name": gpu_name,
        "vram_gb": round(vram_gb, 2),
        "cpu_count": cpu_count,
        "total_ram_gb": round(total_ram_gb, 2),
        "available_ram_gb": round(avail_ram_gb, 2),
        "batch": batch,
        "workers": workers,
        "amp": amp,
    }


def attach_waterbody_transform(model: YOLO, seed: int = 42) -> None:
    """Register on_train_start callback to inject WaterbodyPhotometricTransform."""
    wb_transform = WaterbodyPhotometricTransform(
        p_contrast=0.35, p_blur=0.20, p_noise=0.20, seed=seed
    )

    def _on_train_start(trainer: Any) -> None:
        dataset = getattr(getattr(trainer, "train_loader", None), "dataset", None)
        transforms = getattr(dataset, "transforms", None)
        if transforms is None or not hasattr(transforms, "tolist"):
            logger.warning("Could not attach WaterbodyPhotometricTransform: unexpected dataset transforms.")
            return
        t_list = transforms.tolist()
        # Insert right before Format (last transform) so img is still HWC uint8 numpy array
        insert_idx = max(0, len(t_list) - 1)
        transforms.insert(insert_idx, wb_transform)
        logger.info(
            "Attached WaterbodyPhotometricTransform into training pipeline at index %d",
            insert_idx,
        )

    model.add_callback("on_train_start", _on_train_start)


def plot_training_curves(results_csv: Path, output_path: Path) -> None:
    """Plot training/validation losses and mAP metrics from Ultralytics results.csv."""
    if not results_csv.exists():
        logger.warning("results.csv not found at %s; skipping loss plot.", results_csv)
        return

    df = pd.read_csv(results_csv)
    df.columns = [c.strip() for c in df.columns]
    if "epoch" not in df.columns:
        return

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("YOLO Training & Validation Curves (TUD-GV Floating Litter)", fontsize=14, fontweight="bold")

    # Box loss
    axes[0, 0].plot(df["epoch"], df["train/box_loss"], label="Train Box Loss", linewidth=2)
    axes[0, 0].plot(df["epoch"], df["val/box_loss"], label="Val Box Loss", linewidth=2)
    axes[0, 0].set_title("Box Regression Loss")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Loss")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend()

    # Cls + DFL loss
    axes[0, 1].plot(df["epoch"], df["train/cls_loss"], label="Train Cls Loss", linewidth=2)
    axes[0, 1].plot(df["epoch"], df["val/cls_loss"], label="Val Cls Loss", linewidth=2)
    axes[0, 1].plot(df["epoch"], df["train/dfl_loss"], label="Train DFL Loss", linestyle="--", alpha=0.8)
    axes[0, 1].plot(df["epoch"], df["val/dfl_loss"], label="Val DFL Loss", linestyle="--", alpha=0.8)
    axes[0, 1].set_title("Classification & DFL Loss")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Loss")
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend()

    # Precision & Recall
    axes[1, 0].plot(df["epoch"], df["metrics/precision(B)"], label="Precision", linewidth=2)
    axes[1, 0].plot(df["epoch"], df["metrics/recall(B)"], label="Recall", linewidth=2)
    axes[1, 0].set_title("Validation Precision & Recall")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("Score")
    axes[1, 0].set_ylim(0, 1.05)
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend()

    # mAP@50 & mAP@50-95
    axes[1, 1].plot(df["epoch"], df["metrics/mAP50(B)"], label="mAP@50", linewidth=2)
    axes[1, 1].plot(df["epoch"], df["metrics/mAP50-95(B)"], label="mAP@50-95", linewidth=2)
    axes[1, 1].set_title("Validation mAP Curves")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("mAP")
    axes[1, 1].set_ylim(0, 1.05)
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend()

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    logger.info("Saved training loss & metric curves to %s", output_path)


def export_training_artifacts(
    save_dir: Path,
    models_dir: Path,
    results_dir: Path,
    data_yaml: Path,
    hw_profile: dict[str, Any],
    train_kwargs: dict[str, Any],
) -> dict[str, Any]:
    """Copy best/last weights, logs, config, and class names to models/ and results/."""
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    weights_dir = save_dir / "weights"
    best_src = weights_dir / "best.pt"
    last_src = weights_dir / "last.pt"

    artifacts: dict[str, Any] = {"run_dir": str(save_dir)}
    if best_src.exists():
        best_dst = models_dir / "best.pt"
        shutil.copy2(best_src, best_dst)
        artifacts["best_model"] = str(best_dst)
    if last_src.exists():
        last_dst = models_dir / "last.pt"
        shutil.copy2(last_src, last_dst)
        artifacts["last_model"] = str(last_dst)

    results_csv = save_dir / "results.csv"
    if results_csv.exists():
        shutil.copy2(results_csv, results_dir / "training_logs.csv")
        plot_training_curves(
            results_csv, results_dir / "visualizations" / "training_and_validation_losses.png"
        )
        artifacts["training_logs_csv"] = str(results_dir / "training_logs.csv")

    args_yaml = save_dir / "args.yaml"
    if args_yaml.exists():
        shutil.copy2(args_yaml, results_dir / "training_args.yaml")

    # Save class names
    data_cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    names = data_cfg.get("names", {})
    if isinstance(names, dict):
        ordered_names = [names[k] for k in sorted(names.keys())]
    else:
        ordered_names = list(names)
    (models_dir / "classes.txt").write_text("\n".join(ordered_names) + "\n", encoding="utf-8")
    (results_dir / "class_names.json").write_text(
        json.dumps(ordered_names, indent=2), encoding="utf-8"
    )

    config_summary = {
        "hardware_profile": hw_profile,
        "training_arguments": {k: str(v) if isinstance(v, Path) else v for k, v in train_kwargs.items()},
        "artifacts": artifacts,
    }
    (results_dir / "training_config.json").write_text(
        json.dumps(config_summary, indent=2), encoding="utf-8"
    )
    return config_summary


def train_model(args: argparse.Namespace) -> dict[str, Any]:
    """Run YOLO training and archive weights, configs, and logs."""
    project_root = Path(__file__).resolve().parent.parent
    data_yaml = args.data if args.data.is_absolute() else (project_root / args.data)
    if not data_yaml.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {data_yaml}")

    runs_project = args.project if args.project.is_absolute() else (project_root / args.project)
    models_dir = project_root / "models"
    results_dir = project_root / "results"
    models_dir.mkdir(parents=True, exist_ok=True)

    hw_profile = select_hardware_profile(
        requested_batch=args.batch,
        requested_workers=args.workers,
        requested_device=args.device,
    )
    logger.info("Hardware profile: %s", json.dumps(hw_profile))

    if args.resume:
        ckpt_path = runs_project / args.name / "weights" / "last.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Cannot resume: checkpoint not found at {ckpt_path}")
        logger.info("Resuming training from %s", ckpt_path)
        model = YOLO(str(ckpt_path))
        attach_waterbody_transform(model, seed=args.seed)
        results = model.train(resume=True)
        save_dir = Path(results.save_dir)
        train_kwargs = {"resume": True, "checkpoint": str(ckpt_path)}
    else:
        # Resolve pretrained weight path cleanly inside models/ if local file doesn't exist
        model_spec = args.model
        local_model_path = models_dir / Path(model_spec).name
        if Path(model_spec).exists():
            model_source = str(Path(model_spec))
        elif local_model_path.exists():
            model_source = str(local_model_path)
        else:
            model_source = model_spec

        logger.info("Loading pretrained model: %s", model_source)
        model = YOLO(model_source)
        attach_waterbody_transform(model, seed=args.seed)

        train_kwargs = {
            "data": str(data_yaml),
            "epochs": args.epochs,
            "imgsz": args.imgsz,
            "batch": hw_profile["batch"],
            "workers": hw_profile["workers"],
            "device": hw_profile["device"],
            "amp": hw_profile["amp"],
            "optimizer": args.optimizer,
            "lr0": args.lr0,
            "lrf": args.lrf,
            "patience": args.patience,
            "seed": args.seed,
            "deterministic": True,
            "project": str(runs_project),
            "name": args.name,
            "exist_ok": args.exist_ok,
            "save": True,
            "save_period": args.save_period,
            "plots": True,
            "val": True,
            "cache": False,
            **WATERBODY_YOLO_AUG_HYP,
        }

        logger.info("Starting training for %d epochs (imgsz=%d, batch=%s)...", args.epochs, args.imgsz, hw_profile["batch"])
        results = model.train(**train_kwargs)
        save_dir = Path(results.save_dir)

    summary = export_training_artifacts(
        save_dir=save_dir,
        models_dir=models_dir,
        results_dir=results_dir,
        data_yaml=data_yaml,
        hw_profile=hw_profile,
        train_kwargs=train_kwargs,
    )
    logger.info("Training completed. Best weights saved to %s", summary["artifacts"].get("best_model"))
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train YOLO11n / YOLO11s on TUD-GV floating litter dataset."
    )
    parser.add_argument("--model", type=str, default="yolo11n.pt", help="yolo11n.pt (primary) or yolo11s.pt")
    parser.add_argument("--data", type=Path, default=Path("configs/data.yaml"), help="Path to data.yaml")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs (default: 100)")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size (default: 640)")
    parser.add_argument("--batch", type=int, default=-1, help="Batch size (-1 for auto)")
    parser.add_argument("--workers", type=int, default=-1, help="Dataloader workers (-1 for auto)")
    parser.add_argument("--device", type=str, default="auto", help="Device: auto, cpu, or 0")
    parser.add_argument("--optimizer", type=str, default="AdamW", help="Ultralytics optimizer (e.g., AdamW, SGD, auto)")
    parser.add_argument("--lr0", type=float, default=0.002, help="Initial learning rate")
    parser.add_argument("--lrf", type=float, default=0.01, help="Final OneCycleLR learning rate factor")
    parser.add_argument("--patience", type=int, default=20, help="Early stopping patience (epochs)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--project", type=Path, default=Path("runs/detect"), help="Runs output directory")
    parser.add_argument("--name", type=str, default="yolo11n_tudgv", help="Run name")
    parser.add_argument("--save-period", type=int, default=10, help="Save intermediate checkpoint every N epochs")
    parser.add_argument("--exist-ok", action="store_true", help="Overwrite existing run directory")
    parser.add_argument("--resume", action="store_true", help="Resume from runs/detect/<name>/weights/last.pt")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        summary = train_model(args)
        print(json.dumps(summary, indent=2))
        return 0
    except Exception as exc:
        logger.exception("Training failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
