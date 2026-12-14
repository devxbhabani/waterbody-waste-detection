"""Preprocess TUD-GV dataset: clean images/labels, remove corrupted/exact duplicates,
analyze bounding-box & class distributions, and render annotated sample visualizations.

Saves the cleaned dataset separately into dataset/processed/ without modifying dataset/original/.

Usage:
    python scripts/preprocess.py
    python scripts/preprocess.py --original-dir dataset/original --processed-dir dataset/processed
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from tqdm import tqdm

# Allow running either from project root or scripts/
sys.path.insert(0, str(Path(__file__).resolve().parent))
from convert_annotations import run_conversion

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def compute_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA256 digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def compute_dhash(pil_img: Image.Image, hash_size: int = 8) -> int:
    """Compute 64-bit difference hash (dHash) for near-duplicate/sequence grouping."""
    gray = pil_img.convert("L").resize(
        (hash_size + 1, hash_size), Image.Resampling.LANCZOS
    )
    pixels = np.asarray(gray, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    bits = 0
    for val in diff.flatten():
        bits = (bits << 1) | int(bool(val))
    return bits


def extract_sequence_prefix(stem: str) -> str:
    """Extract video/experiment sequence prefix from filenames like 'exp14_pic130' or 'exp11_102'."""
    return re.sub(r"([_-]?(?:pic|frame)?\d+)$", "", stem, flags=re.IGNORECASE)


def draw_yolo_boxes(
    img_bgr: np.ndarray, label_lines: list[str], class_names: list[str]
) -> np.ndarray:
    """Draw YOLO bounding boxes and class labels onto an OpenCV BGR image."""
    annotated = img_bgr.copy()
    h_img, w_img = annotated.shape[:2]

    palette = [
        (0, 215, 255),   # Bright amber/gold for litter
        (50, 205, 50),
        (255, 105, 180),
        (255, 165, 0),
    ]

    for line in label_lines:
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cls_id = int(parts[0])
        xc, yc, bw, bh = (float(x) for x in parts[1:])

        x1 = max(0, int((xc - bw / 2.0) * w_img))
        y1 = max(0, int((yc - bh / 2.0) * h_img))
        x2 = min(w_img - 1, int((xc + bw / 2.0) * w_img))
        y2 = min(h_img - 1, int((yc + bh / 2.0) * h_img))

        color = palette[cls_id % len(palette)]
        label = class_names[cls_id] if 0 <= cls_id < len(class_names) else f"class_{cls_id}"

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        text_y = max(th + 6, y1 - 4)
        cv2.rectangle(annotated, (x1, text_y - th - 6), (x1 + tw + 8, text_y + 2), color, -1)
        cv2.putText(
            annotated,
            label,
            (x1 + 4, text_y - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )

    return annotated


def generate_visualizations(
    df_boxes: pd.DataFrame,
    df_images: pd.DataFrame,
    class_names: list[str],
    processed_images_dir: Path,
    processed_labels_dir: Path,
    results_dir: Path,
    num_samples: int = 12,
) -> dict[str, str]:
    """Generate distribution plots and annotated sample bounding-box visualizations."""
    vis_dir = results_dir / "visualizations"
    samples_dir = vis_dir / "samples"
    vis_dir.mkdir(parents=True, exist_ok=True)
    samples_dir.mkdir(parents=True, exist_ok=True)

    # 1. Distribution & bbox stats figure
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("TUD-GV Cleaned Dataset: Class & Bounding-Box Distribution", fontsize=14, fontweight="bold")

    # Class distribution
    cls_counts = df_boxes["class_name"].value_counts()
    axes[0, 0].bar(cls_counts.index, cls_counts.values, color="#0077b6", edgecolor="black")
    axes[0, 0].set_title("Object Class Distribution")
    axes[0, 0].set_ylabel("Annotation Count")
    for idx, val in enumerate(cls_counts.values):
        axes[0, 0].text(idx, val + max(cls_counts.values) * 0.02, str(val), ha="center", fontweight="bold")

    # Objects per image histogram
    axes[0, 1].hist(df_images["num_boxes"], bins=range(1, int(df_images["num_boxes"].max()) + 2), color="#00b4d8", edgecolor="black", align="left")
    axes[0, 1].set_title("Annotated Objects per Image")
    axes[0, 1].set_xlabel("Objects per Image")
    axes[0, 1].set_ylabel("Number of Images")

    # Relative box area (%) distribution (highlights small objects)
    area_pct = df_boxes["box_area_norm"] * 100.0
    axes[1, 0].hist(area_pct, bins=40, color="#fb8500", edgecolor="black")
    axes[1, 0].set_title("Normalized Bounding Box Area (% of Image Area)")
    axes[1, 0].set_xlabel("Box Area (% of 1920x1080 frame)")
    axes[1, 0].set_ylabel("Object Count")
    axes[1, 0].axvline(area_pct.median(), color="red", linestyle="--", label=f"Median: {area_pct.median():.2f}%")
    axes[1, 0].legend()

    # Spatial center heatmap (xc, yc)
    hb = axes[1, 1].hexbin(df_boxes["xc"], df_boxes["yc"], gridsize=25, cmap="YlOrRd", mincnt=1)
    axes[1, 1].set_xlim(0, 1)
    axes[1, 1].set_ylim(1, 0)  # image coordinates: top=0, bottom=1
    axes[1, 1].set_title("Bounding Box Center Spatial Distribution")
    axes[1, 1].set_xlabel("Normalized X Center")
    axes[1, 1].set_ylabel("Normalized Y Center")
    fig.colorbar(hb, ax=axes[1, 1], label="Object Density")

    plt.tight_layout()
    stats_fig_path = vis_dir / "class_and_bbox_distribution.png"
    fig.savefig(stats_fig_path, dpi=150)
    plt.close(fig)

    # 2. Sequence / experiment counts figure
    seq_counts = df_images["sequence_prefix"].value_counts().sort_values(ascending=True)
    fig2, ax2 = plt.subplots(figsize=(10, max(6, len(seq_counts) * 0.28)))
    ax2.barh(seq_counts.index, seq_counts.values, color="#2a9d8f", edgecolor="black")
    ax2.set_title("Images per Experiment / Video Sequence Prefix (30 Sequences)")
    ax2.set_xlabel("Image Count")
    plt.tight_layout()
    seq_fig_path = vis_dir / "sequence_distribution.png"
    fig2.savefig(seq_fig_path, dpi=150)
    plt.close(fig2)

    # 3. Annotated image grid: pick diverse examples (small objects, dense scenes, varied sequences)
    # Sort by sequence diversity and select up to num_samples images
    diverse_df = (
        df_images.sort_values(["num_boxes", "filename"], ascending=[False, True])
        .drop_duplicates(subset=["sequence_prefix"])
        .head(num_samples)
    )
    if len(diverse_df) < num_samples:
        extra = df_images[~df_images["filename"].isin(diverse_df["filename"])].head(
            num_samples - len(diverse_df)
        )
        diverse_df = pd.concat([diverse_df, extra], ignore_index=True)

    cols = 3
    rows = int(np.ceil(len(diverse_df) / cols))
    grid_fig, grid_axes = plt.subplots(rows, cols, figsize=(18, rows * 4.2))
    grid_axes = np.atleast_2d(grid_axes)

    for ax in grid_axes.flatten():
        ax.axis("off")

    for idx, (_, row) in enumerate(diverse_df.iterrows()):
        img_path = processed_images_dir / row["filename"]
        lbl_path = processed_labels_dir / f"{Path(row['filename']).stem}.txt"
        img_bgr = cv2.imread(str(img_path))
        lbl_lines = [
            ln.strip()
            for ln in lbl_path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        annotated_bgr = draw_yolo_boxes(img_bgr, lbl_lines, class_names)
        cv2.imwrite(str(samples_dir / f"annotated_{row['filename']}"), annotated_bgr)

        annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
        r, c = divmod(idx, cols)
        grid_axes[r, c].imshow(annotated_rgb)
        grid_axes[r, c].set_title(
            f"{row['filename']} ({row['num_boxes']} objs)", fontsize=10
        )

    plt.tight_layout()
    grid_path = vis_dir / "annotated_samples_grid.png"
    grid_fig.savefig(grid_path, dpi=150)
    plt.close(grid_fig)

    return {
        "distribution_plot": str(stats_fig_path),
        "sequence_plot": str(seq_fig_path),
        "annotated_grid": str(grid_path),
        "annotated_samples_dir": str(samples_dir),
    }


def preprocess_dataset(
    original_dir: Path,
    processed_dir: Path,
    results_dir: Path,
    drop_empty_labels: bool = False,
) -> dict[str, Any]:
    """Run full preprocessing pipeline and save cleaned dataset to processed_dir."""
    if not original_dir.exists():
        raise FileNotFoundError(f"Original dataset directory not found: {original_dir}")

    # Step 1: Convert / validate annotations into processed_dir/labels
    conv_summary = run_conversion(
        input_dir=original_dir,
        output_dir=processed_dir,
        report_dir=results_dir,
        min_box_pixels=1.0,
    )
    class_names: list[str] = conv_summary["class_names"]

    proc_images_dir = processed_dir / "images"
    proc_labels_dir = processed_dir / "labels"
    proc_images_dir.mkdir(parents=True, exist_ok=True)
    proc_labels_dir.mkdir(parents=True, exist_ok=True)

    # Locate original images
    orig_images = sorted(
        p
        for p in original_dir.rglob("*")
        if p.is_file()
        and p.suffix.lower() in IMAGE_EXTENSIONS
        and "archives" not in p.relative_to(original_dir).parts
    )

    seen_hashes: dict[str, str] = {}
    corrupted_removed: list[dict[str, str]] = []
    exact_duplicates_removed: list[dict[str, str]] = []
    empty_label_skipped: list[str] = []

    image_rows: list[dict[str, Any]] = []
    box_rows: list[dict[str, Any]] = []

    for img_path in tqdm(orig_images, desc="Cleaning & copying images", unit="img"):
        stem = img_path.stem
        lbl_path = proc_labels_dir / f"{stem}.txt"
        if not lbl_path.exists():
            corrupted_removed.append({"file": str(img_path), "reason": "Missing converted label"})
            continue

        # Validate image readability
        try:
            with Image.open(img_path) as im:
                im.verify()
            with Image.open(img_path) as im:
                im = ImageOps.exif_transpose(im)
                width, height = im.size
                dhash = compute_dhash(im)
            cv_img = cv2.imread(str(img_path))
            if cv_img is None or cv_img.size == 0:
                raise ValueError("OpenCV decoded empty image")
        except Exception as exc:
            corrupted_removed.append({"file": str(img_path), "reason": str(exc)})
            if lbl_path.exists():
                lbl_path.unlink()
            continue

        # Deduplicate exact byte duplicates
        sha256 = compute_sha256(img_path)
        if sha256 in seen_hashes:
            exact_duplicates_removed.append(
                {"removed": img_path.name, "kept": seen_hashes[sha256]}
            )
            if lbl_path.exists():
                lbl_path.unlink()
            continue
        seen_hashes[sha256] = img_path.name

        lbl_lines = [
            ln.strip()
            for ln in lbl_path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        if drop_empty_labels and not lbl_lines:
            empty_label_skipped.append(img_path.name)
            lbl_path.unlink()
            continue

        dest_img = proc_images_dir / img_path.name
        if not dest_img.exists() or dest_img.stat().st_size != img_path.stat().st_size:
            shutil.copy2(img_path, dest_img)

        seq_prefix = extract_sequence_prefix(stem)
        image_rows.append(
            {
                "filename": img_path.name,
                "stem": stem,
                "sequence_prefix": seq_prefix,
                "width": width,
                "height": height,
                "num_boxes": len(lbl_lines),
                "sha256": sha256,
                "dhash_hex": f"{dhash:016x}",
            }
        )

        for ln in lbl_lines:
            parts = ln.split()
            cls_id = int(parts[0])
            xc, yc, bw, bh = (float(x) for x in parts[1:])
            px_w = bw * width
            px_h = bh * height
            area_norm = bw * bh
            area_px = px_w * px_h
            # COCO scale buckets at 1920x1080 or 640x640 equivalent
            area_640 = (bw * 640.0) * (bh * 640.0)
            scale_640 = (
                "small (<32^2)"
                if area_640 < 32 * 32
                else ("medium (32^2-96^2)" if area_640 < 96 * 96 else "large (>=96^2)")
            )
            box_rows.append(
                {
                    "filename": img_path.name,
                    "sequence_prefix": seq_prefix,
                    "class_id": cls_id,
                    "class_name": class_names[cls_id] if cls_id < len(class_names) else f"class_{cls_id}",
                    "xc": xc,
                    "yc": yc,
                    "w": bw,
                    "h": bh,
                    "width_px": px_w,
                    "height_px": px_h,
                    "box_area_norm": area_norm,
                    "box_area_px": area_px,
                    "scale_at_640": scale_640,
                }
            )

    df_images = pd.DataFrame(image_rows)
    df_boxes = pd.DataFrame(box_rows)

    results_dir.mkdir(parents=True, exist_ok=True)
    df_images.to_csv(processed_dir / "metadata_images.csv", index=False)
    df_boxes.to_csv(processed_dir / "metadata_boxes.csv", index=False)

    # Class distribution report
    class_dist = (
        df_boxes.groupby(["class_id", "class_name"])
        .agg(
            object_count=("filename", "count"),
            image_count=("filename", "nunique"),
            mean_width_px=("width_px", "mean"),
            mean_height_px=("height_px", "mean"),
            min_area_px=("box_area_px", "min"),
            median_area_px=("box_area_px", "median"),
            max_area_px=("box_area_px", "max"),
        )
        .reset_index()
    )
    class_dist.to_csv(results_dir / "class_distribution_report.csv", index=False)

    scale_dist = Counter(df_boxes["scale_at_640"])
    vis_paths = generate_visualizations(
        df_boxes=df_boxes,
        df_images=df_images,
        class_names=class_names,
        processed_images_dir=proc_images_dir,
        processed_labels_dir=proc_labels_dir,
        results_dir=results_dir,
    )

    summary = {
        "original_images_scanned": len(orig_images),
        "cleaned_images_count": len(df_images),
        "cleaned_annotations_count": len(df_boxes),
        "corrupted_removed_count": len(corrupted_removed),
        "exact_duplicates_removed_count": len(exact_duplicates_removed),
        "empty_labels_skipped_count": len(empty_label_skipped),
        "unique_sequences": int(df_images["sequence_prefix"].nunique()),
        "class_names": class_names,
        "class_distribution": class_dist.to_dict(orient="records"),
        "object_scale_distribution_at_640px": dict(scale_dist),
        "visualizations": vis_paths,
        "processed_dir": str(processed_dir),
    }

    (results_dir / "preprocessing_report.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    logger.info(
        "Preprocessing complete: %d clean images, %d objects, %d sequences",
        len(df_images),
        len(df_boxes),
        summary["unique_sequences"],
    )
    return summary


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Clean TUD-GV dataset, generate class/bbox reports, and visualize annotations."
    )
    parser.add_argument(
        "--original-dir",
        type=Path,
        default=project_root / "dataset" / "original",
        help="Path to original dataset",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=project_root / "dataset" / "processed",
        help="Path to save cleaned dataset",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=project_root / "results",
        help="Path to save reports and visualizations",
    )
    parser.add_argument(
        "--drop-empty-labels",
        action="store_true",
        help="Drop images that have zero valid bounding boxes",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        summary = preprocess_dataset(
            original_dir=args.original_dir,
            processed_dir=args.processed_dir,
            results_dir=args.results_dir,
            drop_empty_labels=args.drop_empty_labels,
        )
        print(json.dumps(summary, indent=2))
        return 0
    except Exception as exc:
        logger.exception("Preprocessing failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
