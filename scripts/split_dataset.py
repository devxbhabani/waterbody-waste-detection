"""Split the cleaned TUD-GV dataset into Train (70%), Val (20%), and Test (10%) splits.

Prevents data leakage by keeping all frames from each experiment/video sequence
prefix strictly inside a single split, using a fixed random seed and balanced
group assignment to match target ratios for both images and bounding-box objects.

Usage:
    python scripts/split_dataset.py
    python scripts/split_dataset.py --seed 42 --train-ratio 0.7 --val-ratio 0.2 --test-ratio 0.1
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def extract_sequence_prefix(stem: str) -> str:
    """Extract sequence identifier from filenames like 'exp14_pic130' or 'exp11_102'."""
    return re.sub(r"([_-]?(?:pic|frame)?\d+)$", "", stem, flags=re.IGNORECASE)


def build_image_inventory(processed_dir: Path) -> pd.DataFrame:
    """Build or load image inventory with sequence groups and object counts."""
    meta_csv = processed_dir / "metadata_images.csv"
    if meta_csv.exists():
        df = pd.read_csv(meta_csv)
        if {"filename", "stem", "sequence_prefix", "num_boxes"} <= set(df.columns):
            return df

    images_dir = processed_dir / "images"
    labels_dir = processed_dir / "labels"
    rows: list[dict[str, Any]] = []
    for img_path in sorted(images_dir.iterdir()):
        if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        lbl_path = labels_dir / f"{img_path.stem}.txt"
        num_boxes = 0
        if lbl_path.exists():
            num_boxes = sum(
                1
                for ln in lbl_path.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            )
        rows.append(
            {
                "filename": img_path.name,
                "stem": img_path.stem,
                "sequence_prefix": extract_sequence_prefix(img_path.stem),
                "num_boxes": num_boxes,
            }
        )
    return pd.DataFrame(rows)


def assign_groups_balanced(
    group_stats: pd.DataFrame,
    ratios: dict[str, float],
    seed: int = 42,
    num_trials: int = 5000,
) -> dict[str, str]:
    """Assign sequence groups to splits to minimize deviation from target image & object ratios."""
    rng = np.random.default_rng(seed)
    groups = group_stats["sequence_prefix"].tolist()
    img_counts = group_stats["image_count"].to_numpy(dtype=np.float64)
    box_counts = group_stats["box_count"].to_numpy(dtype=np.float64)
    total_imgs = float(img_counts.sum())
    total_boxes = float(box_counts.sum())

    split_names = ["train", "val", "test"]
    target_ratios = np.array([ratios[s] for s in split_names], dtype=np.float64)

    best_score = float("inf")
    best_assignment: list[int] = [0] * len(groups)

    # Greedy randomized trials to find optimal group-level 70/20/10 balance
    for trial in range(num_trials):
        order = np.argsort(-img_counts) if trial == 0 else rng.permutation(len(groups))
        cur_imgs = np.zeros(3, dtype=np.float64)
        cur_boxes = np.zeros(3, dtype=np.float64)
        assignment = [0] * len(groups)

        for idx in order:
            # Score placing group idx into each split
            cand_scores = []
            for s_idx in range(3):
                next_imgs = cur_imgs.copy()
                next_boxes = cur_boxes.copy()
                next_imgs[s_idx] += img_counts[idx]
                next_boxes[s_idx] += box_counts[idx]
                # Penalize overshoot above target ratio strongly for val/test
                img_err = np.sum(((next_imgs / total_imgs) - target_ratios) ** 2)
                box_err = np.sum(((next_boxes / total_boxes) - target_ratios) ** 2)
                cand_scores.append(img_err + 0.5 * box_err)
            chosen = int(np.argmin(cand_scores))
            assignment[idx] = chosen
            cur_imgs[chosen] += img_counts[idx]
            cur_boxes[chosen] += box_counts[idx]

        # Ensure every split has at least 1 group
        if any(c == 0 for c in cur_imgs):
            continue

        score = float(
            np.sum(((cur_imgs / total_imgs) - target_ratios) ** 2)
            + 0.5 * np.sum(((cur_boxes / total_boxes) - target_ratios) ** 2)
        )
        if score < best_score:
            best_score = score
            best_assignment = assignment

    return {groups[i]: split_names[best_assignment[i]] for i in range(len(groups))}


def copy_split_files(
    df: pd.DataFrame,
    processed_dir: Path,
    split_root: Path,
    clean_existing: bool = True,
) -> None:
    """Copy images and labels from processed_dir into train/val/test directories."""
    src_images = processed_dir / "images"
    src_labels = processed_dir / "labels"

    for split_name in ("train", "val", "test"):
        split_dir = split_root / split_name
        if clean_existing and split_dir.exists():
            shutil.rmtree(split_dir)
        (split_dir / "images").mkdir(parents=True, exist_ok=True)
        (split_dir / "labels").mkdir(parents=True, exist_ok=True)

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Populating split folders", unit="img"):
        split_name = row["split"]
        fname = row["filename"]
        stem = row["stem"]

        shutil.copy2(src_images / fname, split_root / split_name / "images" / fname)
        shutil.copy2(
            src_labels / f"{stem}.txt",
            split_root / split_name / "labels" / f"{stem}.txt",
        )


def write_data_yaml(
    config_path: Path,
    dataset_root: Path,
    class_names: list[str],
) -> None:
    """Write Ultralytics YOLO data.yaml using relative path from project root."""
    config_path.parent.mkdir(parents=True, exist_ok=True)
    # Relative path from project root (configs/..) to dataset root
    project_root = config_path.parent.parent
    try:
        rel_dataset_path = dataset_root.resolve().relative_to(project_root.resolve())
        path_str = rel_dataset_path.as_posix()
    except ValueError:
        path_str = dataset_root.as_posix()

    data_cfg = {
        "path": path_str,
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": len(class_names),
        "names": {idx: name for idx, name in enumerate(class_names)},
    }
    config_path.write_text(yaml.safe_dump(data_cfg, sort_keys=False), encoding="utf-8")
    logger.info("Wrote dataset YAML config to %s", config_path)


def split_dataset(
    processed_dir: Path,
    dataset_root: Path,
    config_path: Path,
    results_dir: Path,
    train_ratio: float = 0.70,
    val_ratio: float = 0.20,
    test_ratio: float = 0.10,
    seed: int = 42,
) -> dict[str, Any]:
    """Perform leak-free sequence-grouped 70/20/10 split and save split report."""
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio}")

    classes_file = processed_dir / "classes.txt"
    if not classes_file.exists():
        raise FileNotFoundError(f"Missing classes.txt in {processed_dir}")
    class_names = [
        ln.strip()
        for ln in classes_file.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]

    df = build_image_inventory(processed_dir)
    if df.empty:
        raise RuntimeError(f"No images found in {processed_dir}")

    group_stats = (
        df.groupby("sequence_prefix")
        .agg(image_count=("filename", "count"), box_count=("num_boxes", "sum"))
        .reset_index()
    )

    ratios = {"train": train_ratio, "val": val_ratio, "test": test_ratio}
    seq_to_split = assign_groups_balanced(group_stats, ratios=ratios, seed=seed)
    df["split"] = df["sequence_prefix"].map(seq_to_split)

    # Verify zero sequence overlap across splits
    split_seqs = {
        s: set(df[df["split"] == s]["sequence_prefix"].unique())
        for s in ("train", "val", "test")
    }
    assert not (split_seqs["train"] & split_seqs["val"]), "Sequence leakage train<->val"
    assert not (split_seqs["train"] & split_seqs["test"]), "Sequence leakage train<->test"
    assert not (split_seqs["val"] & split_seqs["test"]), "Sequence leakage val<->test"

    copy_split_files(df, processed_dir=processed_dir, split_root=dataset_root)
    write_data_yaml(config_path=config_path, dataset_root=dataset_root, class_names=class_names)

    total_imgs = len(df)
    total_boxes = int(df["num_boxes"].sum())
    split_rows: list[dict[str, Any]] = []
    for s in ("train", "val", "test"):
        sub = df[df["split"] == s]
        n_imgs = len(sub)
        n_boxes = int(sub["num_boxes"].sum())
        seqs = sorted(sub["sequence_prefix"].unique().tolist())
        split_rows.append(
            {
                "split": s,
                "images": n_imgs,
                "images_pct": round(100.0 * n_imgs / total_imgs, 2),
                "annotations": n_boxes,
                "annotations_pct": round(100.0 * n_boxes / total_boxes, 2),
                "num_sequences": len(seqs),
                "sequences": ", ".join(seqs),
            }
        )

    results_dir.mkdir(parents=True, exist_ok=True)
    split_df = pd.DataFrame(split_rows)
    split_df.to_csv(results_dir / "split_report.csv", index=False)
    df.to_csv(results_dir / "split_assignments.csv", index=False)

    report = {
        "seed": seed,
        "target_ratios": ratios,
        "grouping_strategy": "sequence_prefix (zero cross-split video/experiment sequence leakage)",
        "total_images": total_imgs,
        "total_annotations": total_boxes,
        "class_names": class_names,
        "splits": split_rows,
        "data_yaml": str(config_path),
    }
    (results_dir / "split_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    logger.info("Dataset split complete. Report saved to %s", results_dir / "split_report.json")
    return report


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Split cleaned dataset into sequence-disjoint train/val/test sets."
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=project_root / "dataset" / "processed",
        help="Path to cleaned dataset",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=project_root / "dataset",
        help="Root dataset directory where train/val/test folders are created",
    )
    parser.add_argument(
        "--config-path",
        type=Path,
        default=project_root / "configs" / "data.yaml",
        help="Output path for YOLO data.yaml",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=project_root / "results",
        help="Directory for split report files",
    )
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.20)
    parser.add_argument("--test-ratio", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        report = split_dataset(
            processed_dir=args.processed_dir,
            dataset_root=args.dataset_root,
            config_path=args.config_path,
            results_dir=args.results_dir,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            seed=args.seed,
        )
        print(json.dumps(report, indent=2))
        return 0
    except Exception as exc:
        logger.exception("Dataset splitting failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
