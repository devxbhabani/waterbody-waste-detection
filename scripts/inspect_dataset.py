"""Inspect the downloaded TUD-GV dataset thoroughly without assuming structure or format.

Identifies:
- Directory layout and file types
- Image formats, resolutions, and color channels
- Annotation format (YOLO TXT, COCO JSON, Pascal VOC XML, etc.)
- Available object classes
- Image and object counts
- Bounding-box coordinate format and value bounds
- Missing/corrupted images, unannotated images, orphan annotations
- Exact duplicates (SHA256) and near-duplicate / sequence frames (dHash + filename patterns)

Usage:
    python scripts/inspect_dataset.py
    python scripts/inspect_dataset.py --dataset-dir dataset/original --report-dir results
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
IGNORED_DIRS = {"archives", "__MACOSX"}


def compute_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA256 hex digest of a file."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        while chunk := f.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_dhash(pil_img: Image.Image, hash_size: int = 8) -> int:
    """Compute 64-bit difference hash (dHash) for near-duplicate detection."""
    gray = pil_img.convert("L").resize(
        (hash_size + 1, hash_size), Image.Resampling.LANCZOS
    )
    pixels = np.asarray(gray, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    bits = 0
    for val in diff.flatten():
        bits = (bits << 1) | int(bool(val))
    return bits


def hamming_distance(h1: int, h2: int) -> int:
    """Compute Hamming distance between two integer bit hashes."""
    return (h1 ^ h2).bit_count()


def discover_files(dataset_dir: Path) -> dict[str, list[Path]]:
    """Walk dataset_dir (ignoring archives/__MACOSX) and categorize files."""
    images: list[Path] = []
    txt_files: list[Path] = []
    json_files: list[Path] = []
    xml_files: list[Path] = []
    other_files: list[Path] = []

    for path in sorted(dataset_dir.rglob("*")):
        if not path.is_file():
            continue
        if any(part in IGNORED_DIRS for part in path.relative_to(dataset_dir).parts):
            continue
        if path.name == "zenodo_metadata.json":
            continue

        ext = path.suffix.lower()
        if ext in IMAGE_EXTENSIONS:
            images.append(path)
        elif ext == ".txt":
            txt_files.append(path)
        elif ext == ".json":
            json_files.append(path)
        elif ext == ".xml":
            xml_files.append(path)
        else:
            other_files.append(path)

    return {
        "images": images,
        "txt": txt_files,
        "json": json_files,
        "xml": xml_files,
        "other": other_files,
    }


def detect_classes_file(txt_files: list[Path]) -> tuple[Path | None, list[str]]:
    """Locate classes.txt (or obj.names) if present and parse class names."""
    for p in txt_files:
        if p.name.lower() in {"classes.txt", "obj.names", "labels.txt"}:
            lines = [
                line.strip()
                for line in p.read_text(encoding="utf-8", errors="replace").splitlines()
                if line.strip()
            ]
            return p, lines
    return None, []


def detect_annotation_format(
    files: dict[str, list[Path]], classes_file: Path | None
) -> str:
    """Automatically infer the dataset annotation format."""
    annotation_txts = [p for p in files["txt"] if p != classes_file]
    if files["json"]:
        for jp in files["json"]:
            try:
                data = json.loads(jp.read_text(encoding="utf-8"))
                if isinstance(data, dict) and {"images", "annotations", "categories"} <= set(data.keys()):
                    return "COCO_JSON"
            except Exception:
                pass
    if files["xml"]:
        try:
            tree = ET.parse(files["xml"][0])
            if tree.getroot().tag == "annotation":
                return "PASCAL_VOC_XML"
        except Exception:
            pass
    if annotation_txts:
        # Sample first few non-empty txt files to check YOLO 5-column format
        sample_lines: list[str] = []
        for tp in annotation_txts[:20]:
            text = tp.read_text(encoding="utf-8", errors="replace").strip()
            if text:
                sample_lines.extend(text.splitlines()[:5])
            if len(sample_lines) >= 10:
                break
        if sample_lines:
            yolo_like = 0
            for line in sample_lines:
                parts = line.strip().split()
                if len(parts) == 5:
                    try:
                        int(parts[0])
                        [float(x) for x in parts[1:]]
                        yolo_like += 1
                    except ValueError:
                        pass
            if yolo_like / len(sample_lines) >= 0.8:
                return "YOLO_TXT"
            return "TXT_OTHER"
        return "YOLO_TXT_EMPTY"
    return "UNKNOWN"


def inspect_images(image_paths: list[Path]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Verify readability, metadata, SHA256, and dHash for every image."""
    valid_records: list[dict[str, Any]] = []
    corrupted_records: list[dict[str, Any]] = []

    for img_path in tqdm(image_paths, desc="Inspecting images", unit="img"):
        file_size = img_path.stat().st_size
        if file_size == 0:
            corrupted_records.append(
                {"path": str(img_path), "reason": "Zero-byte file"}
            )
            continue

        try:
            with Image.open(img_path) as pil_img:
                pil_img.verify()
            with Image.open(img_path) as pil_img:
                pil_img = ImageOps.exif_transpose(pil_img)
                pil_format = pil_img.format
                pil_mode = pil_img.mode
                width, height = pil_img.size
                dhash = compute_dhash(pil_img)

            # Also verify OpenCV can decode it
            cv_img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
            if cv_img is None or cv_img.size == 0:
                corrupted_records.append(
                    {"path": str(img_path), "reason": "OpenCV failed to decode image"}
                )
                continue

            channels = 1 if cv_img.ndim == 2 else cv_img.shape[2]
            sha256 = compute_sha256(img_path)

            valid_records.append(
                {
                    "path": img_path,
                    "stem": img_path.stem,
                    "suffix": img_path.suffix.lower(),
                    "pil_format": pil_format,
                    "mode": pil_mode,
                    "width": width,
                    "height": height,
                    "channels": channels,
                    "file_size_bytes": file_size,
                    "sha256": sha256,
                    "dhash": dhash,
                }
            )
        except (UnidentifiedImageError, OSError, SyntaxError, Exception) as exc:
            corrupted_records.append(
                {"path": str(img_path), "reason": f"{type(exc).__name__}: {exc}"}
            )

    return valid_records, corrupted_records


def inspect_yolo_annotations(
    txt_files: list[Path],
    image_by_stem: dict[str, list[dict[str, Any]]],
    class_names: list[str],
) -> dict[str, Any]:
    """Parse and validate YOLO-format annotation txt files."""
    class_counts: Counter[int] = Counter()
    invalid_boxes: list[dict[str, Any]] = []
    malformed_lines: list[dict[str, Any]] = []
    orphan_annotations: list[str] = []
    empty_annotation_files: list[str] = []
    coord_stats = {
        "min_xc": float("inf"),
        "max_xc": float("-inf"),
        "min_yc": float("inf"),
        "max_yc": float("-inf"),
        "min_w": float("inf"),
        "max_w": float("-inf"),
        "min_h": float("inf"),
        "max_h": float("-inf"),
    }
    total_objects = 0
    boxes_per_image: list[int] = []
    normalized_count = 0
    pixel_like_count = 0
    zero_area_count = 0
    out_of_bounds_count = 0
    annotated_image_stems: set[str] = set()

    for txt_path in tqdm(txt_files, desc="Inspecting annotations", unit="file"):
        stem = txt_path.stem
        if stem not in image_by_stem:
            orphan_annotations.append(str(txt_path))
        else:
            annotated_image_stems.add(stem)

        raw_text = txt_path.read_text(encoding="utf-8", errors="replace").strip()
        if not raw_text:
            empty_annotation_files.append(str(txt_path))
            boxes_per_image.append(0)
            continue

        lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
        file_obj_count = 0
        for line_idx, line in enumerate(lines, start=1):
            parts = line.split()
            if len(parts) != 5:
                malformed_lines.append(
                    {"file": str(txt_path), "line": line_idx, "content": line, "reason": f"Expected 5 fields, got {len(parts)}"}
                )
                continue

            try:
                cls_float = float(parts[0])
                if not cls_float.is_integer():
                    raise ValueError("Non-integer class ID")
                cls_id = int(cls_float)
                xc, yc, w, h = (float(x) for x in parts[1:])
            except ValueError as exc:
                malformed_lines.append(
                    {"file": str(txt_path), "line": line_idx, "content": line, "reason": str(exc)}
                )
                continue

            if not all(np.isfinite([xc, yc, w, h])):
                invalid_boxes.append(
                    {"file": str(txt_path), "line": line_idx, "reason": "NaN or Inf coordinate"}
                )
                continue

            total_objects += 1
            file_obj_count += 1
            class_counts[cls_id] += 1

            coord_stats["min_xc"] = min(coord_stats["min_xc"], xc)
            coord_stats["max_xc"] = max(coord_stats["max_xc"], xc)
            coord_stats["min_yc"] = min(coord_stats["min_yc"], yc)
            coord_stats["max_yc"] = max(coord_stats["max_yc"], yc)
            coord_stats["min_w"] = min(coord_stats["min_w"], w)
            coord_stats["max_w"] = max(coord_stats["max_w"], w)
            coord_stats["min_h"] = min(coord_stats["min_h"], h)
            coord_stats["max_h"] = max(coord_stats["max_h"], h)

            if 0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0:
                normalized_count += 1
            elif max(xc, yc, w, h) > 1.0001:
                pixel_like_count += 1

            reasons: list[str] = []
            if cls_id < 0 or (class_names and cls_id >= len(class_names)):
                reasons.append(f"Unknown class ID {cls_id}")
            if w <= 0 or h <= 0:
                zero_area_count += 1
                reasons.append(f"Non-positive width/height (w={w}, h={h})")
            if xc < 0 or xc > 1 or yc < 0 or yc > 1 or w > 1 or h > 1:
                out_of_bounds_count += 1
                reasons.append(f"Coordinate outside [0, 1] (xc={xc}, yc={yc}, w={w}, h={h})")
            else:
                # Check if box edges slightly exceed [0, 1]
                x1, y1 = xc - w / 2, yc - h / 2
                x2, y2 = xc + w / 2, yc + h / 2
                if x1 < -1e-4 or y1 < -1e-4 or x2 > 1.0 + 1e-4 or y2 > 1.0 + 1e-4:
                    reasons.append(
                        f"Box edge extends past image border ([{x1:.4f}, {y1:.4f}, {x2:.4f}, {y2:.4f}])"
                    )

            if reasons:
                invalid_boxes.append(
                    {
                        "file": str(txt_path),
                        "line": line_idx,
                        "class_id": cls_id,
                        "bbox": [xc, yc, w, h],
                        "reasons": reasons,
                    }
                )

        boxes_per_image.append(file_obj_count)

    # Check images without any annotation file
    images_without_annotation_file: list[str] = []
    duplicate_stems: dict[str, list[str]] = {}
    for stem, imgs in image_by_stem.items():
        if len(imgs) > 1:
            duplicate_stems[stem] = [str(i["path"]) for i in imgs]
        if stem not in annotated_image_stems:
            for i in imgs:
                images_without_annotation_file.append(str(i["path"]))

    if total_objects == 0:
        coord_stats = {}

    return {
        "total_annotation_files": len(txt_files),
        "total_annotated_objects": total_objects,
        "normalized_boxes": normalized_count,
        "pixel_like_boxes": pixel_like_count,
        "zero_area_boxes": zero_area_count,
        "out_of_bounds_boxes": out_of_bounds_count,
        "coord_stats": coord_stats,
        "class_counts": {str(k): v for k, v in sorted(class_counts.items())},
        "boxes_per_image_summary": {
            "min": int(min(boxes_per_image)) if boxes_per_image else 0,
            "max": int(max(boxes_per_image)) if boxes_per_image else 0,
            "mean": float(np.mean(boxes_per_image)) if boxes_per_image else 0.0,
            "median": float(np.median(boxes_per_image)) if boxes_per_image else 0.0,
        },
        "empty_annotation_files_count": len(empty_annotation_files),
        "empty_annotation_files_sample": empty_annotation_files[:20],
        "images_without_annotation_file_count": len(images_without_annotation_file),
        "images_without_annotation_file_sample": images_without_annotation_file[:20],
        "orphan_annotations_count": len(orphan_annotations),
        "orphan_annotations_sample": orphan_annotations[:20],
        "duplicate_image_stems": duplicate_stems,
        "malformed_lines_count": len(malformed_lines),
        "malformed_lines_sample": malformed_lines[:20],
        "invalid_boxes_count": len(invalid_boxes),
        "invalid_boxes_sample": invalid_boxes[:30],
    }


def analyze_duplicates_and_sequences(
    valid_images: list[dict[str, Any]], near_dup_threshold: int = 5
) -> dict[str, Any]:
    """Detect exact SHA256 duplicates, perceptual dHash near-duplicates, and filename sequence groups."""
    sha_groups: dict[str, list[str]] = defaultdict(list)
    for rec in valid_images:
        sha_groups[rec["sha256"]].append(str(rec["path"]))
    exact_duplicates = [paths for paths in sha_groups.values() if len(paths) > 1]

    # Near-duplicate search via dHash pairwise Hamming distance
    n = len(valid_images)
    hashes = [rec["dhash"] for rec in valid_images]
    near_dup_pairs: list[dict[str, Any]] = []
    # Union-find to cluster near-duplicates (excluding exact duplicates already grouped)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n):
        hi = hashes[i]
        for j in range(i + 1, n):
            dist = hamming_distance(hi, hashes[j])
            if dist <= near_dup_threshold:
                union(i, j)
                if len(near_dup_pairs) < 100:
                    near_dup_pairs.append(
                        {
                            "img1": valid_images[i]["path"].name,
                            "img2": valid_images[j]["path"].name,
                            "hamming_dist": dist,
                            "exact_sha_match": valid_images[i]["sha256"] == valid_images[j]["sha256"],
                        }
                    )

    clusters: dict[int, list[str]] = defaultdict(list)
    for idx in range(n):
        clusters[find(idx)].append(valid_images[idx]["path"].name)
    near_dup_clusters = [c for c in clusters.values() if len(c) > 1]

    # Analyze filename prefixes / sequence patterns
    prefix_groups: dict[str, list[str]] = defaultdict(list)
    for rec in valid_images:
        stem = rec["stem"]
        # Strip trailing frame numbers like _0001, -12, _frame123
        prefix = re.sub(r"([_-]?(?:frame)?\d+)$", "", stem, flags=re.IGNORECASE)
        prefix_groups[prefix].append(rec["path"].name)

    multi_frame_prefixes = {
        k: len(v) for k, v in sorted(prefix_groups.items()) if len(v) > 1
    }

    return {
        "exact_duplicate_groups_count": len(exact_duplicates),
        "exact_duplicate_groups_sample": exact_duplicates[:20],
        "near_duplicate_threshold_bits": near_dup_threshold,
        "near_duplicate_clusters_count": len(near_dup_clusters),
        "near_duplicate_total_images_in_clusters": sum(len(c) for c in near_dup_clusters),
        "near_duplicate_clusters_sample": near_dup_clusters[:20],
        "near_duplicate_pairs_sample": near_dup_pairs[:20],
        "filename_sequence_prefixes_count": len(multi_frame_prefixes),
        "filename_sequence_prefixes_sample": dict(list(multi_frame_prefixes.items())[:25]),
        "sample_filenames": [rec["path"].name for rec in valid_images[:20]],
    }


def inspect_dataset(dataset_dir: Path, report_dir: Path) -> dict[str, Any]:
    """Run complete dataset inspection and write JSON + Markdown reports."""
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {dataset_dir}")

    logger.info("Discovering files in %s", dataset_dir)
    files = discover_files(dataset_dir)
    classes_file, class_names = detect_classes_file(files["txt"])
    ann_format = detect_annotation_format(files, classes_file)

    logger.info(
        "Discovered: %d images, %d txt, %d json, %d xml, %d other | Format: %s",
        len(files["images"]),
        len(files["txt"]),
        len(files["json"]),
        len(files["xml"]),
        len(files["other"]),
        ann_format,
    )

    valid_images, corrupted_images = inspect_images(files["images"])

    image_by_stem: dict[str, list[dict[str, Any]]] = defaultdict(list)
    ext_counts: Counter[str] = Counter()
    pil_fmt_counts: Counter[str] = Counter()
    mode_counts: Counter[str] = Counter()
    channel_counts: Counter[int] = Counter()
    resolution_counts: Counter[str] = Counter()

    for rec in valid_images:
        image_by_stem[rec["stem"]].append(rec)
        ext_counts[rec["suffix"]] += 1
        pil_fmt_counts[str(rec["pil_format"])] += 1
        mode_counts[str(rec["mode"])] += 1
        channel_counts[rec["channels"]] += 1
        resolution_counts[f"{rec['width']}x{rec['height']}"] += 1

    # Top-level folder structure summary
    subfolders = sorted(
        {
            str(p.parent.relative_to(dataset_dir))
            for p in files["images"] + files["txt"] + files["json"] + files["xml"]
        }
    )

    ann_report: dict[str, Any] = {}
    if ann_format.startswith("YOLO_TXT"):
        ann_txts = [p for p in files["txt"] if p != classes_file]
        ann_report = inspect_yolo_annotations(ann_txts, image_by_stem, class_names)
    else:
        ann_report = {
            "note": f"Annotation inspection for format {ann_format} needs dedicated parser",
            "txt_count": len(files["txt"]),
            "json_count": len(files["json"]),
            "xml_count": len(files["xml"]),
        }

    dup_report = analyze_duplicates_and_sequences(valid_images)

    # Map class counts to class names
    named_class_distribution: dict[str, int] = {}
    if "class_counts" in ann_report:
        for cid_str, cnt in ann_report["class_counts"].items():
            cid = int(cid_str)
            cname = class_names[cid] if 0 <= cid < len(class_names) else f"UNKNOWN_{cid}"
            named_class_distribution[f"{cid}: {cname}"] = cnt

    report = {
        "dataset_dir": str(dataset_dir),
        "subfolders": subfolders,
        "file_discovery": {
            "images_found": len(files["images"]),
            "txt_files_found": len(files["txt"]),
            "json_files_found": len(files["json"]),
            "xml_files_found": len(files["xml"]),
            "other_files_found": [str(p.relative_to(dataset_dir)) for p in files["other"]],
        },
        "classes": {
            "classes_file": str(classes_file) if classes_file else None,
            "num_classes": len(class_names),
            "class_names": class_names,
            "named_class_distribution": named_class_distribution,
        },
        "annotation_format": ann_format,
        "images_summary": {
            "valid_images": len(valid_images),
            "corrupted_images_count": len(corrupted_images),
            "corrupted_images": corrupted_images,
            "extensions": dict(ext_counts),
            "pil_formats": dict(pil_fmt_counts),
            "color_modes": dict(mode_counts),
            "channels": {str(k): v for k, v in channel_counts.items()},
            "unique_resolutions_count": len(resolution_counts),
            "top_resolutions": dict(resolution_counts.most_common(15)),
        },
        "annotations_summary": ann_report,
        "duplicates_and_sequences": dup_report,
    }

    report_dir.mkdir(parents=True, exist_ok=True)
    json_path = report_dir / "dataset_inspection_report.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md_lines = [
        "# TUD-GV Dataset Inspection Report",
        "",
        f"- **Dataset directory:** `{dataset_dir}`",
        f"- **Subfolders:** {', '.join(f'`{s}`' for s in subfolders)}",
        f"- **Detected annotation format:** `{ann_format}`",
        f"- **Classes file:** `{classes_file}`" if classes_file else "- **Classes file:** None found",
        f"- **Classes ({len(class_names)}):** {', '.join(f'`{c}`' for c in class_names)}",
        "",
        "## Image Statistics",
        f"- **Total images found:** {len(files['images'])}",
        f"- **Valid readable images:** {len(valid_images)}",
        f"- **Corrupted/unreadable images:** {len(corrupted_images)}",
        f"- **Extensions:** {dict(ext_counts)}",
        f"- **PIL Formats:** {dict(pil_fmt_counts)}",
        f"- **Color modes:** {dict(mode_counts)}",
        f"- **Unique resolutions:** {len(resolution_counts)}",
        f"- **Top resolutions:** {dict(resolution_counts.most_common(10))}",
        "",
        "## Annotation Statistics",
    ]
    if "total_annotated_objects" in ann_report:
        md_lines.extend(
            [
                f"- **Annotation files:** {ann_report['total_annotation_files']}",
                f"- **Total annotated objects:** {ann_report['total_annotated_objects']}",
                f"- **Normalized boxes ([0,1]):** {ann_report['normalized_boxes']}",
                f"- **Pixel-like boxes (>1):** {ann_report['pixel_like_boxes']}",
                f"- **Zero-area boxes:** {ann_report['zero_area_boxes']}",
                f"- **Out-of-bounds boxes:** {ann_report['out_of_bounds_boxes']}",
                f"- **Invalid boxes (incl. edge overflow):** {ann_report['invalid_boxes_count']}",
                f"- **Malformed lines:** {ann_report['malformed_lines_count']}",
                f"- **Empty annotation files:** {ann_report['empty_annotation_files_count']}",
                f"- **Images without annotation file:** {ann_report['images_without_annotation_file_count']}",
                f"- **Orphan annotation files:** {ann_report['orphan_annotations_count']}",
                f"- **Class distribution:** {named_class_distribution}",
            ]
        )
    md_lines.extend(
        [
            "",
            "## Duplicates & Sequence Patterns",
            f"- **Exact duplicate groups (SHA256):** {dup_report['exact_duplicate_groups_count']}",
            f"- **Near-duplicate clusters (dHash <= {dup_report['near_duplicate_threshold_bits']} bits):** "
            f"{dup_report['near_duplicate_clusters_count']} clusters covering {dup_report['near_duplicate_total_images_in_clusters']} images",
            f"- **Multi-frame filename prefix groups:** {dup_report['filename_sequence_prefixes_count']}",
            f"- **Sample filenames:** {dup_report['sample_filenames'][:10]}",
        ]
    )

    md_path = report_dir / "dataset_inspection_report.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    logger.info("Saved inspection reports to %s and %s", json_path, md_path)

    return report


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Inspect the downloaded TUD-GV dataset structure, images, and annotations."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=project_root / "dataset" / "original",
        help="Path to extracted original dataset (default: dataset/original)",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=project_root / "results",
        help="Directory to write inspection reports (default: results)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        report = inspect_dataset(args.dataset_dir, args.report_dir)
        print(json.dumps(report, indent=2, default=str))
        return 0
    except Exception as exc:
        logger.exception("Dataset inspection failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
