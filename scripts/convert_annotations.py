"""Analyze, validate, and convert annotations into normalized YOLO TXT format.

Supports automatic detection and conversion from:
- YOLO TXT (validates normalization, clips minor edge rounding, removes invalid boxes)
- COCO JSON (converts xywh pixel boxes -> normalized YOLO xc, yc, w, h)
- Pascal VOC XML (converts xmin/ymin/xmax/ymax -> normalized YOLO xc, yc, w, h)

Preserves all original class names without merging.

Usage:
    python scripts/convert_annotations.py
    python scripts/convert_annotations.py --input-dir dataset/original --output-dir dataset/processed
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
IGNORED_DIRS = {"archives", "__MACOSX"}


def find_images_map(input_dir: Path) -> dict[str, Path]:
    """Map image stems (and filenames) to image paths inside input_dir."""
    stem_map: dict[str, Path] = {}
    for p in sorted(input_dir.rglob("*")):
        if not p.is_file():
            continue
        if any(part in IGNORED_DIRS for part in p.relative_to(input_dir).parts):
            continue
        if p.suffix.lower() in IMAGE_EXTENSIONS:
            stem_map[p.stem] = p
    return stem_map


def detect_classes_and_format(
    input_dir: Path,
) -> tuple[str, list[str], Path | None, list[Path]]:
    """Detect annotation format and load class definitions without assumptions."""
    txt_files: list[Path] = []
    json_files: list[Path] = []
    xml_files: list[Path] = []
    classes_file: Path | None = None

    for p in sorted(input_dir.rglob("*")):
        if not p.is_file():
            continue
        if any(part in IGNORED_DIRS for part in p.relative_to(input_dir).parts):
            continue
        if p.name == "zenodo_metadata.json":
            continue
        if p.name.lower() in {"classes.txt", "obj.names", "labels.txt"}:
            classes_file = p
            continue
        ext = p.suffix.lower()
        if ext == ".txt":
            txt_files.append(p)
        elif ext == ".json":
            json_files.append(p)
        elif ext == ".xml":
            xml_files.append(p)

    class_names: list[str] = []
    if classes_file is not None:
        class_names = [
            line.strip()
            for line in classes_file.read_text(encoding="utf-8", errors="replace").splitlines()
            if line.strip()
        ]

    for jp in json_files:
        try:
            data = json.loads(jp.read_text(encoding="utf-8"))
            if isinstance(data, dict) and {"images", "annotations", "categories"} <= set(data.keys()):
                cats = sorted(data["categories"], key=lambda c: c["id"])
                return "COCO_JSON", [c["name"] for c in cats], classes_file, [jp]
        except Exception:
            continue

    if xml_files:
        return "PASCAL_VOC_XML", class_names, classes_file, xml_files

    if txt_files:
        return "YOLO_TXT", class_names, classes_file, txt_files

    raise RuntimeError(f"Could not detect supported annotations in {input_dir}")


def clamp_and_validate_yolo_box(
    xc: float,
    yc: float,
    w: float,
    h: float,
    img_w: int,
    img_h: int,
    min_box_pixels: float = 1.0,
) -> tuple[bool, tuple[float, float, float, float] | None, str]:
    """Validate and normalize/clamp a YOLO bounding box.

    Handles boxes supplied either in normalized [0, 1] coordinates or pixel coordinates.
    """
    if any(v != v for v in (xc, yc, w, h)):  # NaN check
        return False, None, "NaN coordinate"

    # Convert pixel-space xywh to normalized if values exceed 1.0
    if max(xc, yc, w, h) > 1.0001:
        if img_w <= 0 or img_h <= 0:
            return False, None, "Pixel coordinates without valid image dimensions"
        xc /= img_w
        w /= img_w
        yc /= img_h
        h /= img_h

    if w <= 0.0 or h <= 0.0:
        return False, None, f"Non-positive dimensions (w={w}, h={h})"

    # Convert center-wh to xyxy, clamp to [0, 1], and convert back
    x1 = max(0.0, min(1.0, xc - w / 2.0))
    y1 = max(0.0, min(1.0, yc - h / 2.0))
    x2 = max(0.0, min(1.0, xc + w / 2.0))
    y2 = max(0.0, min(1.0, yc + h / 2.0))

    new_w = x2 - x1
    new_h = y2 - y1
    if new_w <= 0.0 or new_h <= 0.0:
        return False, None, "Box outside image bounds after clamping"

    if (new_w * img_w) < min_box_pixels or (new_h * img_h) < min_box_pixels:
        return (
            False,
            None,
            f"Box smaller than {min_box_pixels}px ({new_w*img_w:.2f}x{new_h*img_h:.2f}px)",
        )

    new_xc = (x1 + x2) / 2.0
    new_yc = (y1 + y2) / 2.0
    return True, (new_xc, new_yc, new_w, new_h), "ok"


def convert_yolo_txt(
    txt_files: list[Path],
    images_by_stem: dict[str, Path],
    output_labels_dir: Path,
    class_names: list[str],
    min_box_pixels: float = 1.0,
) -> dict[str, Any]:
    """Validate and standardize YOLO TXT annotations into output_labels_dir."""
    output_labels_dir.mkdir(parents=True, exist_ok=True)
    stats = {
        "source_format": "YOLO_TXT",
        "files_processed": 0,
        "files_skipped_no_image": 0,
        "total_boxes_read": 0,
        "valid_boxes_written": 0,
        "clamped_boxes": 0,
        "dropped_boxes": 0,
        "dropped_details": [],
        "class_counts": Counter(),
    }

    for txt_path in tqdm(txt_files, desc="Validating/converting YOLO TXT", unit="file"):
        stem = txt_path.stem
        img_path = images_by_stem.get(stem)
        if img_path is None:
            stats["files_skipped_no_image"] += 1
            continue

        with Image.open(img_path) as im:
            im = ImageOps.exif_transpose(im)
            img_w, img_h = im.size

        lines = [
            ln.strip()
            for ln in txt_path.read_text(encoding="utf-8", errors="replace").splitlines()
            if ln.strip()
        ]

        valid_lines: list[str] = []
        for line_idx, line in enumerate(lines, start=1):
            parts = line.split()
            if len(parts) != 5:
                stats["dropped_boxes"] += 1
                stats["dropped_details"].append(
                    {"file": txt_path.name, "line": line_idx, "reason": "Malformed column count"}
                )
                continue
            try:
                cls_id = int(float(parts[0]))
                xc, yc, w, h = (float(x) for x in parts[1:])
            except ValueError as exc:
                stats["dropped_boxes"] += 1
                stats["dropped_details"].append(
                    {"file": txt_path.name, "line": line_idx, "reason": str(exc)}
                )
                continue

            stats["total_boxes_read"] += 1
            if cls_id < 0 or (class_names and cls_id >= len(class_names)):
                stats["dropped_boxes"] += 1
                stats["dropped_details"].append(
                    {"file": txt_path.name, "line": line_idx, "reason": f"Invalid class_id {cls_id}"}
                )
                continue

            ok, norm_box, reason = clamp_and_validate_yolo_box(
                xc, yc, w, h, img_w, img_h, min_box_pixels=min_box_pixels
            )
            if not ok or norm_box is None:
                stats["dropped_boxes"] += 1
                stats["dropped_details"].append(
                    {"file": txt_path.name, "line": line_idx, "reason": reason}
                )
                continue

            nxc, nyc, nw, nh = norm_box
            if any(abs(a - b) > 1e-6 for a, b in zip((xc, yc, w, h), norm_box)):
                stats["clamped_boxes"] += 1

            valid_lines.append(f"{cls_id} {nxc:.6f} {nyc:.6f} {nw:.6f} {nh:.6f}")
            stats["valid_boxes_written"] += 1
            stats["class_counts"][cls_id] += 1

        out_txt = output_labels_dir / f"{stem}.txt"
        out_txt.write_text("\n".join(valid_lines) + ("\n" if valid_lines else ""), encoding="utf-8")
        stats["files_processed"] += 1

    stats["class_counts"] = {str(k): v for k, v in sorted(stats["class_counts"].items())}
    return stats


def convert_coco_json(
    json_path: Path,
    images_by_stem: dict[str, Path],
    output_labels_dir: Path,
    min_box_pixels: float = 1.0,
) -> tuple[list[str], dict[str, Any]]:
    """Convert COCO JSON annotations to normalized YOLO TXT files."""
    output_labels_dir.mkdir(parents=True, exist_ok=True)
    data = json.loads(json_path.read_text(encoding="utf-8"))
    cats = sorted(data["categories"], key=lambda c: c["id"])
    cat_id_to_yolo = {c["id"]: idx for idx, c in enumerate(cats)}
    class_names = [c["name"] for c in cats]

    img_info = {img["id"]: img for img in data["images"]}
    anns_by_img: dict[int, list[dict[str, Any]]] = {img_id: [] for img_id in img_info}
    for ann in data["annotations"]:
        if ann.get("iscrowd", 0) == 1:
            continue
        anns_by_img.setdefault(ann["image_id"], []).append(ann)

    stats = {
        "source_format": "COCO_JSON",
        "files_processed": 0,
        "total_boxes_read": 0,
        "valid_boxes_written": 0,
        "dropped_boxes": 0,
        "class_counts": Counter(),
    }

    for img_id, info in tqdm(img_info.items(), desc="Converting COCO JSON", unit="img"):
        stem = Path(info["file_name"]).stem
        if stem not in images_by_stem:
            continue
        w_img, h_img = int(info["width"]), int(info["height"])
        lines: list[str] = []
        for ann in anns_by_img.get(img_id, []):
            stats["total_boxes_read"] += 1
            x, y, bw, bh = ann["bbox"]
            yolo_id = cat_id_to_yolo[ann["category_id"]]
            xc = (x + bw / 2.0) / w_img
            yc = (y + bh / 2.0) / h_img
            nw = bw / w_img
            nh = bh / h_img
            ok, norm_box, _ = clamp_and_validate_yolo_box(
                xc, yc, nw, nh, w_img, h_img, min_box_pixels=min_box_pixels
            )
            if not ok or norm_box is None:
                stats["dropped_boxes"] += 1
                continue
            nxc, nyc, nw2, nh2 = norm_box
            lines.append(f"{yolo_id} {nxc:.6f} {nyc:.6f} {nw2:.6f} {nh2:.6f}")
            stats["valid_boxes_written"] += 1
            stats["class_counts"][yolo_id] += 1

        (output_labels_dir / f"{stem}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
        )
        stats["files_processed"] += 1

    stats["class_counts"] = {str(k): v for k, v in sorted(stats["class_counts"].items())}
    return class_names, stats


def convert_pascal_voc_xml(
    xml_files: list[Path],
    output_labels_dir: Path,
    initial_classes: list[str],
    min_box_pixels: float = 1.0,
) -> tuple[list[str], dict[str, Any]]:
    """Convert Pascal VOC XML annotations to normalized YOLO TXT files."""
    output_labels_dir.mkdir(parents=True, exist_ok=True)
    class_to_id = {name: idx for idx, name in enumerate(initial_classes)}
    stats = {
        "source_format": "PASCAL_VOC_XML",
        "files_processed": 0,
        "total_boxes_read": 0,
        "valid_boxes_written": 0,
        "dropped_boxes": 0,
        "class_counts": Counter(),
    }

    for xml_path in tqdm(xml_files, desc="Converting Pascal VOC XML", unit="file"):
        root = ET.parse(xml_path).getroot()
        size = root.find("size")
        if size is None:
            continue
        w_img = int(float(size.findtext("width", "0")))
        h_img = int(float(size.findtext("height", "0")))
        lines: list[str] = []
        for obj in root.findall("object"):
            name = (obj.findtext("name") or "").strip()
            if not name:
                continue
            if name not in class_to_id:
                class_to_id[name] = len(class_to_id)
            cls_id = class_to_id[name]
            bnd = obj.find("bndbox")
            if bnd is None:
                continue
            stats["total_boxes_read"] += 1
            xmin = float(bnd.findtext("xmin", "0"))
            ymin = float(bnd.findtext("ymin", "0"))
            xmax = float(bnd.findtext("xmax", "0"))
            ymax = float(bnd.findtext("ymax", "0"))
            xc = ((xmin + xmax) / 2.0) / w_img
            yc = ((ymin + ymax) / 2.0) / h_img
            nw = (xmax - xmin) / w_img
            nh = (ymax - ymin) / h_img
            ok, norm_box, _ = clamp_and_validate_yolo_box(
                xc, yc, nw, nh, w_img, h_img, min_box_pixels=min_box_pixels
            )
            if not ok or norm_box is None:
                stats["dropped_boxes"] += 1
                continue
            nxc, nyc, nw2, nh2 = norm_box
            lines.append(f"{cls_id} {nxc:.6f} {nyc:.6f} {nw2:.6f} {nh2:.6f}")
            stats["valid_boxes_written"] += 1
            stats["class_counts"][cls_id] += 1

        (output_labels_dir / f"{xml_path.stem}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
        )
        stats["files_processed"] += 1

    ordered_classes = [k for k, _ in sorted(class_to_id.items(), key=lambda kv: kv[1])]
    stats["class_counts"] = {str(k): v for k, v in sorted(stats["class_counts"].items())}
    return ordered_classes, stats


def run_conversion(
    input_dir: Path,
    output_dir: Path,
    report_dir: Path,
    min_box_pixels: float = 1.0,
) -> dict[str, Any]:
    """Run format detection, annotation conversion/validation, and save report."""
    images_by_stem = find_images_map(input_dir)
    ann_format, class_names, _, ann_files = detect_classes_and_format(input_dir)
    output_labels_dir = output_dir / "labels"

    logger.info("Detected annotation format: %s | Classes: %s", ann_format, class_names)

    if ann_format == "YOLO_TXT":
        stats = convert_yolo_txt(
            ann_files, images_by_stem, output_labels_dir, class_names, min_box_pixels
        )
    elif ann_format == "COCO_JSON":
        class_names, stats = convert_coco_json(
            ann_files[0], images_by_stem, output_labels_dir, min_box_pixels
        )
    elif ann_format == "PASCAL_VOC_XML":
        class_names, stats = convert_pascal_voc_xml(
            ann_files, output_labels_dir, class_names, min_box_pixels
        )
    else:
        raise ValueError(f"Unsupported format: {ann_format}")

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "classes.txt").write_text("\n".join(class_names) + "\n", encoding="utf-8")

    summary = {
        "input_dir": str(input_dir),
        "output_labels_dir": str(output_labels_dir),
        "class_names": class_names,
        **stats,
    }

    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "annotation_conversion_report.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    logger.info(
        "Annotation conversion complete: %d files, %d valid boxes, %d dropped",
        stats["files_processed"],
        stats["valid_boxes_written"],
        stats["dropped_boxes"],
    )
    return summary


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Validate and convert TUD-GV annotations into normalized YOLO TXT format."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=project_root / "dataset" / "original",
        help="Input original dataset directory",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "dataset" / "processed",
        help="Output processed dataset directory",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=project_root / "results",
        help="Output directory for conversion report",
    )
    parser.add_argument(
        "--min-box-pixels",
        type=float,
        default=1.0,
        help="Minimum bounding box width/height in pixels (default: 1.0)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        summary = run_conversion(
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            report_dir=args.report_dir,
            min_box_pixels=args.min_box_pixels,
        )
        print(json.dumps(summary, indent=2))
        return 0
    except Exception as exc:
        logger.exception("Annotation conversion failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
