"""Download and extract the TUD-GV Floating Litter Detection Dataset from Zenodo.

Usage:
    python scripts/download_dataset.py
    python scripts/download_dataset.py --record-id 13730228 --output-dir dataset/original
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import zipfile
from pathlib import Path
from typing import Any

import requests
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

DEFAULT_RECORD_ID = "13730228"
ZENODO_API_URL = "https://zenodo.org/api/records/{record_id}"


def fetch_zenodo_metadata(record_id: str, timeout: int = 30) -> dict[str, Any]:
    """Fetch record metadata from Zenodo REST API."""
    url = ZENODO_API_URL.format(record_id=record_id)
    logger.info("Fetching Zenodo record metadata from %s", url)
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def compute_md5(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute MD5 hex digest of a local file."""
    hasher = hashlib.md5()
    with file_path.open("rb") as f:
        while chunk := f.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def verify_checksum(file_path: Path, expected_checksum: str) -> bool:
    """Verify file integrity against Zenodo checksum string (e.g., 'md5:<hex>')."""
    if not expected_checksum:
        return True
    algo, _, expected_hex = expected_checksum.partition(":")
    if algo.lower() != "md5":
        logger.warning("Unsupported checksum algorithm '%s'; skipping check.", algo)
        return True
    actual_hex = compute_md5(file_path)
    if actual_hex.lower() != expected_hex.lower():
        logger.error(
            "Checksum mismatch for %s: expected %s, got %s",
            file_path.name,
            expected_hex,
            actual_hex,
        )
        return False
    logger.info("Verified MD5 checksum for %s (%s)", file_path.name, actual_hex)
    return True


def download_file(
    url: str,
    dest_path: Path,
    expected_size: int | None = None,
    expected_checksum: str = "",
    force: bool = False,
    chunk_size: int = 1024 * 1024,
) -> Path:
    """Stream-download a file with progress bar and checksum verification."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    if dest_path.exists() and not force:
        size_ok = expected_size is None or dest_path.stat().st_size == expected_size
        if size_ok and verify_checksum(dest_path, expected_checksum):
            logger.info("Using existing verified file: %s", dest_path)
            return dest_path
        logger.warning("Existing file %s failed validation; re-downloading.", dest_path)

    temp_path = dest_path.with_suffix(dest_path.suffix + ".part")
    resume_pos = temp_path.stat().st_size if (temp_path.exists() and not force) else 0

    headers: dict[str, str] = {}
    mode = "wb"
    if resume_pos > 0:
        headers["Range"] = f"bytes={resume_pos}-"
        mode = "ab"
        logger.info("Resuming download of %s from byte %d", dest_path.name, resume_pos)

    with requests.get(url, headers=headers, stream=True, timeout=60) as resp:
        if resp.status_code == 416:
            # Range not satisfiable; restart cleanly
            resume_pos = 0
            mode = "wb"
            resp.close()
            resp = requests.get(url, stream=True, timeout=60)
        resp.raise_for_status()

        if resp.status_code == 200 and resume_pos > 0:
            # Server ignored Range header; overwrite from start
            resume_pos = 0
            mode = "wb"

        total_bytes = expected_size
        if total_bytes is None and "Content-Length" in resp.headers:
            total_bytes = int(resp.headers["Content-Length"]) + resume_pos

        with (
            temp_path.open(mode) as f,
            tqdm(
                total=total_bytes,
                initial=resume_pos,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                desc=dest_path.name,
            ) as pbar,
        ):
            for chunk in resp.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))

    temp_path.replace(dest_path)

    if not verify_checksum(dest_path, expected_checksum):
        raise RuntimeError(f"Checksum verification failed after downloading {dest_path}")

    return dest_path


def safe_extract_zip(zip_path: Path, extract_dir: Path) -> list[Path]:
    """Safely extract a zip archive while guarding against Zip Slip."""
    extract_dir.mkdir(parents=True, exist_ok=True)
    extracted_paths: list[Path] = []
    resolved_root = extract_dir.resolve()

    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.infolist()
        for member in tqdm(members, desc=f"Extracting {zip_path.name}", unit="file"):
            target_path = (extract_dir / member.filename).resolve()
            if not str(target_path).startswith(str(resolved_root)):
                raise RuntimeError(f"Unsafe zip path detected: {member.filename}")
            if member.is_dir():
                target_path.mkdir(parents=True, exist_ok=True)
            else:
                target_path.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member, "r") as src, target_path.open("wb") as dst:
                    dst.write(src.read())
                extracted_paths.append(target_path)

    return extracted_paths


def download_and_extract(
    record_id: str,
    output_dir: Path,
    skip_extract: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    """Download all files from Zenodo record and extract archives into output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    archives_dir = output_dir / "archives"
    archives_dir.mkdir(parents=True, exist_ok=True)

    metadata = fetch_zenodo_metadata(record_id)
    metadata_path = output_dir / "zenodo_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    files = metadata.get("files", [])
    if not files:
        raise RuntimeError(f"No files found in Zenodo record {record_id}")

    downloaded_files: list[Path] = []
    for file_info in files:
        filename = file_info["key"]
        file_url = file_info["links"]["self"]
        file_size = file_info.get("size")
        checksum = file_info.get("checksum", "")

        if filename.lower().endswith(".zip"):
            dest = archives_dir / filename
        else:
            dest = output_dir / filename

        logger.info(
            "Processing %s (%.2f MB)",
            filename,
            (file_size or 0) / (1024 * 1024),
        )
        downloaded = download_file(
            url=file_url,
            dest_path=dest,
            expected_size=file_size,
            expected_checksum=checksum,
            force=force,
        )
        downloaded_files.append(downloaded)

        if not skip_extract and downloaded.suffix.lower() == ".zip":
            # Extract into a clean subfolder named after the zip stem if the zip
            # doesn't already wrap its contents in a single directory.
            with zipfile.ZipFile(downloaded, "r") as zf:
                top_levels = {
                    Path(name).parts[0]
                    for name in zf.namelist()
                    if name and not name.startswith("__MACOSX")
                }
            if len(top_levels) == 1:
                target_extract_dir = output_dir
            else:
                target_extract_dir = output_dir / downloaded.stem
            logger.info("Extracting %s -> %s", downloaded.name, target_extract_dir)
            extracted = safe_extract_zip(downloaded, target_extract_dir)
            logger.info("Extracted %d files from %s", len(extracted), downloaded.name)

    return {
        "record_id": record_id,
        "title": metadata.get("metadata", {}).get("title"),
        "output_dir": str(output_dir),
        "downloaded_files": [str(p) for p in downloaded_files],
    }


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Download and extract the TUD-GV Floating Litter Detection dataset from Zenodo."
    )
    parser.add_argument(
        "--record-id",
        type=str,
        default=DEFAULT_RECORD_ID,
        help=f"Zenodo record ID (default: {DEFAULT_RECORD_ID})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "dataset" / "original",
        help="Destination directory for original dataset (default: dataset/original)",
    )
    parser.add_argument(
        "--skip-extract",
        action="store_true",
        help="Only download files without extracting zip archives",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-download even if verified files already exist",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        summary = download_and_extract(
            record_id=args.record_id,
            output_dir=args.output_dir,
            skip_extract=args.skip_extract,
            force=args.force,
        )
        logger.info("Dataset download completed successfully: %s", summary["title"])
        return 0
    except Exception as exc:
        logger.exception("Dataset download failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
