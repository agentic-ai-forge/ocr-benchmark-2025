#!/usr/bin/env python3
"""
Prepare SROIE and FUNSD datasets with 25 samples each.

Requires manual download of datasets due to licensing restrictions.

Usage:
    python scripts/prepare_datasets.py
"""

import json
import shutil
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from ocr_benchmark_2025.config import settings


def extract_sroie_gt(gt_path: Path) -> str:
    """Extract text from SROIE format (bbox + text)."""
    lines = []
    with gt_path.open(encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) >= 9:
                text = ",".join(parts[8:])
                lines.append(text)
    return "\n".join(lines)


def extract_funsd_gt(json_path: Path) -> str:
    """Extract text from FUNSD JSON format.

    Groups words into lines by sorting semantic entities by vertical position (y1).
    """
    with json_path.open(encoding="utf-8") as f:
        data = json.load(f)

    # FUNSD entities in 'form' have a 'box' [x1, y1, x2, y2]
    entities = []
    for item in data.get("form", []):
        text = item.get("text", "").strip()
        box = item.get("box", [])
        if text and len(box) == 4:
            entities.append({"text": text, "y1": box[1], "x1": box[0]})

    # Sort by Y position (line by line), then X position (left to right)
    # We use a small epsilon for Y to handle slightly misaligned words in the same line
    entities.sort(key=lambda e: (e["y1"] // 5, e["x1"]))

    return "\n".join([e["text"] for e in entities])


def prepare_sroie():
    """Prepare SROIE dataset with 25 samples."""
    print(f"\n=== Preparing SROIE ({settings.SROIE_SAMPLE_COUNT} samples) ===")

    # Check if we have samples already
    settings.SROIE_SAMPLES_PATH.mkdir(parents=True, exist_ok=True)
    existing = {p.stem.replace("_gt", "") for p in settings.SROIE_SAMPLES_PATH.glob("*_gt.txt")}

    if len(existing) >= settings.SROIE_SAMPLE_COUNT:
        print(f"Already have {len(existing)} samples.")
        return sorted(existing)[: settings.SROIE_SAMPLE_COUNT]

    # Check for local full dataset
    # We check for the 'images' subdirectory to ensure it's not just an empty folder
    local_img_dir = settings.SROIE_FULL_PATH / "images"
    if not local_img_dir.exists() or not any(local_img_dir.iterdir()):
        print(f"Error: Local SROIE dataset not found at {settings.SROIE_FULL_PATH}")
        print("Action Required: Manual Download")
        print("1. Go to https://rrc.cvc.uab.es/?ch=13 (Task 1)")
        print("2. Register/Login and accept the license.")
        print("3. Download the dataset.")
        print(f"4. Extract to: {settings.SROIE_FULL_PATH}")
        print("   Expected structure: datasets/sroie_full/images/000.jpg")
        return []

    # Process local dataset
    print(f"Processing local dataset from {settings.SROIE_FULL_PATH}")
    available = [p.stem for p in (settings.SROIE_FULL_PATH / "images").glob("*.jpg")]
    # Sort by the numeric part of the ID if possible
    available.sort(
        key=lambda x: int("".join(filter(str.isdigit, x))) if any(c.isdigit() for c in x) else x
    )

    added = 0
    for raw_id in available:
        # Create standard ID (ensure sroie_ prefix)
        sample_id = raw_id if raw_id.startswith("sroie_") else f"sroie_{raw_id}"

        if sample_id in existing or added >= settings.SROIE_SAMPLE_COUNT:
            continue

        src_img = settings.SROIE_FULL_PATH / f"images/{raw_id}.jpg"
        dst_img = settings.SROIE_SAMPLES_PATH / f"{sample_id}.jpg"

        if not src_img.exists():
            continue

        shutil.copy(src_img, dst_img)

        gt_path = settings.SROIE_FULL_PATH / f"ground_truth/{raw_id}.txt"
        if gt_path.exists():
            gt_text = extract_sroie_gt(gt_path)
            sample_gt_path = settings.SROIE_SAMPLES_PATH / f"{sample_id}_gt.txt"
            sample_gt_path.write_text(gt_text, encoding="utf-8")
            print(f"  Added {sample_id} ({len(gt_text)} chars)")
            added += 1

    final_samples = sorted(
        [p.stem.replace("_gt", "") for p in settings.SROIE_SAMPLES_PATH.glob("*_gt.txt")]
    )
    print(f"Total SROIE samples: {len(final_samples)}")
    return final_samples[: settings.SROIE_SAMPLE_COUNT]


def prepare_funsd():
    """Prepare FUNSD dataset with 25 samples."""
    print(f"\n=== Preparing FUNSD ({settings.FUNSD_SAMPLE_COUNT} samples) ===")

    # Check if we have samples already
    settings.FUNSD_SAMPLES_PATH.mkdir(parents=True, exist_ok=True)
    existing = {p.stem.replace("_gt", "") for p in settings.FUNSD_SAMPLES_PATH.glob("*_gt.txt")}

    if len(existing) >= settings.FUNSD_SAMPLE_COUNT:
        print(f"Already have {len(existing)} samples.")
        return sorted(existing)[: settings.FUNSD_SAMPLE_COUNT]

    # Check for local full dataset
    if not settings.FUNSD_FULL_PATH.exists():
        print(f"Error: FUNSD dataset not found at {settings.FUNSD_FULL_PATH}")
        print("Action Required: Manual Download")
        print("1. Go to https://guillaumejaume.github.io/FUNSD/download/")
        print("2. Read and agree to the license.")
        print("3. Download the dataset.")
        print(f"4. Extract to: {settings.FUNSD_FULL_PATH}")
        return []

    settings.FUNSD_SAMPLES_PATH.mkdir(parents=True, exist_ok=True)

    needed = settings.FUNSD_SAMPLE_COUNT - len(existing)

    available = [p.stem for p in (settings.FUNSD_FULL_PATH / "images").glob("*.png")]
    # Sort numerically where possible, otherwise alphabetically
    available.sort(key=lambda x: (int(x), "") if x.isdigit() else (float("inf"), x))

    added = 0
    for sample_id in available:
        if sample_id in existing or added >= needed:
            continue

        src_img = settings.FUNSD_FULL_PATH / f"images/{sample_id}.png"
        dst_img = settings.FUNSD_SAMPLES_PATH / f"{sample_id}.png"
        if not src_img.exists():
            continue

        shutil.copy(src_img, dst_img)

        json_path = settings.FUNSD_FULL_PATH / f"annotations/{sample_id}.json"
        if json_path.exists():
            gt_text = extract_funsd_gt(json_path)
            gt_path = settings.FUNSD_SAMPLES_PATH / f"{sample_id}_gt.txt"
            gt_path.write_text(gt_text, encoding="utf-8")
            print(f"  Added {sample_id} ({len(gt_text)} chars)")
            added += 1

    final_samples = sorted(
        [p.stem.replace("_gt", "") for p in settings.FUNSD_SAMPLES_PATH.glob("*_gt.txt")]
    )
    print(f"Total FUNSD samples: {len(final_samples)}")
    return final_samples[: settings.FUNSD_SAMPLE_COUNT]


if __name__ == "__main__":
    sroie_samples = prepare_sroie()
    funsd_samples = prepare_funsd()

    print("\n=== Summary ===")
    print(f"SROIE: {len(sroie_samples)} samples")
    print(f"FUNSD: {len(funsd_samples)} samples")
    print(f"Total: {len(sroie_samples) + len(funsd_samples)} samples")
