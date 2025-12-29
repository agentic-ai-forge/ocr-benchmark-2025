#!/usr/bin/env python3
"""
Prepare SROIE and FUNSD datasets with 25 samples each.

Before running this script, download the datasets:

SROIE (ICDAR 2019):
    https://rrc.cvc.uab.es/?ch=13
    Extract to: datasets/sroie_full/data/

FUNSD:
    https://guillaumejaume.github.io/FUNSD/
    Extract to: datasets/funsd_full/dataset/

Usage:
    python scripts/prepare_datasets.py
"""

import json
import shutil
from pathlib import Path

BASE = Path(__file__).parent.parent

# SROIE configuration
SROIE_FULL = BASE / "datasets/sroie_full/data"
SROIE_SAMPLES = BASE / "datasets/sroie/samples"
SROIE_COUNT = 25

# FUNSD configuration
FUNSD_FULL = BASE / "datasets/funsd_full/dataset/testing_data"
FUNSD_SAMPLES = BASE / "datasets/funsd/samples"
FUNSD_COUNT = 25


def extract_sroie_gt(csv_path: Path) -> str:
    """Extract text from SROIE CSV format (bbox + text)."""
    lines = []
    with csv_path.open(encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) >= 9:
                text = ",".join(parts[8:])
                lines.append(text)
    return "\n".join(lines)


def extract_funsd_gt(json_path: Path) -> str:
    """Extract text from FUNSD JSON format."""
    with json_path.open(encoding="utf-8") as f:
        data = json.load(f)

    words = []
    for item in data.get("form", []):
        for word_info in item.get("words", []):
            text = word_info.get("text", "")
            if text:
                words.append(text)

    return "\n".join(words)


def prepare_sroie():
    """Prepare SROIE dataset with 25 samples."""
    print(f"\n=== Preparing SROIE ({SROIE_COUNT} samples) ===")

    if not SROIE_FULL.exists():
        print(f"Error: SROIE dataset not found at {SROIE_FULL}")
        print("Download from: https://rrc.cvc.uab.es/?ch=13")
        return []

    SROIE_SAMPLES.mkdir(parents=True, exist_ok=True)

    existing = {p.stem.replace("_gt", "") for p in SROIE_SAMPLES.glob("*_gt.txt")}
    print(f"Existing samples: {len(existing)}")

    needed = SROIE_COUNT - len(existing)
    if needed <= 0:
        print(f"Already have {len(existing)} samples")
        return sorted(existing)[:SROIE_COUNT]

    available = sorted([p.stem for p in (SROIE_FULL / "img").glob("*.jpg")])

    added = 0
    for sample_id in available:
        if sample_id in existing or added >= needed:
            continue

        src_img = SROIE_FULL / f"img/{sample_id}.jpg"
        dst_img = SROIE_SAMPLES / f"{sample_id}.jpg"
        if not src_img.exists():
            continue

        shutil.copy(src_img, dst_img)

        csv_path = SROIE_FULL / f"box/{sample_id}.csv"
        if csv_path.exists():
            gt_text = extract_sroie_gt(csv_path)
            gt_path = SROIE_SAMPLES / f"{sample_id}_gt.txt"
            gt_path.write_text(gt_text, encoding="utf-8")
            print(f"  Added {sample_id} ({len(gt_text)} chars)")
            added += 1

    final_samples = sorted([p.stem.replace("_gt", "") for p in SROIE_SAMPLES.glob("*_gt.txt")])
    print(f"Total SROIE samples: {len(final_samples)}")
    return final_samples[:SROIE_COUNT]


def prepare_funsd():
    """Prepare FUNSD dataset with 25 samples."""
    print(f"\n=== Preparing FUNSD ({FUNSD_COUNT} samples) ===")

    if not FUNSD_FULL.exists():
        print(f"Error: FUNSD dataset not found at {FUNSD_FULL}")
        print("Download from: https://guillaumejaume.github.io/FUNSD/")
        return []

    FUNSD_SAMPLES.mkdir(parents=True, exist_ok=True)

    existing = {p.stem.replace("_gt", "") for p in FUNSD_SAMPLES.glob("*_gt.txt")}
    print(f"Existing samples: {len(existing)}")

    needed = FUNSD_COUNT - len(existing)
    if needed <= 0:
        print(f"Already have {len(existing)} samples")
        return sorted(existing)[:FUNSD_COUNT]

    available = sorted([p.stem for p in (FUNSD_FULL / "images").glob("*.png")])

    added = 0
    for sample_id in available:
        if sample_id in existing or added >= needed:
            continue

        src_img = FUNSD_FULL / f"images/{sample_id}.png"
        dst_img = FUNSD_SAMPLES / f"{sample_id}.png"
        if not src_img.exists():
            continue

        shutil.copy(src_img, dst_img)

        json_path = FUNSD_FULL / f"annotations/{sample_id}.json"
        if json_path.exists():
            gt_text = extract_funsd_gt(json_path)
            gt_path = FUNSD_SAMPLES / f"{sample_id}_gt.txt"
            gt_path.write_text(gt_text, encoding="utf-8")
            print(f"  Added {sample_id} ({len(gt_text)} chars)")
            added += 1

    final_samples = sorted([p.stem.replace("_gt", "") for p in FUNSD_SAMPLES.glob("*_gt.txt")])
    print(f"Total FUNSD samples: {len(final_samples)}")
    return final_samples[:FUNSD_COUNT]


if __name__ == "__main__":
    sroie_samples = prepare_sroie()
    funsd_samples = prepare_funsd()

    print("\n=== Summary ===")
    print(f"SROIE: {len(sroie_samples)} samples")
    print(f"FUNSD: {len(funsd_samples)} samples")
    print(f"Total: {len(sroie_samples) + len(funsd_samples)} samples")
