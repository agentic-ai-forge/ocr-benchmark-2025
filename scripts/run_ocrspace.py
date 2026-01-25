#!/usr/bin/env python3
"""
Run OCR.space on benchmark samples.

Usage:
    export OCR_SPACE_API_KEY=your_api_key
    python scripts/run_ocrspace.py sroie
    python scripts/run_ocrspace.py funsd
    python scripts/run_ocrspace.py all

Get your API key at: https://ocr.space/ocrapi
"""

import argparse
import sys
import time
from pathlib import Path

import requests

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from ocr_benchmark_2025.config import settings
from ocr_benchmark_2025.datasets import DATASETS


def ocr_file(file_path: Path, api_key: str) -> str:
    """Call OCR.space API on a file."""
    url = "https://api.ocr.space/parse/image"

    with file_path.open("rb") as f:
        response = requests.post(
            url,
            files={"file": f},
            data={"apikey": api_key, "language": "eng"},
            timeout=60,
        )

    result = response.json()
    if result.get("IsErroredOnProcessing"):
        raise Exception(result.get("ErrorMessage", "Unknown error"))

    parsed = result.get("ParsedResults", [])
    if parsed:
        return parsed[0].get("ParsedText", "")
    return ""


def run_ocr(dataset: str, samples: list[str], api_key: str):
    """Run OCR.space on specified samples."""
    samples_dir = settings.DATA_DIR / f"{dataset}/samples"
    results_dir = settings.RESULTS_DIR / f"ocrspace/{dataset}"
    results_dir.mkdir(parents=True, exist_ok=True)

    # Get existing results
    existing = {p.stem for p in results_dir.glob("*.txt")}
    to_process = [s for s in samples if s not in existing]

    print(f"\n{dataset.upper()}: {len(to_process)} samples to process ({len(existing)} existing)")

    for sample_id in to_process:
        # Find image file
        img_path = None
        for ext in [".jpg", ".png", ".jpeg"]:
            candidate = samples_dir / f"{sample_id}{ext}"
            if candidate.exists():
                img_path = candidate
                break

        if not img_path:
            print(f"  Image not found for {sample_id}")
            continue

        print(f"  Processing {sample_id}...")
        try:
            text = ocr_file(img_path, api_key)
            out_path = results_dir / f"{sample_id}.txt"
            out_path.write_text(text, encoding="utf-8")
            print(f"    Wrote {len(text)} chars")

            # Rate limit: free tier allows ~500/day
            time.sleep(1.5)
        except Exception as e:
            print(f"    Error: {e}")


def main():
    parser = argparse.ArgumentParser(
        description="Run OCR.space on benchmark samples",
        epilog="Get your API key at: https://ocr.space/ocrapi",
    )
    parser.add_argument(
        "dataset",
        choices=["sroie", "funsd", "all"],
        nargs="?",
        default="sroie",
        help="Dataset to process (default: sroie)",
    )
    args = parser.parse_args()

    api_key = settings.OCR_SPACE_API_KEY
    if not api_key:
        print("Error: Set OCR_SPACE_API_KEY environment variable (or in .env)")
        print("Get your API key at: https://ocr.space/ocrapi")
        sys.exit(1)

    if args.dataset == "all":
        for ds in DATASETS:
            run_ocr(ds, DATASETS[ds], api_key)
    else:
        run_ocr(args.dataset, DATASETS[args.dataset], api_key)

    print("\nDone!")


if __name__ == "__main__":
    main()
