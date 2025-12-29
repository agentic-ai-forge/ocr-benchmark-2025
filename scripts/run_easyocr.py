#!/usr/bin/env python3
"""
Run EasyOCR on benchmark samples.

Usage:
    python scripts/run_easyocr.py sroie
    python scripts/run_easyocr.py funsd
    python scripts/run_easyocr.py sroie 000 001 002  # Specific samples
"""

import sys
from pathlib import Path

try:
    import easyocr
except ImportError:
    print("EasyOCR not installed. Install with: pip install easyocr")
    sys.exit(1)

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from ocr_benchmark_2025.datasets import DATASETS

BASE = Path(__file__).parent.parent


def run_ocr(dataset: str, samples: list[str]):
    """Run EasyOCR on specified samples."""
    samples_dir = BASE / f"datasets/{dataset}/samples"
    results_dir = BASE / f"results/imagesorcery/{dataset}"
    results_dir.mkdir(parents=True, exist_ok=True)

    print("Loading EasyOCR model (this takes 30-60 seconds)...")
    reader = easyocr.Reader(["en"], gpu=True)
    print("Model loaded!")

    for sample_id in samples:
        # Try common extensions
        img_path = None
        for ext in [".png", ".jpg", ".jpeg"]:
            candidate = samples_dir / f"{sample_id}{ext}"
            if candidate.exists():
                img_path = candidate
                break

        if not img_path:
            print(f"Image not found for {sample_id}")
            continue

        print(f"Processing {sample_id}...")
        try:
            results = reader.readtext(str(img_path))
            lines = [text for _, text, _ in results]

            output_path = results_dir / f"{sample_id}.txt"
            output_path.write_text("\n".join(lines), encoding="utf-8")
            print(f"  Wrote {len(lines)} lines to {output_path}")
        except Exception as e:
            print(f"  Error: {e}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run EasyOCR on benchmark samples")
    parser.add_argument("dataset", choices=list(DATASETS.keys()), help="Dataset to process")
    parser.add_argument("samples", nargs="*", help="Specific sample IDs (optional)")
    args = parser.parse_args()

    samples = args.samples if args.samples else DATASETS[args.dataset]
    run_ocr(args.dataset, samples)

    print("\nDone!")
