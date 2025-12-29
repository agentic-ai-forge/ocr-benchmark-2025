#!/usr/bin/env python3
"""
Run PaddleOCR on benchmark samples with retry logic and GPU diagnostics.

Usage:
    python scripts/run_paddleocr.py sroie
    python scripts/run_paddleocr.py funsd
    python scripts/run_paddleocr.py sroie 000 001 002  # Specific samples

Features:
    - Automatic retry on transient failures (20% failure rate observed)
    - GPU memory diagnostics when failures occur
    - Optional interactive mode to kill GPU processes
"""

import subprocess
import sys
import time
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from ocr_benchmark_2025.datasets import DATASETS

BASE = Path(__file__).parent.parent


def get_gpu_memory_usage() -> str:
    """Get GPU memory usage via nvidia-smi."""
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,process_name,used_memory",
                "--format=csv,noheader",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip()
        return "No GPU processes found"
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return "nvidia-smi not available"


def is_transient_failure(text: str, min_length: int = 50) -> bool:
    """Detect transient OCR failures (very short output for full documents).

    Transient failures produce output like "n a o t o e e e..." instead of
    actual document text. These are fixed by simply re-running OCR.
    """
    return len(text) < min_length


def run_ocr_with_retry(
    ocr,
    image_path: str,
    max_retries: int = 2,
    interactive: bool = False,
) -> list[str]:
    """Run PaddleOCR with retry logic for transient failures.

    Args:
        ocr: PaddleOCR instance
        image_path: Path to image file
        max_retries: Number of retries on transient failure
        interactive: If True, prompt to kill GPU processes on failure
    """
    for attempt in range(max_retries + 1):
        try:
            result = ocr.predict(image_path)

            # Extract text from PaddleOCR v5 result
            lines = []
            if result and result[0]:
                ocr_result = result[0]
                if "rec_texts" in ocr_result:
                    lines = ocr_result["rec_texts"]
                else:
                    # Fallback for older format
                    for item in ocr_result:
                        if item and len(item) >= 2:
                            text = item[1][0] if isinstance(item[1], tuple) else item[1]
                            lines.append(text)

            text = "\n".join(lines)

            # Check for transient failure
            if is_transient_failure(text):
                if attempt < max_retries:
                    print(
                        f"    Transient failure detected (attempt {attempt + 1}/{max_retries + 1})"
                    )
                    print(f"    GPU memory usage:\n{get_gpu_memory_usage()}")

                    if interactive:
                        response = input("    Kill GPU processes? [y/N]: ").strip().lower()
                        if response == "y":
                            # Could implement process killing here
                            print("    (Process killing not implemented - retry only)")

                    time.sleep(1)
                    continue

            return lines

        except Exception as e:
            print(f"    Error: {e}")
            if attempt < max_retries:
                print(f"    Retrying... (attempt {attempt + 1}/{max_retries + 1})")
                time.sleep(1)
            else:
                raise

    return []


def run_ocr(dataset: str, samples: list[str], interactive: bool = False):
    """Run PaddleOCR on specified samples."""
    print("Loading PaddleOCR models (this takes 30-60 seconds)...")
    from paddleocr import PaddleOCR

    ocr = PaddleOCR(lang="en")
    print("Models loaded!")

    samples_dir = BASE / f"datasets/{dataset}/samples"
    results_dir = BASE / f"results/paddleocr/{dataset}"
    results_dir.mkdir(parents=True, exist_ok=True)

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
            lines = run_ocr_with_retry(ocr, str(img_path), interactive=interactive)

            output_path = results_dir / f"{sample_id}.txt"
            output_path.write_text("\n".join(lines), encoding="utf-8")
            print(f"  Wrote {len(lines)} lines to {output_path}")
        except Exception as e:
            print(f"  Failed after retries: {e}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run PaddleOCR on benchmark samples")
    parser.add_argument("dataset", choices=list(DATASETS.keys()), help="Dataset to process")
    parser.add_argument("samples", nargs="*", help="Specific sample IDs (optional)")
    parser.add_argument(
        "--interactive",
        "-i",
        action="store_true",
        help="Prompt to kill GPU processes on failure",
    )
    args = parser.parse_args()

    samples = args.samples if args.samples else DATASETS[args.dataset]
    run_ocr(args.dataset, samples, interactive=args.interactive)

    print("\nDone!")
