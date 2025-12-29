#!/usr/bin/env python3
"""
LLM-as-Judge evaluation for OCR quality.

Systematically evaluates OCR output against ground truth on three criteria:
1. Semantic Accuracy (1-5): Is the meaning preserved?
2. Data Extractability (1-5): Can structured fields be reliably extracted?
3. Readability (1-5): Is the output coherent and usable?

Usage:
    export ANTHROPIC_API_KEY=your_api_key
    python scripts/llm_judge.py --dataset sroie
    python scripts/llm_judge.py --dataset funsd
    python scripts/llm_judge.py --all

Alternative (without API key):
    If you have Claude Code with an active Anthropic plan, you can run the evaluation
    directly using subagents. Prompt Claude Code with:

        "Using the methodology and prompts from scripts/llm_judge.py, spawn subagents
        to evaluate each document in datasets/{sroie,funsd}/samples/. Compare ground
        truth (*_gt.txt) against OCR results in results/{paddleocr,imagesorcery,ocrspace}/
        and score on Semantic Accuracy, Data Extractability, and Readability (1-5)."

    This approach runs one subagent per sample, leveraging Claude Code's built-in
    conversation context rather than direct API calls.
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path

try:
    import anthropic
except ImportError:
    print("Error: anthropic package required. Install with: pip install anthropic")
    sys.exit(1)

BASE = Path(__file__).parent.parent

TOOLS = ["paddleocr", "imagesorcery", "ocrspace"]
TOOL_DISPLAY = {
    "paddleocr": "PaddleOCR",
    "imagesorcery": "EasyOCR",
    "ocrspace": "OCR.space",
}

JUDGE_PROMPT = """You are evaluating OCR (Optical Character Recognition) output quality.

## Ground Truth (Original Text)
```
{ground_truth}
```

## OCR Output
```
{ocr_output}
```

## Task
Score this OCR output on three criteria (1-5 scale, 5 is best):

1. **Semantic Accuracy**: Is the meaning of the original text preserved?
   - 5: Perfect or near-perfect meaning preservation
   - 4: Minor errors that don't affect understanding
   - 3: Some errors but main content is understandable
   - 2: Significant errors, only partial understanding possible
   - 1: Output is mostly meaningless or completely wrong

2. **Data Extractability**: Could structured data (names, numbers, dates, amounts) be reliably extracted?
   - 5: All key data fields are accurate and extractable
   - 4: Most data fields are accurate, minor issues
   - 3: Some data fields are accurate, some are wrong or missing
   - 2: Few data fields are extractable, many errors
   - 1: Data is too corrupted to extract reliably

3. **Readability**: Is the output coherent and usable by a human or downstream process?
   - 5: Clean, well-formatted, immediately usable
   - 4: Minor formatting issues but clearly readable
   - 3: Readable with effort, some cleanup needed
   - 2: Difficult to read, significant cleanup required
   - 1: Unreadable or requires complete reprocessing

Respond with ONLY a JSON object in this exact format:
{{"semantic": N, "extractability": N, "readability": N, "notes": "Brief explanation"}}
"""


def load_text(path: Path) -> str:
    """Load text from file."""
    return path.read_text(encoding="utf-8").strip()


def evaluate_sample(client: anthropic.Anthropic, ground_truth: str, ocr_output: str) -> dict:
    """Evaluate a single OCR output using Claude."""
    prompt = JUDGE_PROMPT.format(
        ground_truth=ground_truth[:2000],
        ocr_output=ocr_output[:2000],
    )

    try:
        response = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=200,
            messages=[{"role": "user", "content": prompt}],
        )
        result_text = response.content[0].text.strip()

        # Handle potential markdown code blocks with regex for robustness
        if "```" in result_text:
            match = re.search(r"```(?:json)?\s*(.*?)```", result_text, re.DOTALL)
            if match:
                result_text = match.group(1).strip()

        return json.loads(result_text)
    except json.JSONDecodeError as e:
        print(f"    Failed to parse LLM response: {e}")
        return {"semantic": 0, "extractability": 0, "readability": 0, "notes": f"Parse error: {e}"}
    except Exception as e:
        print(f"    Error: {e}")
        return {"semantic": 0, "extractability": 0, "readability": 0, "notes": f"Error: {e}"}


def evaluate_dataset(client: anthropic.Anthropic, dataset: str) -> dict:
    """Evaluate all samples in a dataset for all tools."""
    samples_dir = BASE / f"datasets/{dataset}/samples"
    results: dict = {}

    gt_files = sorted(samples_dir.glob("*_gt.txt"))
    print(f"\n{'=' * 60}")
    print(f"{dataset.upper()} EVALUATION ({len(gt_files)} samples)")
    print(f"{'=' * 60}")

    for tool in TOOLS:
        tool_dir = BASE / f"results/{tool}/{dataset}"
        if not tool_dir.exists():
            print(f"\n{TOOL_DISPLAY[tool]}: No results directory")
            continue

        print(f"\n{TOOL_DISPLAY[tool]}:")
        tool_scores = []

        for gt_path in gt_files:
            sample_id = gt_path.stem.replace("_gt", "")
            ocr_path = tool_dir / f"{sample_id}.txt"

            if not ocr_path.exists():
                print(f"  {sample_id}: Missing OCR output")
                continue

            gt_text = load_text(gt_path)
            ocr_text = load_text(ocr_path)

            print(f"  {sample_id}...", end=" ", flush=True)
            scores = evaluate_sample(client, gt_text, ocr_text)
            tool_scores.append({"sample": sample_id, **scores})
            avg = (scores["semantic"] + scores["extractability"] + scores["readability"]) / 3
            print(
                f"S:{scores['semantic']} E:{scores['extractability']} R:{scores['readability']} (avg: {avg:.1f})"
            )

        if tool_scores:
            avg_semantic = sum(s["semantic"] for s in tool_scores) / len(tool_scores)
            avg_extract = sum(s["extractability"] for s in tool_scores) / len(tool_scores)
            avg_read = sum(s["readability"] for s in tool_scores) / len(tool_scores)
            avg_total = (avg_semantic + avg_extract + avg_read) / 3

            results[tool] = {
                "samples": tool_scores,
                "averages": {
                    "semantic": avg_semantic,
                    "extractability": avg_extract,
                    "readability": avg_read,
                    "overall": avg_total,
                },
            }
            print(
                f"\n  Average: Semantic={avg_semantic:.2f} Extract={avg_extract:.2f} Read={avg_read:.2f} Overall={avg_total:.2f}"
            )

    return results


def print_summary(all_results: dict):
    """Print summary table."""
    print(f"\n{'=' * 60}")
    print("SUMMARY")
    print(f"{'=' * 60}")
    print(f"{'Tool':<15} {'Semantic':>10} {'Extract':>10} {'Read':>10} {'Overall':>10}")
    print("-" * 60)

    for dataset, results in all_results.items():
        print(f"\n{dataset.upper()}:")
        for tool, data in results.items():
            avg = data["averages"]
            print(
                f"  {TOOL_DISPLAY[tool]:<13} {avg['semantic']:>10.2f} {avg['extractability']:>10.2f} {avg['readability']:>10.2f} {avg['overall']:>10.2f}"
            )


def main():
    parser = argparse.ArgumentParser(description="LLM-as-Judge OCR evaluation")
    parser.add_argument(
        "--dataset",
        choices=["sroie", "funsd", "all"],
        default="all",
        help="Dataset to evaluate",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=BASE / "results/llm_judge_scores.json",
        help="Output JSON file for detailed results",
    )
    args = parser.parse_args()

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("Error: Set ANTHROPIC_API_KEY environment variable")
        sys.exit(1)

    client = anthropic.Anthropic(api_key=api_key)

    datasets = ["sroie", "funsd"] if args.dataset == "all" else [args.dataset]
    all_results = {}

    for dataset in datasets:
        all_results[dataset] = evaluate_dataset(client, dataset)

    # Save detailed results
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nDetailed results saved to: {args.output}")

    print_summary(all_results)


if __name__ == "__main__":
    main()
