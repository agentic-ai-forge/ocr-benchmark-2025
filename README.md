# ocr-benchmark-2025

[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

OCR benchmark toolkit comparing **PaddleOCR**, **EasyOCR**, and **OCR.space** on SROIE and FUNSD datasets.

## Results Summary

| Dataset | PaddleOCR | EasyOCR | OCR.space |
|---------|-----------|---------|-----------|
| SROIE (CER) | **21.9%** | 25.2% | 45.1% |
| SROIE (BoW) | **29.3%** | 84.5% | 77.0% |
| FUNSD (CER) | **44.0%** | 47.4% | 57.0% |
| FUNSD (BoW) | **50.8%** | 108.0% | 94.2% |

*Lower is better. CER = Character Error Rate. BoW = Bag of Words Error (order-independent).*

**Winner: PaddleOCR** — Best on both metrics across all datasets.

## Metrics

- **CER (Character Error Rate)**: Levenshtein distance at character level
- **WER (Word Error Rate)**: Levenshtein distance at word level
- **BoW (Bag of Words Error)**: Order-independent word frequency comparison — robust to layout differences

## Installation

```bash
# Clone the repository
git clone https://gitlab.com/agentic.ai.forge/ocr-benchmark-2025.git
cd ocr-benchmark-2025

# Create virtual environment
python -m venv .venv
source .venv/bin/activate

# Install base package
pip install -e .

# Install OCR engines (choose what you need)
pip install -e ".[paddleocr]"  # PaddleOCR
pip install -e ".[easyocr]"    # EasyOCR
pip install -e ".[all]"        # Everything
```

### PaddleOCR GPU Support

For GPU acceleration with PaddleOCR, install from Baidu's package index:

```bash
pip install paddlepaddle-gpu==3.2.0 \
  -i https://www.paddlepaddle.org.cn/packages/stable/cu126/
```

## Dataset Setup

Due to licensing restrictions, datasets must be downloaded separately.

### SROIE (ICDAR 2019 Competition)

1. Download from: https://rrc.cvc.uab.es/?ch=13
2. Extract to: `datasets/sroie_full/data/`

Expected structure:
```
datasets/sroie_full/data/
├── img/
│   ├── 000.jpg
│   ├── 001.jpg
│   └── ...
└── box/
    ├── 000.csv
    ├── 001.csv
    └── ...
```

### FUNSD (Form Understanding in Noisy Scanned Documents)

1. Download from: https://guillaumejaume.github.io/FUNSD/
2. Extract to: `datasets/funsd_full/dataset/`

Expected structure:
```
datasets/funsd_full/dataset/testing_data/
├── images/
│   ├── 82092117.png
│   └── ...
└── annotations/
    ├── 82092117.json
    └── ...
```

### Prepare Samples

After downloading, extract 25 samples per dataset:

```bash
python scripts/prepare_datasets.py
```

## Usage

### Run OCR

```bash
# PaddleOCR (recommended)
python scripts/run_paddleocr.py sroie
python scripts/run_paddleocr.py funsd

# EasyOCR
python scripts/run_easyocr.py sroie
python scripts/run_easyocr.py funsd

# OCR.space (requires API key)
export OCR_SPACE_API_KEY=your_key
python scripts/run_ocrspace.py all
```

### Run Benchmark

```bash
# Compare results
python scripts/run_benchmark.py --dataset sroie --tokenize
python scripts/run_benchmark.py --dataset funsd --tokenize
```

### LLM-as-Judge Evaluation

```bash
export ANTHROPIC_API_KEY=your_key
python scripts/llm_judge.py --all
```

## Handling PaddleOCR Transient Failures

PaddleOCR exhibits ~20% transient failure rate during batch processing (outputs single characters instead of text). The `run_paddleocr.py` script includes automatic retry logic:

```python
from scripts.run_paddleocr import run_ocr_with_retry

# Automatic retry with GPU diagnostics
lines = run_ocr_with_retry(ocr, image_path, max_retries=2)
```

Use `--interactive` flag to prompt for GPU process management on failure:

```bash
python scripts/run_paddleocr.py sroie --interactive
```

## Project Structure

```
ocr-benchmark-2025/
├── src/ocr_benchmark_2025/    # Core metrics library
│   ├── __init__.py
│   ├── metrics.py             # CER, WER, BoW calculations
│   └── py.typed
├── scripts/                    # Benchmark runners
│   ├── run_benchmark.py       # Calculate metrics
│   ├── run_paddleocr.py       # PaddleOCR with retry
│   ├── run_easyocr.py         # EasyOCR runner
│   ├── run_ocrspace.py        # OCR.space API
│   ├── prepare_datasets.py    # Extract samples
│   └── llm_judge.py           # LLM evaluation
├── datasets/                   # Downloaded datasets (gitignored)
├── results/                    # OCR outputs (gitignored)
└── tests/                      # Unit tests
```

## Development

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run tests
pytest

# Lint and format
ruff check src/ tests/ scripts/
ruff format src/ tests/ scripts/
```

## License

MIT

## References

- [SROIE Dataset](https://rrc.cvc.uab.es/?ch=13) - ICDAR 2019 Competition
- [FUNSD Dataset](https://guillaumejaume.github.io/FUNSD/) - Form Understanding
- [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) - Baidu's OCR
- [EasyOCR](https://github.com/JaidedAI/EasyOCR) - JaidedAI
- [OCR.space](https://ocr.space/) - Cloud OCR API

## Blog Post

For detailed analysis and methodology, see: [Local OCR Benchmark 2025: Privacy-First Tools That Actually Work](https://agentic.ai.forge/blog/2025-12-29-ocr-benchmark-paddleocr-easyocr-ocrspace)
