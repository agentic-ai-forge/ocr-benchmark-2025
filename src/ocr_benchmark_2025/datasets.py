"""
Dataset configurations for OCR benchmarks.

Centralizes sample IDs to avoid duplication across scripts.
"""

from ocr_benchmark_2025.config import settings

# 25 samples per dataset
DATASETS = {
    "sroie": [
        "sroie_X00016469670",
        "sroie_X00016469671",
        "sroie_X51005200931",
        "sroie_X51005230605",
        "sroie_X51005230616",
        "sroie_X51005230621",
        "sroie_X51005230648",
        "sroie_X51005230657",
        "sroie_X51005230659",
        "sroie_X51005268275",
        "sroie_X51005268408",
        "sroie_X51005288570",
        "sroie_X51005301666",
        "sroie_X51005337867",
        "sroie_X51005337877",
        "sroie_X51005361906",
        "sroie_X51005361908",
        "sroie_X51005361912",
        "sroie_X51005361923",
        "sroie_X51005365187",
        "sroie_X51005433518",
        "sroie_X51005433543",
        "sroie_X51005433548",
        "sroie_X51005433556",
        "sroie_X51005442322",
    ],
    "funsd": [
        "82092117",
        "82251504",
        "82254765",
        "82491256",
        "82504862",
        "82562350",
        "82573104",
        "82837252",
        "83443897",
        "83573282",
        "83594639",
        "83624198",
        "83635935",
        "83772145",
        "83823750",
        "83996357",
        "85201976",
        "85240939",
        "85540866",
        "85629964",
        "86220490",
        "86244113",
        "86263525",
        "87086073",
        "87125460",
    ],
}
