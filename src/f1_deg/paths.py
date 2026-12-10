"""Canonical project paths relative to repository root."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
CACHE_DIR = ROOT / "cache" / "openf1"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
DOCS_IMAGES_DIR = ROOT / "docs" / "images"
EXPLORER_DIR = ROOT / "explorer"

COMPOUND_ORDER = ["SOFT", "MEDIUM", "HARD"]
DEFAULT_SEED = 42
