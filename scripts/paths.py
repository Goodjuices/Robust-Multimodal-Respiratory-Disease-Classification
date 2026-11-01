# scripts/paths.py
from pathlib import Path

# Project root: this file is in scripts/, so go up one level
PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = PROJECT_ROOT / "data" / "raw" / "coughvid_20211012"
METADATA_CSV = RAW_DIR / "metadata_compiled.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

# Audio formats found in COUGHVID v3
AUDIO_EXTS = ["webm", "ogg", "wav"]