# scripts/paths.py
from pathlib import Path

# Project root: this file is in scripts/, so go up one level
PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = PROJECT_ROOT / "data" / "raw" / "coughvid_20211012"
METADATA_CSV = RAW_DIR / "metadata_compiled.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

DATASET_CSV = PROCESSED_DIR / "dataset.csv"
AUDIO_DIR = PROCESSED_DIR / "audio"
AUDIO_INDEX_CSV = PROCESSED_DIR / "audio_index.csv"
FEATURES_DIR = PROCESSED_DIR / "features"

# Audio formats found in COUGHVID v3
AUDIO_EXTS = ["webm", "ogg", "wav"]

# Log-Mel spectrograms for the ResNet-50 baseline
SPEC_NPY = PROCESSED_DIR / "spectrograms.npy"
SPEC_INDEX_CSV = PROCESSED_DIR / "spectrogram_index.csv"

def task_paths(task="main"):
    """Processed-data locations for a task.

    "main" keeps the original locations (4-class expert-label task).
    Other tasks, such as "covid", live in their own subfolder of data/processed/.
    """
    base = PROCESSED_DIR if task == "main" else PROCESSED_DIR / task
    return {
        "dataset": base / "dataset.csv",
        "audio_dir": base / "audio",
        "audio_index": base / "audio_index.csv",
        "features": base / "features",
    }