# scripts/check_data.py
from paths import RAW_DIR, METADATA_CSV, AUDIO_EXTS

if not RAW_DIR.exists():
    print("Data folder not found:", RAW_DIR)
    print("Please unzip COUGHVID into data/raw/ so that data/raw/coughvid_20211012/ exists")
    raise SystemExit(1)

n_json = len(list(RAW_DIR.glob("*.json")))
audio_counts = {ext: len(list(RAW_DIR.glob(f"*.{ext}"))) for ext in AUDIO_EXTS}
n_audio = sum(audio_counts.values())

print("Data folder:", RAW_DIR)
print("metadata_compiled.csv exists:", METADATA_CSV.exists())
print("JSON files:", n_json, "(expected 34434)")
print("Audio files by format:", audio_counts)
print("Audio files total:", n_audio, "(expected 34434)")

if METADATA_CSV.exists() and n_json == 34434 and n_audio == 34434:
    print("Data check passed.")
else:
    print("Data is incomplete or in the wrong location. Please check.")