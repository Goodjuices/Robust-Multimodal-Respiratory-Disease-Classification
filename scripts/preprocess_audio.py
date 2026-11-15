# scripts/preprocess_audio.py
"""Decode every recording in a task's dataset.csv to 16 kHz mono WAV.

Each clip is peak-normalized and cut to at most 10.24 s (the native AST input
length). Shorter clips are kept as they are; AST pads them later.

Usage:
    python scripts/preprocess_audio.py                # main 4-class task
    python scripts/preprocess_audio.py --task covid   # auxiliary COVID-19 task
"""
import argparse
import subprocess

import imageio_ffmpeg
import numpy as np
import pandas as pd
import soundfile as sf
from tqdm import tqdm

from paths import RAW_DIR, task_paths

SR = 16000
MAX_SECONDS = 10.24
MAX_SAMPLES = int(SR * MAX_SECONDS)  # 163840 samples


def load_audio(path):
    """Decode any format (webm, ogg, wav) to a mono float32 array at 16 kHz."""
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-loglevel", "error", "-i", str(path),
           "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"]
    result = subprocess.run(cmd, capture_output=True, check=True)
    return np.frombuffer(result.stdout, dtype=np.float32).copy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="main", help="main or covid")
    parser.add_argument("--limit", type=int, default=None,
                        help="Only process the first N recordings (for testing)")
    args = parser.parse_args()

    paths = task_paths(args.task)
    audio_dir = paths["audio_dir"]
    df = pd.read_csv(paths["dataset"])
    if args.limit:
        df = df.head(args.limit)
    audio_dir.mkdir(parents=True, exist_ok=True)

    records = []
    for row in tqdm(df.itertuples(), total=len(df), desc="Preprocessing"):
        try:
            wav = load_audio(RAW_DIR / row.audio_file)
        except subprocess.CalledProcessError as e:
            print(f"\nFailed to decode {row.audio_file}: {e.stderr.decode()[:200]}")
            records.append({"uuid": row.uuid, "orig_seconds": 0.0,
                            "n_samples": 0, "ok": False})
            continue

        orig_seconds = len(wav) / SR
        wav = wav[:MAX_SAMPLES]
        peak = np.abs(wav).max() if len(wav) > 0 else 0.0
        if peak == 0:
            records.append({"uuid": row.uuid, "orig_seconds": round(orig_seconds, 3),
                            "n_samples": len(wav), "ok": False})
            continue

        # Peak normalization reduces loudness differences between devices
        wav = wav / peak * 0.95
        sf.write(audio_dir / f"{row.uuid}.wav", wav, SR, subtype="PCM_16")
        records.append({"uuid": row.uuid, "orig_seconds": round(orig_seconds, 3),
                        "n_samples": len(wav), "ok": True})

    index = pd.DataFrame(records)
    index.to_csv(paths["audio_index"], index=False)

    ok = index[index["ok"]]
    print("\nTask:", args.task)
    print("Processed:", len(index))
    print("OK:", len(ok))
    print("Failed or silent:", (~index["ok"]).sum())
    print("\nOriginal duration (seconds):")
    print(ok["orig_seconds"].describe().round(2))
    print("Longer than 10.24 s (cut):", (ok["orig_seconds"] > MAX_SECONDS).sum())
    print("\nSaved audio to:", audio_dir)
    print("Saved index to:", paths["audio_index"])


if __name__ == "__main__":
    main()