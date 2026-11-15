# scripts/make_spectrograms.py
"""Compute AST-style log-Mel spectrograms for every processed clip.

Used by the ResNet-50 baseline, so that it sees exactly the same input as AST.
Outputs:
  spectrograms.npy         float16, shape [N, 1024, 128] (time frames x Mel bins)
  spectrogram_index.csv    uuid, row in spectrograms.npy
"""
import numpy as np
import pandas as pd
import soundfile as sf
from tqdm import tqdm
from transformers import ASTFeatureExtractor

from paths import AUDIO_DIR, AUDIO_INDEX_CSV, SPEC_NPY, SPEC_INDEX_CSV

MODEL_NAME = "MIT/ast-finetuned-audioset-10-10-0.4593"
SR = 16000

index = pd.read_csv(AUDIO_INDEX_CSV)
index = index[index["ok"]].reset_index(drop=True)
extractor = ASTFeatureExtractor.from_pretrained(MODEL_NAME)

specs = np.zeros((len(index), 1024, 128), dtype=np.float16)
for i, uuid in enumerate(tqdm(index["uuid"], desc="Spectrograms")):
    wav, _ = sf.read(AUDIO_DIR / f"{uuid}.wav", dtype="float32")
    specs[i] = extractor(wav, sampling_rate=SR, return_tensors="np")["input_values"][0]

np.save(SPEC_NPY, specs)
pd.DataFrame({"uuid": index["uuid"], "row": np.arange(len(index))}).to_csv(
    SPEC_INDEX_CSV, index=False)

print("Spectrograms:", specs.shape)
print("Finite:", np.isfinite(specs.astype(np.float32)).all())
print("Saved to:", SPEC_NPY)