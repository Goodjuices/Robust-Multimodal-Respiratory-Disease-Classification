# src/plot_gradcam.py
"""Plot Grad-CAM curves on top of log-Mel spectrograms (4-class task).

For each class, picks the recordings with the highest true-class probability
from results/interpret/<scheme>_seed<s>_cams.npz.

Run from the repository root:
    python -m src.plot_gradcam --per_class 2
Output: results/interpret/figures/gradcam_examples.png
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.paths import PROJECT_ROOT, SPEC_INDEX_CSV, SPEC_NPY

FRAME_SEC = 0.01        # 10 ms per spectrogram frame
STEP_FRAMES = 10        # AST time patches start every 10 frames
PATCH_FRAMES = 16       # and are 16 frames wide


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--per_class", type=int, default=2)
    args = parser.parse_args()

    interp_dir = PROJECT_ROOT / "results" / "interpret"
    d = np.load(interp_dir / f"4class_seed{args.seed}_cams.npz", allow_pickle=True)
    uuids, cams, valid = d["uuid"], d["cam"], d["valid_steps"]
    y, prob_true, classes = d["y"], d["prob_true"], list(d["classes"])

    spec_rows = dict(pd.read_csv(SPEC_INDEX_CSV)[["uuid", "row"]].values)
    specs = np.load(SPEC_NPY, mmap_mode="r")   # [N, 1024 frames, 128 Mel]

    fig, axes = plt.subplots(len(classes), args.per_class,
                             figsize=(5.5 * args.per_class, 2.6 * len(classes)),
                             squeeze=False)
    for ci, cname in enumerate(classes):
        members = np.where(y == ci)[0]
        picks = members[np.argsort(-prob_true[members])[:args.per_class]]
        for col, i in enumerate(picks):
            ax = axes[ci, col]
            n_steps = int(valid[i])
            n_frames = min(1024, (n_steps - 1) * STEP_FRAMES + PATCH_FRAMES)
            spec = specs[spec_rows[uuids[i]]].astype(np.float32).T[:, :n_frames]

            ax.imshow(spec, origin="lower", aspect="auto", cmap="magma",
                      extent=[0, n_frames * FRAME_SEC, 0, spec.shape[0]])
            ax.set_ylabel("Mel bin", fontsize=8)
            ax.set_xlabel("Time (s)", fontsize=8)
            ax.tick_params(labelsize=7)
            ax.set_title(f"{cname} | p(true) = {prob_true[i]:.2f}", fontsize=9)

            # Grad-CAM: step t covers frames [10t, 10t + 16); plot at its center
            times = (np.arange(n_steps) * STEP_FRAMES + PATCH_FRAMES / 2) * FRAME_SEC
            ax2 = ax.twinx()
            ax2.plot(times, cams[i, :n_steps], color="cyan", linewidth=1.8)
            ax2.set_ylim(0, 1.05)
            ax2.set_yticks([])

    fig.suptitle("Grad-CAM over time on log-Mel spectrograms (cyan = importance)", fontsize=11)
    fig.tight_layout()
    out_dir = interp_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "gradcam_examples.png"
    fig.savefig(out_path, dpi=200)
    print("Saved to:", out_path)


if __name__ == "__main__":
    main()