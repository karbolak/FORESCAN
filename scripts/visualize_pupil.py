"""Create a compact raw-vs-cleaned pupil plot for one subject."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="./ds003838")
    p.add_argument("--sub", default="sub-013")
    p.add_argument("--seconds", type=float, default=20.0)
    p.add_argument("--output", default=None)
    args = p.parse_args()

    root = Path(args.root)
    pupil_path = root / args.sub / "pupil" / f"{args.sub}_task-memory_pupil.tsv"
    meta_path = root / args.sub / "pupil" / f"{args.sub}_task-memory_eyetrack.json"

    sfreq = 120.0
    if meta_path.exists():
        with meta_path.open() as f:
            sfreq = float(json.load(f).get("SamplingFrequency", sfreq))

    df = pd.read_csv(pupil_path, sep="\t", low_memory=False)
    pupil_col = "diameter" if "diameter" in df.columns else "diameter_3d"
    pupil = pd.to_numeric(df[pupil_col], errors="coerce").to_numpy().copy()

    if "confidence" in df.columns:
        conf = pd.to_numeric(df["confidence"], errors="coerce").to_numpy()
        pupil[conf < 0.6] = np.nan
    if "blink" in df.columns:
        blink = pd.to_numeric(df["blink"], errors="coerce").to_numpy()
        pupil[blink == 1] = np.nan

    x = np.arange(len(pupil))
    nans = np.isnan(pupil)
    if np.any(nans) and np.any(~nans):
        pupil[nans] = np.interp(x[nans], x[~nans], pupil[~nans])
    cleaned = gaussian_filter1d(pupil, sigma=max(1, int(0.02 * sfreq)))

    n = min(len(cleaned), int(args.seconds * sfreq))
    t = np.arange(n) / sfreq
    plt.figure(figsize=(8, 3.2), dpi=160)
    plt.plot(t, pupil[:n], alpha=0.45, label="interpolated")
    plt.plot(t, cleaned[:n], label="smoothed")
    plt.xlabel("Time (s)")
    plt.ylabel("Pupil diameter (a.u.)")
    plt.title(f"{args.sub}: pupil preprocessing example")
    plt.grid(alpha=0.2)
    plt.legend()
    plt.tight_layout()

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(args.output, bbox_inches="tight")
    else:
        plt.show()


if __name__ == "__main__":
    main()
