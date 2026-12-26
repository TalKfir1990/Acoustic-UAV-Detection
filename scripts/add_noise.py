#!/usr/bin/env python
"""Create noisy copies of a prepared dataset at several noise levels.

The noise RMS is set to N times the RMS of each clip (N = 2, 4, 6 gives SNRs of
-6.0, -12.0 and -15.6 dB). Training, validation and test clips draw their
noise from disjoint parts of the noise recording.

    python scripts/add_noise.py --manifest data/prepared/droneaudio/manifest.csv \
        --noise data/raw/noise/traffic.wav --out data/prepared/droneaudio_noisy
"""

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf

import _common  # noqa: F401
from uavdet import data, noise
from uavdet.audio import load_audio, load_window
from uavdet.config import CLASS_NAMES, SAMPLE_RATE, SEED


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--noise", required=True, help="one long noise recording")
    parser.add_argument("--out", required=True)
    parser.add_argument("--strengths", nargs="+", type=float, default=[2.0, 4.0, 6.0])
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    manifest = data.read_manifest(args.manifest)
    noise_audio = load_audio(args.noise)
    regions = noise.noise_regions(len(noise_audio))
    rng = np.random.default_rng(args.seed)

    for strength in args.strengths:
        out_dir = Path(args.out) / f"strength_{strength:g}x"
        noisy = manifest.copy()
        new_paths = []
        for row in manifest.itertuples(index=False):
            clip = load_window(row.path)
            window = noise.draw_noise_window(noise_audio, regions[row.split], rng)
            rel = Path(row.split) / CLASS_NAMES[row.label] / Path(row.path).name
            (out_dir / rel).parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(out_dir / rel), noise.mix(clip, window, strength), SAMPLE_RATE, subtype="PCM_16")
            new_paths.append(rel.as_posix())
        noisy["path"] = new_paths
        noisy.to_csv(out_dir / "manifest.csv", index=False)
        print(f"strength {strength:g}x (SNR {noise.snr_db(strength):.1f} dB): {len(noisy)} clips -> {out_dir}")


if __name__ == "__main__":
    main()
