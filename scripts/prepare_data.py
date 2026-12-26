#!/usr/bin/env python
"""Prepare one dataset: one-second windows at 16 kHz, recording-level split, manifest.

Examples
--------
Field recordings with ``<recording>.txt`` label files (start  end  label):

    python scripts/prepare_data.py annotated --root data/raw/fpv --positive-labels drone \
        --out data/prepared/fpv

Public datasets with one folder per class:

    python scripts/prepare_data.py folders \
        --positive-dir data/raw/DroneAudioDataset/Binary_Drone_Audio/yes_drone \
        --negative-dir data/raw/DroneAudioDataset/Binary_Drone_Audio/unknown \
        --out data/prepared/droneaudio

A dataset already released as one-second clips in <class>/<split>/ folders:

    python scripts/prepare_data.py presplit --root data/raw/Fpv --positive-class drone \
        --out data/raw/Fpv/manifest.csv
"""

import argparse
from pathlib import Path

import _common  # noqa: F401
from uavdet import data
from uavdet.config import SEED


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode", required=True)

    a = sub.add_parser("annotated", help="recordings with start/end/label text files")
    a.add_argument("--root", required=True)
    a.add_argument("--positive-labels", nargs="+", required=True)
    a.add_argument("--negative-labels", nargs="+", default=["background"])

    f = sub.add_parser("folders", help="one folder of files per class")
    f.add_argument("--positive-dir", required=True)
    f.add_argument("--negative-dir", required=True)
    f.add_argument("--group-regex", default=None,
                   help="regular expression whose first group is the recording/session id in a file name")

    for p in (a, f):
        p.add_argument("--out", required=True, help="output folder for the windows and manifest.csv")
        p.add_argument("--no-balance", action="store_true", help="do not add overlapping training windows")
        p.add_argument("--seed", type=int, default=SEED)

    s = sub.add_parser("presplit", help="index clips that are already cut and split")
    s.add_argument("--root", required=True)
    s.add_argument("--positive-class", required=True)
    s.add_argument("--negative-class", default="background")
    s.add_argument("--out", required=True, help="path of the manifest to write (inside --root)")

    args = parser.parse_args()

    if args.mode == "presplit":
        manifest = data.manifest_from_presplit(args.root, args.positive_class, args.negative_class)
        out = Path(args.out)
        if out.resolve().parent != Path(args.root).resolve():
            raise SystemExit("--out must be a file directly inside --root, so that clip paths stay relative")
        manifest.to_csv(out, index=False)
    else:
        if args.mode == "annotated":
            segments = data.segments_from_annotations(args.root, args.positive_labels, args.negative_labels)
        else:
            segments = data.segments_from_folders(args.positive_dir, args.negative_dir, args.group_regex)
        manifest = data.prepare_dataset(segments, args.out, balance_train=not args.no_balance, seed=args.seed)

    print(data.summarize(manifest).to_string())


if __name__ == "__main__":
    main()
