#!/usr/bin/env python
"""Build the manifest of the generalization experiment (unseen platform).

Training and validation windows come from the source datasets; the test
windows are the test split of the held-out dataset. Datasets given with
``--as-background`` contribute all their windows as negatives.

    python scripts/make_cross_platform_manifest.py \
        --sources data/prepared/uav/manifest.csv data/prepared/electric/manifest.csv \
                  data/prepared/droneaudio/manifest.csv \
        --as-background data/prepared/aerosonicdb/manifest.csv \
        --held-out data/prepared/fpv/manifest.csv --out data/prepared/cross_fpv/manifest.csv
"""

import argparse
from pathlib import Path

import pandas as pd

import _common  # noqa: F401
from uavdet import data
from uavdet.config import BACKGROUND


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sources", nargs="+", required=True)
    parser.add_argument("--as-background", nargs="*", default=[])
    parser.add_argument("--held-out", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    parts = []
    for path in args.sources:
        m = data.read_manifest(path)
        parts.append(m[m["split"].isin(["train", "val"])])
    for path in args.as_background:
        m = data.read_manifest(path)
        m = m[m["split"].isin(["train", "val"])].copy()
        m["label"] = BACKGROUND
        parts.append(m)
    held_out = data.read_manifest(args.held_out)
    parts.append(held_out[held_out["split"] == "test"])

    manifest = pd.concat(parts, ignore_index=True)
    manifest["path"] = [str(Path(p).resolve()) for p in manifest["path"]]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(out, index=False)
    print(data.summarize(manifest).to_string())


if __name__ == "__main__":
    main()
