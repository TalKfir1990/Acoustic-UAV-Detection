#!/usr/bin/env python
"""Extract embeddings of a frozen pretrained backbone for every window of a manifest.

    python scripts/extract_embeddings.py --manifest data/prepared/fpv/manifest.csv --backbone ast \
        --out features/fpv/ast.npz
"""

import argparse
from pathlib import Path

import numpy as np

import _common  # noqa: F401
from uavdet import data, embeddings


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--backbone", choices=sorted(embeddings.BACKBONES), required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    manifest = data.read_manifest(args.manifest)
    backbone = embeddings.get_backbone(args.backbone)
    arrays = {}
    for split in ("train", "val", "test"):
        paths, labels = data.split_arrays(manifest, split)
        arrays[f"x_{split}"] = embeddings.extract(backbone, paths, batch_size=args.batch_size)
        arrays[f"y_{split}"] = labels
        print(f"{split}: {arrays[f'x_{split}'].shape}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, backbone=args.backbone, **arrays)


if __name__ == "__main__":
    main()
