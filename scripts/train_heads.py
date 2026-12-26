#!/usr/bin/env python
"""Train and evaluate the classification heads on the embeddings of one backbone.

Six pipelines per backbone: logistic regression, one-class SVM and Isolation
Forest on the embedding itself, and the same three on the triplet projection.

    python scripts/train_heads.py --features features/fpv/ast.npz --out runs/fpv/ast
"""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import _common  # noqa: F401
from uavdet import heads, triplet
from uavdet.config import SEED
from uavdet.metrics import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--heads", nargs="+", choices=heads.HEADS, default=list(heads.HEADS))
    parser.add_argument("--no-triplet", action="store_true", help="skip the triplet-projection pipelines")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    f = np.load(args.features, allow_pickle=False)
    backbone = str(f["backbone"])
    x_train, y_train, x_test, y_test = f["x_train"], f["y_train"], f["x_test"], f["y_test"]

    variants = {"": (x_train, x_test)}
    if not args.no_triplet:
        projection = triplet.fit_projection(x_train, y_train, seed=args.seed)
        projection.save(out / "triplet_projection.keras")
        variants["triplet"] = (triplet.project(projection, x_train), triplet.project(projection, x_test))

    rows = []
    for variant, (train_features, test_features) in variants.items():
        for head in args.heads:
            model = heads.fit_head(head, train_features, y_train)
            name = "_".join(p for p in (backbone, variant, head) if p)
            joblib.dump(model, out / f"{name}.joblib")
            y_pred, score = heads.predict_head(head, model, test_features)
            row = {"pipeline": name, "backbone": backbone, "triplet": bool(variant), "head": head}
            row.update(evaluate(y_test, y_pred, score))
            rows.append(row)
            print(f"{name:32s} AUC {row['auc']:.3f} | accuracy {row['accuracy']:.3f} | "
                  f"recall {row['recall']:.3f} | FPR {row['fpr']:.3f}")

    pd.DataFrame(rows).to_csv(out / "results.csv", index=False)


if __name__ == "__main__":
    main()
