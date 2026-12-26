#!/usr/bin/env python
"""Train a tiny raw-waveform network, quantize it to int8 and evaluate it on the test split.

    python scripts/train_tiny.py --manifest data/prepared/fpv/manifest.csv --arch mini_se_net \
        --out runs/fpv/mini_se_net
"""

import argparse
import time
from pathlib import Path

import numpy as np

import _common
from uavdet import benchmark, data, tiny
from uavdet.audio import load_windows
from uavdet.config import SEED
from uavdet.metrics import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--arch", choices=sorted(tiny.ARCHITECTURES), default="mini_se_net")
    parser.add_argument("--out", required=True)
    parser.add_argument("--epochs", type=int, default=tiny.MAX_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=tiny.BATCH_SIZE)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--cache-dir", default=None, help="keep the loaded windows on disk instead of in memory")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = data.read_manifest(args.manifest)

    arrays = {}
    for split in ("train", "val", "test"):
        paths, labels = data.split_arrays(manifest, split)
        cache = Path(args.cache_dir) / f"{split}.npy" if args.cache_dir else None
        arrays[split] = (load_windows(paths, peak_norm=True, memmap_path=cache), labels)
        print(f"{split}: {len(labels)} windows ({int(labels.sum())} aircraft)")
    (x_train, y_train), (x_val, y_val), (x_test, y_test) = arrays["train"], arrays["val"], arrays["test"]

    model = tiny.ARCHITECTURES[args.arch]()
    model.summary()
    start = time.perf_counter()
    tiny.train(model, x_train, y_train, x_val, y_val, epochs=args.epochs, batch_size=args.batch_size, seed=args.seed)
    train_seconds = time.perf_counter() - start
    model.save(out / "model.keras")

    tflite_bytes = tiny.to_int8_tflite(model, x_train, seed=args.seed)
    (out / "model_int8.tflite").write_bytes(tflite_bytes)
    int8_model = tiny.Int8Model(tflite_bytes)

    y_pred, score = tiny.decide(int8_model.predict_proba(x_test))
    results = evaluate(y_test, y_pred, score)
    y_pred_float, score_float = tiny.decide(model.predict(x_test, batch_size=args.batch_size, verbose=0))
    latency = benchmark.measure_latency(lambda: int8_model.predict_one(x_test[0]))

    results.update({
        "architecture": args.arch, "parameters": int(model.count_params()),
        "size_kb": len(tflite_bytes) / 1024, "latency_ms": latency["mean_ms"],
        "train_seconds": train_seconds, "float_auc": evaluate(y_test, y_pred_float, score_float)["auc"],
        "environment": benchmark.environment(),
    })
    _common.save_json(results, out / "results.json")
    np.savez(out / "test_predictions.npz", y_true=y_test, y_pred=y_pred, score=score)

    print(f"\n{args.arch}: {results['parameters']:,} parameters | int8 size {results['size_kb']:.1f} KB | "
          f"{results['latency_ms']:.2f} ms per window")
    print(f"AUC {results['auc']:.3f} | accuracy {results['accuracy']:.3f} | precision {results['precision']:.3f} | "
          f"recall {results['recall']:.3f} | F1 {results['f1']:.3f} | FPR {results['fpr']:.3f}")


if __name__ == "__main__":
    main()
