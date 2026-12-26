#!/usr/bin/env python
"""Measure end-to-end latency (waveform to decision, batch size 1, CPU) and model size.

Tiny network (int8 TensorFlow Lite model):

    python scripts/benchmark.py tiny --model runs/fpv/mini_se_net/model_int8.tflite

Reference pipeline (backbone, optional triplet projection, head):

    python scripts/benchmark.py pipeline --backbone ast --head logreg \
        --head-model runs/fpv/ast/ast_triplet_logreg.joblib \
        --projection runs/fpv/ast/triplet_projection.keras
"""

import argparse

import joblib
import numpy as np

import _common
from uavdet import benchmark, embeddings, heads, tiny
from uavdet.audio import load_window, peak_normalize
from uavdet.config import SAMPLE_RATE, WINDOW_SAMPLES


def _window(path):
    if path:
        return load_window(path)
    rng = np.random.default_rng(0)
    return (0.1 * rng.standard_normal(WINDOW_SAMPLES)).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode", required=True)
    t = sub.add_parser("tiny")
    t.add_argument("--model", required=True)
    p = sub.add_parser("pipeline")
    p.add_argument("--backbone", choices=sorted(embeddings.BACKBONES), required=True)
    p.add_argument("--head", choices=heads.HEADS, required=True)
    p.add_argument("--head-model", required=True)
    p.add_argument("--projection", default=None)
    for s in (t, p):
        s.add_argument("--audio", default=None, help="one-second clip to time (default: synthetic noise)")
        s.add_argument("--repetitions", type=int, default=benchmark.REPETITIONS)
        s.add_argument("--out", default=None, help="write the result as JSON")
    args = parser.parse_args()
    waveform = _window(args.audio)

    if args.mode == "tiny":
        model = tiny.Int8Model.from_file(args.model)
        latency = benchmark.measure_latency(lambda: model.predict_one(peak_normalize(waveform)).argmax(),
                                            repetitions=args.repetitions)
        size_bytes = model.size_bytes
        name = args.model
    else:
        backbone = embeddings.get_backbone(args.backbone)
        head_model = joblib.load(args.head_model)
        size_bytes = backbone.size_bytes() + benchmark.file_size_bytes(args.head_model)
        projection = None
        if args.projection:
            import tensorflow as tf
            from uavdet import triplet  # noqa: F401  (registers the custom layer)
            projection = tf.keras.models.load_model(args.projection, compile=False)
            size_bytes += int(sum(np.prod(w.shape) * w.dtype.itemsize for w in projection.get_weights()))

        def run():
            features = backbone.embed([waveform])
            if projection is not None:
                features = projection(features, training=False).numpy()
            return heads.predict_head(args.head, head_model, features)[0]

        latency = benchmark.measure_latency(run, repetitions=args.repetitions)
        name = "_".join(x for x in (args.backbone, "triplet" if projection is not None else "", args.head) if x)

    result = {"model": name, "size_bytes": int(size_bytes), "size_mb": size_bytes / 1024 ** 2,
              "sample_rate": SAMPLE_RATE, **latency, "environment": benchmark.environment()}
    print(f"{name}: {result['mean_ms']:.2f} ms per window (median {result['median_ms']:.2f}) | "
          f"{size_bytes / 1024:.1f} KB")
    if args.out:
        _common.save_json(result, args.out)


if __name__ == "__main__":
    main()
