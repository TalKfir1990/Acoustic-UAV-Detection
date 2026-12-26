#!/usr/bin/env python
"""End-to-end check of the pipeline on a few seconds of synthetic audio.

Runs every stage with tiny inputs (about a minute on a CPU). It verifies that
the code executes and that the architectures have the reported sizes; it does
not reproduce any result.

    python tests/smoke_test.py            # core pipeline
    python tests/smoke_test.py --torch    # also the AST and wav2vec 2.0 backbones (untrained weights)
"""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from uavdet import data, heads, metrics, noise, tiny, triplet  # noqa: E402
from uavdet.audio import load_windows  # noqa: E402
from uavdet.config import SAMPLE_RATE, WINDOW_SAMPLES  # noqa: E402

RAW_RATE = 48_000


def synthetic_recordings(root: Path, n: int = 12, seconds: float = 6.5):
    """Recordings with a harmonic 'aircraft' part followed by a noise-only part, plus label files."""
    rng = np.random.default_rng(0)
    root.mkdir(parents=True)
    t = np.arange(int(seconds * RAW_RATE)) / RAW_RATE
    half = seconds / 2
    for i in range(n):
        f0 = rng.uniform(90, 180)
        tone = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, 6))
        audio = 0.02 * rng.standard_normal(len(t)) + 0.2 * tone * (t < half)
        sf.write(str(root / f"rec_{i:02d}.wav"), audio.astype(np.float32), RAW_RATE, subtype="PCM_16")
        (root / f"rec_{i:02d}.txt").write_text(f"0.0\t{half:.2f}\tdrone\n{half:.2f}\t{seconds:.2f}\tbackground\n")


def run(*cmd):
    print("$", " ".join(str(c) for c in cmd))
    subprocess.run([sys.executable, *map(str, cmd)], check=True, cwd=ROOT)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--torch", action="store_true")
    args = parser.parse_args()

    # 1. Metrics
    assert abs(metrics.wilson_interval(50, 100)[0] - 0.4038) < 1e-3
    assert abs(metrics.hanley_mcneil_se(0.85, 100, 100) - 0.0275) < 1e-3
    m = metrics.evaluate([1, 1, 0, 0], [1, 0, 0, 1], [0.9, 0.4, 0.2, 0.6])
    assert m["tp"] == 1 and m["fp"] == 1 and abs(m["auc"] - 0.75) < 1e-9

    # 2. Architectures
    for name, build in tiny.ARCHITECTURES.items():
        assert build().count_params() == tiny.PARAMETER_COUNTS[name], name
    print("architectures: parameter counts match")

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        raw, prepared = tmp / "raw", tmp / "prepared"
        synthetic_recordings(raw)

        # 3. Data preparation
        run("scripts/prepare_data.py", "annotated", "--root", raw, "--positive-labels", "drone", "--out", prepared)
        manifest = data.read_manifest(prepared / "manifest.csv")
        by_recording = manifest.groupby("recording")["split"].nunique()
        assert (by_recording == 1).all(), "a recording appears in more than one split"
        assert set(manifest["split"]) == {"train", "val", "test"}
        assert (manifest[manifest["split"] != "train"]["overlap"] == 0).all()
        x = load_windows(manifest["path"][:4])
        assert x.shape == (4, WINDOW_SAMPLES, 1) and sf.info(manifest["path"][0]).samplerate == SAMPLE_RATE

        # 4. Noise mixing
        traffic = 0.1 * np.random.default_rng(1).standard_normal(RAW_RATE * 30)
        sf.write(str(tmp / "noise.wav"), traffic.astype(np.float32), RAW_RATE)
        run("scripts/add_noise.py", "--manifest", prepared / "manifest.csv", "--noise", tmp / "noise.wav",
            "--out", tmp / "noisy", "--strengths", "4")
        assert abs(noise.snr_db(4.0) + 12.04) < 0.01
        assert len(data.read_manifest(tmp / "noisy" / "strength_4x" / "manifest.csv")) == len(manifest)

        # 5. Tiny network: training, int8 conversion, evaluation, benchmark
        run("scripts/train_tiny.py", "--manifest", prepared / "manifest.csv", "--arch", "mini_se_net",
            "--out", tmp / "run", "--epochs", "1")
        int8_model = tiny.Int8Model.from_file(tmp / "run" / "model_int8.tflite")
        assert "float32" not in int8_model.tensor_types(), "the converted model is not integer-only"
        probabilities = int8_model.predict_proba(x)
        assert probabilities.shape == (4, 2) and np.all(probabilities >= 0) and np.all(probabilities <= 1.0001)
        run("scripts/benchmark.py", "tiny", "--model", tmp / "run" / "model_int8.tflite", "--repetitions", "5")

        # 6. Heads and triplet projection on synthetic embeddings
        rng = np.random.default_rng(2)
        arrays = {}
        for split, n_rows in (("train", 120), ("val", 40), ("test", 40)):
            y = np.arange(n_rows) % 2
            arrays[f"x_{split}"] = (rng.standard_normal((n_rows, 64)) + 1.5 * y[:, None]).astype(np.float32)
            arrays[f"y_{split}"] = y
        np.savez(tmp / "features.npz", backbone="test", **arrays)
        run("scripts/train_heads.py", "--features", tmp / "features.npz", "--out", tmp / "heads")
        rows = (tmp / "heads" / "results.csv").read_text().strip().splitlines()
        assert len(rows) == 1 + 2 * len(heads.HEADS)
        import tensorflow as tf
        projection = tf.keras.models.load_model(tmp / "heads" / "triplet_projection.keras", compile=False)
        assert triplet.project(projection, arrays["x_test"]).shape == (40, triplet.EMBEDDING_DIM)

        # 7. Generalization manifest
        run("scripts/make_cross_platform_manifest.py", "--sources", prepared / "manifest.csv",
            "--as-background", tmp / "noisy" / "strength_4x" / "manifest.csv",
            "--held-out", prepared / "manifest.csv", "--out", tmp / "cross" / "manifest.csv")

        # 8. Transformer backbones (untrained weights)
        if args.torch:
            from uavdet import embeddings
            waves = [x[i, :, 0] for i in range(2)]
            for cls in (embeddings.ASTBackbone, embeddings.Wav2Vec2Backbone):
                backbone = cls(pretrained=False)
                features = backbone.embed(waves)
                assert features.shape == (2, backbone.dim), features.shape
                assert backbone.size_bytes() > 0
            print("transformer backbones: forward pass ok")

    print("\nSMOKE TEST PASSED")


if __name__ == "__main__":
    main()
