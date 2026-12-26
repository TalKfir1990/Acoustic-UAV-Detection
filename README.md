# Tiny Network Versus Large Pretrained Models for Acoustic UAV Detection

Code accompanying the paper

> T. Kfir, B. Ben Moshe, and O. H. Anidjar, "Tiny Network Versus Large Pretrained Models for
> Acoustic UAV Detection: In-Domain Accuracy, Generalization and Noise Robustness."

The repository contains the proposed tiny raw-waveform network (**Mini-SE-Net**, 5,270
parameters, fully int8-quantized), its two ablation variants, the reference
pipelines built on frozen pretrained audio models (YAMNet, AST, wav2vec 2.0), and the scripts
for the four experiments of the paper: in-domain detection, generalization to an unseen
platform, robustness to background noise, and the ablation of the tiny architectures.

## Repository layout

```
uavdet/
  config.py       constants (16 kHz, one-second windows, seed)
  audio.py        loading, resampling, peak normalization
  data.py         windowing, recording-level split, class balancing, manifests
  tiny.py         Mini-SE-Net, Global-TinyML, Mini-Dilated; training; int8 conversion
  embeddings.py   frozen YAMNet, AST and wav2vec 2.0 backbones
  triplet.py      triplet-loss projection head
  heads.py        logistic regression, one-class SVM, Isolation Forest
  metrics.py      detection metrics, Wilson and Hanley-McNeil confidence intervals
  noise.py        mixing of traffic noise at a given strength
  benchmark.py    latency and size measurement
scripts/          one command-line script per stage (see below)
tests/            smoke test on synthetic audio
notebooks/        Colab notebook that installs the code and runs the smoke test
```

## Installation

Python 3.10 or newer.

```bash
git clone https://github.com/TalKfir1990/Acoustic-UAV-Detection.git
cd Acoustic-UAV-Detection
pip install -r requirements.txt
python tests/smoke_test.py
```

The smoke test runs every stage on a few seconds of synthetic audio in about a minute. It
checks that the code runs and that the three architectures have the reported number of
parameters; it does not reproduce results.

## Data

| Dataset | Source |
| --- | --- |
| UAV, Electric UAV, FPV (field recordings) | https://zenodo.org/records/21935566 |
| AeroSonicDB (YPAD-0523) | https://zenodo.org/records/8371595 |
| DroneAudioDataset | https://github.com/saraalemadi/DroneAudioDataset |

Every dataset is converted to one-second, 16 kHz mono windows and described by a manifest
(`manifest.csv`) with one row per window: `path, label, split, recording, start_s, overlap`
(`label` 1 = aircraft, 0 = background). All models read the same manifests.

`scripts/prepare_data.py` has three modes:

```bash
# Recordings with a <recording>.txt label file ("start  end  label" per line, in seconds)
python scripts/prepare_data.py annotated --root data/raw/fpv --positive-labels drone \
    --out data/prepared/fpv

# One folder per class (e.g. DroneAudioDataset, binary configuration)
python scripts/prepare_data.py folders \
    --positive-dir data/raw/DroneAudioDataset/Binary_Drone_Audio/yes_drone \
    --negative-dir data/raw/DroneAudioDataset/Binary_Drone_Audio/unknown \
    --out data/prepared/droneaudio

# Clips that are already cut and split into <class>/<split>/ folders
python scripts/prepare_data.py presplit --root data/raw/Fpv --positive-class drone \
    --out data/raw/Fpv/manifest.csv
```

Preparation follows the paper: the split into training, validation and test sets
(about 70/15/15) is made at the recording level before windowing; validation and test windows
do not overlap; in the training set, the minority class is extended with overlapping windows
(step 0.2 s) taken from training recordings only. The random seed is 42.

## Experiments

### In-domain detection (Tables 6 and 7)

```bash
# Mini-SE-Net
python scripts/train_tiny.py --manifest data/prepared/fpv/manifest.csv --arch mini_se_net \
    --out runs/fpv/mini_se_net

# Reference pipelines: embeddings, then the six heads of each backbone
for b in yamnet ast wav2vec2; do
  python scripts/extract_embeddings.py --manifest data/prepared/fpv/manifest.csv --backbone $b \
      --out features/fpv/$b.npz
  python scripts/train_heads.py --features features/fpv/$b.npz --out runs/fpv/$b
done
```

`train_tiny.py` writes the Keras model, the int8 TensorFlow Lite model and `results.json`
(metrics with 95% confidence intervals, parameters, size, latency). `train_heads.py` writes
`results.csv` with one row per pipeline and the fitted heads.

### Generalization to an unseen platform (Table 8)

```bash
python scripts/make_cross_platform_manifest.py \
    --sources data/prepared/uav/manifest.csv data/prepared/electric/manifest.csv \
              data/prepared/droneaudio/manifest.csv \
    --as-background data/prepared/aerosonicdb/manifest.csv \
    --held-out data/prepared/fpv/manifest.csv \
    --out data/prepared/cross_fpv/manifest.csv
```

The resulting manifest trains on the four non-FPV datasets (all AeroSonicDB windows as
negatives) and tests on the FPV test split. Use it with `train_tiny.py`, and with
`extract_embeddings.py` followed by `train_heads.py --heads logreg --no-triplet`.

### Robustness to background noise (Fig. 2)

```bash
python scripts/add_noise.py --manifest data/prepared/droneaudio/manifest.csv \
    --noise data/raw/noise/traffic.wav --out data/prepared/droneaudio_noisy
```

This creates one dataset per noise level (noise RMS 2, 4 and 6 times the clip RMS, i.e.
-6.0, -12.0 and -15.6 dB), with disjoint parts of the noise recording for the training,
validation and test clips. Train and evaluate on each `strength_<N>x/manifest.csv` as in the
in-domain experiment.

### Ablation of the tiny architectures (Table 9)

```bash
for a in global_tinyml mini_dilated mini_se_net; do
  python scripts/train_tiny.py --manifest data/prepared/fpv/manifest.csv --arch $a --out runs/fpv/$a
done
```

### Latency and size

```bash
python scripts/benchmark.py tiny --model runs/fpv/mini_se_net/model_int8.tflite
python scripts/benchmark.py pipeline --backbone ast --head logreg \
    --head-model runs/fpv/ast/ast_triplet_logreg.joblib \
    --projection runs/fpv/ast/triplet_projection.keras
```

Latency is measured end to end, from the waveform to the decision, with batch size 1 on the
host CPU (10 warm-up runs, 100 timed runs). Absolute values depend on the machine.

## Models

| Network | Layers | Parameters |
| --- | --- | --- |
| Global-TinyML | 2 x Conv(16), no SE | 1,986 |
| Mini-Dilated | 3 x Conv(16/32/32), dilation 1/2/4 | 6,514 |
| Mini-SE-Net | 2 x Conv(32) with SE block | 5,270 |

All three take a peak-normalized one-second waveform and end with global average pooling and
dense layers of 32, 16 and 2 units. Layer normalization is written with element-wise operations
that have int8 kernels (`uavdet.tiny.LayerNorm`), so the quantized models are integer-only.
Training uses Adam (learning rate 3e-4), batch size 32, at most 30 epochs, class-weighted
cross-entropy, learning-rate halving after three epochs without improvement of the validation
loss, and early stopping after ten.

## Citation

```bibtex
@article{kfir_tiny_uav,
  title   = {Tiny Network Versus Large Pretrained Models for Acoustic {UAV} Detection:
             In-Domain Accuracy, Generalization and Noise Robustness},
  author  = {Kfir, Tal and Ben Moshe, Boaz and Anidjar, Or Haim},
  note    = {Submitted for publication}
}
```
