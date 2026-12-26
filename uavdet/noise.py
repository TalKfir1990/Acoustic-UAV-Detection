"""Mixing of non-stationary background noise into one-second clips.

The noise is scaled so that its RMS is ``strength`` times the RMS of the clip,
which corresponds to a signal-to-noise ratio of -20*log10(strength) dB.
"""

from __future__ import annotations

import numpy as np

from .config import SPLIT_RATIOS, SPLITS, WINDOW_SAMPLES

MIN_NOISE_ENERGY_RATIO = 0.15   # windows quieter than this share of the overall noise RMS are re-drawn
MAX_DRAWS = 20


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)) + 1e-12))


def snr_db(strength: float) -> float:
    return float(-20.0 * np.log10(strength))


def noise_regions(n_samples: int, ratios=SPLIT_RATIOS) -> dict[str, tuple[int, int]]:
    """Disjoint parts of the noise recording used for the train, validation and test clips."""
    bounds = np.round(np.cumsum((0.0,) + tuple(ratios)) / sum(ratios) * n_samples).astype(int)
    return {split: (int(bounds[i]), int(bounds[i + 1])) for i, split in enumerate(SPLITS)}


def draw_noise_window(noise: np.ndarray, region: tuple[int, int], rng: np.random.Generator,
                      n_samples: int = WINDOW_SAMPLES) -> np.ndarray:
    """Random window from one region of the noise recording, avoiding near-silent stretches."""
    first, last = region
    if last - first < n_samples:
        raise ValueError("noise region is shorter than one window")
    reference = rms(noise)
    for _ in range(MAX_DRAWS):
        start = int(rng.integers(first, last - n_samples + 1))
        window = noise[start:start + n_samples]
        if rms(window) >= MIN_NOISE_ENERGY_RATIO * reference:
            break
    return window


def mix(clip: np.ndarray, noise_window: np.ndarray, strength: float) -> np.ndarray:
    """Add noise at ``strength`` times the clip RMS; rescale only if the sum would clip."""
    noise_rms = rms(noise_window)
    scale = strength * rms(clip) / noise_rms if noise_rms > 1e-8 else 0.0
    mixed = clip + scale * noise_window
    peak = float(np.max(np.abs(mixed)))
    if peak > 1.0:
        mixed = mixed / peak
    return mixed.astype(np.float32)
