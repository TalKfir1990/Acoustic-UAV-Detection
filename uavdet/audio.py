"""Audio loading and the normalization applied to the tiny networks."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import librosa
import numpy as np

from .config import SAMPLE_RATE, WINDOW_SAMPLES


def load_audio(path: str | Path, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Load a file as a mono float32 waveform in [-1, 1], resampled to ``sr``."""
    audio, _ = librosa.load(str(path), sr=sr, mono=True)
    return audio.astype(np.float32)


def fix_length(audio: np.ndarray, n_samples: int = WINDOW_SAMPLES) -> np.ndarray:
    """Zero-pad or trim a waveform to exactly ``n_samples``."""
    if len(audio) < n_samples:
        return np.pad(audio, (0, n_samples - len(audio)))
    return audio[:n_samples]


def load_window(path: str | Path) -> np.ndarray:
    """Load one prepared window: 16 kHz, mono, exactly one second."""
    return fix_length(load_audio(path))


def peak_normalize(audio: np.ndarray) -> np.ndarray:
    """Scale a window by its peak value to the range [-1, 1]."""
    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    return audio / peak if peak > 0 else audio


def load_windows(paths, peak_norm: bool = True, memmap_path: str | Path | None = None,
                 workers: int = 8) -> np.ndarray:
    """Load many windows into an array of shape (N, WINDOW_SAMPLES, 1).

    ``memmap_path`` stores the array on disk instead of in memory, which is
    needed for the larger datasets (about 64 kB per window).
    """
    paths = [str(p) for p in paths]
    shape = (len(paths), WINDOW_SAMPLES, 1)
    if memmap_path is None:
        out = np.zeros(shape, dtype=np.float32)
    else:
        Path(memmap_path).parent.mkdir(parents=True, exist_ok=True)
        out = np.lib.format.open_memmap(str(memmap_path), mode="w+", dtype=np.float32, shape=shape)

    def _one(path):
        window = load_window(path)
        return peak_normalize(window) if peak_norm else window

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, window in enumerate(pool.map(_one, paths)):
            out[i, :, 0] = window
    if memmap_path is not None:
        out.flush()
    return out
