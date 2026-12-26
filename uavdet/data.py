"""Data preparation: one-second windows, recording-level splits and manifests.

Every dataset is reduced to a manifest (CSV) with one row per window:

    path, label, split, recording, start_s, overlap

``label`` is 1 for aircraft and 0 for background. All models read the same
manifest, so they are trained and evaluated on identical windows.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf

from .audio import fix_length, load_audio
from .config import (AIRCRAFT, BACKGROUND, CLASS_NAMES, OVERLAP_HOP_SECONDS, SAMPLE_RATE, SEED,
                     SPLIT_RATIOS, SPLITS, WINDOW_SAMPLES, WINDOW_SECONDS)

AUDIO_EXTENSIONS = {".wav", ".flac", ".ogg", ".mp3", ".m4a"}
MANIFEST_COLUMNS = ["path", "label", "split", "recording", "start_s", "overlap"]


@dataclass
class Segment:
    """A labeled stretch of one audio file."""
    path: Path
    recording: str            # unit of the train/validation/test split
    start: float              # seconds
    end: float                # seconds
    label: int
    reaches_end: bool = False  # the segment runs to the end of the file


# --------------------------------------------------------------------------- #
# Collecting labeled segments
# --------------------------------------------------------------------------- #

def find_audio(root: str | Path) -> list[Path]:
    root = Path(root)
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in AUDIO_EXTENSIONS)


def _recording_id(path: Path, root: Path) -> str:
    rel = path.relative_to(root).with_suffix("")
    return re.sub(r"[^A-Za-z0-9_\-]+", "_", "__".join(rel.parts))


def read_annotation(path: str | Path, positive_labels, negative_labels) -> list[tuple[float, float, int]]:
    """Read a label file with one ``start  end  label`` line per segment (seconds)."""
    positive = {s.lower() for s in positive_labels}
    negative = {s.lower() for s in negative_labels}
    rows = []
    text = Path(path).read_text(encoding="utf-8").lstrip("\ufeff")
    for line_no, line in enumerate(text.splitlines(), start=1):
        parts = line.split()
        if len(parts) < 3:
            continue
        start, end, name = float(parts[0]), float(parts[1]), parts[2].lower()
        if end <= start:
            raise ValueError(f"{path}:{line_no}: end <= start")
        if name in positive:
            rows.append((start, end, AIRCRAFT))
        elif name in negative:
            rows.append((start, end, BACKGROUND))
        else:
            raise ValueError(f"{path}:{line_no}: unknown label '{parts[2]}'")
    return rows


def segments_from_annotations(root, positive_labels, negative_labels=("background",)) -> list[Segment]:
    """Recordings with a sibling ``<name>.txt`` label file (field recordings)."""
    root = Path(root)
    segments = []
    for audio_path in find_audio(root):
        label_path = audio_path.with_suffix(".txt")
        if not label_path.exists():
            continue
        duration = librosa.get_duration(path=str(audio_path))
        rec = _recording_id(audio_path, root)
        for start, end, label in read_annotation(label_path, positive_labels, negative_labels):
            end = min(end, duration)
            segments.append(Segment(audio_path, rec, start, end, label, reaches_end=end >= duration - 1e-3))
    return segments


def segments_from_folders(positive_dir, negative_dir, group_regex: str | None = None) -> list[Segment]:
    """Files that each belong entirely to one class (public datasets).

    ``group_regex`` extracts the recording or session identifier from the file
    name (first capture group), so that all clips of one session stay in the
    same split. Without it, every file is its own recording.
    """
    pattern = re.compile(group_regex) if group_regex else None
    segments = []
    for directory, label in ((positive_dir, AIRCRAFT), (negative_dir, BACKGROUND)):
        directory = Path(directory)
        for audio_path in find_audio(directory):
            rec = _recording_id(audio_path, directory)
            if pattern is not None:
                match = pattern.search(audio_path.name)
                if match:
                    rec = match.group(1)
            duration = librosa.get_duration(path=str(audio_path))
            segments.append(Segment(audio_path, f"{CLASS_NAMES[label]}_{rec}", 0.0, duration, label, True))
    return segments


# --------------------------------------------------------------------------- #
# Recording-level split
# --------------------------------------------------------------------------- #

def split_recordings(segments: list[Segment], ratios=SPLIT_RATIOS, seed: int = SEED) -> dict[str, str]:
    """Assign every recording to train, val or test (stratified by its content).

    The split is made before windowing, so all windows of a recording fall in
    the same set.
    """
    content: dict[str, set] = {}
    for seg in segments:
        content.setdefault(seg.recording, set()).add(seg.label)
    strata: dict[tuple, list[str]] = {}
    for rec, labels in content.items():
        strata.setdefault(tuple(sorted(labels)), []).append(rec)

    rng = np.random.default_rng(seed)
    assignment = {}
    for key in sorted(strata):
        recs = sorted(strata[key])
        rng.shuffle(recs)
        n = len(recs)
        n_val = int(round(n * ratios[1]))
        n_test = int(round(n * ratios[2]))
        n_train = n - n_val - n_test
        for i, rec in enumerate(recs):
            assignment[rec] = "train" if i < n_train else ("val" if i < n_train + n_val else "test")
    return assignment


# --------------------------------------------------------------------------- #
# Windowing
# --------------------------------------------------------------------------- #

def window_starts(seg: Segment) -> list[float]:
    """Start times of the non-overlapping one-second windows of a segment.

    A final window shorter than one second is kept (and later zero-padded)
    only when the segment runs to the end of the recording.
    """
    starts, t = [], seg.start
    while t + WINDOW_SECONDS <= seg.end + 1e-9:
        starts.append(round(t, 6))
        t += WINDOW_SECONDS
    if seg.reaches_end and seg.end - t > 1.0 / SAMPLE_RATE:
        starts.append(round(t, 6))
    return starts


def overlap_starts(seg: Segment, hop: float = OVERLAP_HOP_SECONDS) -> list[float]:
    """Start times of the additional overlapping windows (sliding window, step ``hop``)."""
    starts, k = [], 1
    steps_per_window = int(round(WINDOW_SECONDS / hop))
    while seg.start + k * hop + WINDOW_SECONDS <= seg.end + 1e-9:
        if k % steps_per_window != 0:
            starts.append(round(seg.start + k * hop, 6))
        k += 1
    return starts


def plan_windows(segments: list[Segment], assignment: dict[str, str], balance_train: bool = True,
                 seed: int = SEED) -> pd.DataFrame:
    """List every window to extract; balance the training classes with overlapping windows."""
    rows = []
    for i, seg in enumerate(segments):
        split = assignment[seg.recording]
        for start in window_starts(seg):
            rows.append((i, seg.label, split, seg.recording, start, 0))

    if balance_train:
        counts = {c: sum(1 for r in rows if r[2] == "train" and r[1] == c) for c in (AIRCRAFT, BACKGROUND)}
        minority = min(counts, key=counts.get)
        deficit = max(counts.values()) - counts[minority]
        if deficit > 0 and counts[minority] > 0:
            candidates = [(i, seg.label, "train", seg.recording, start, 1)
                          for i, seg in enumerate(segments)
                          if seg.label == minority and assignment[seg.recording] == "train"
                          for start in overlap_starts(seg)]
            rng = np.random.default_rng(seed)
            if len(candidates) > deficit:
                keep = sorted(rng.choice(len(candidates), size=deficit, replace=False))
                candidates = [candidates[j] for j in keep]
            rows.extend(candidates)

    return pd.DataFrame(rows, columns=["segment", "label", "split", "recording", "start_s", "overlap"])


def write_windows(segments: list[Segment], plan: pd.DataFrame, out_dir: str | Path) -> pd.DataFrame:
    """Cut the planned windows, write them as 16 kHz mono WAV files and return the manifest."""
    out_dir = Path(out_dir)
    plan = plan.copy()
    plan["source"] = [str(segments[i].path) for i in plan["segment"]]
    records = []
    for source, group in plan.groupby("source", sort=True):
        audio = load_audio(source)
        for row in group.itertuples(index=False):
            first = int(round(row.start_s * SAMPLE_RATE))
            window = fix_length(audio[first:first + WINDOW_SAMPLES])
            name = f"{row.recording}__{int(round(row.start_s * 1000)):08d}.wav"
            rel = Path(row.split) / CLASS_NAMES[row.label] / name
            (out_dir / rel).parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(out_dir / rel), window, SAMPLE_RATE, subtype="PCM_16")
            records.append((rel.as_posix(), row.label, row.split, row.recording, row.start_s, row.overlap))
    manifest = pd.DataFrame(records, columns=MANIFEST_COLUMNS)
    manifest = manifest.sort_values(["split", "label", "path"]).reset_index(drop=True)
    manifest.to_csv(out_dir / "manifest.csv", index=False)
    return manifest


def prepare_dataset(segments: list[Segment], out_dir, balance_train: bool = True, seed: int = SEED) -> pd.DataFrame:
    """Full preparation of one dataset: split, window, balance, write."""
    if not segments:
        raise ValueError("no labeled audio found")
    assignment = split_recordings(segments, seed=seed)
    plan = plan_windows(segments, assignment, balance_train=balance_train, seed=seed)
    return write_windows(segments, plan, out_dir)


# --------------------------------------------------------------------------- #
# Datasets that are already cut and split
# --------------------------------------------------------------------------- #

_SPLIT_NAMES = {"train": "train", "augmented_train": "train", "validate": "val", "validation": "val",
                "val": "val", "test": "test"}


def manifest_from_presplit(root, positive_class: str, negative_class: str = "background") -> pd.DataFrame:
    """Index a dataset released as one-second clips in ``<class>/<split>/...`` folders."""
    root = Path(root)
    records = []
    for path in find_audio(root):
        parts = [p.lower() for p in path.relative_to(root).parts[:-1]]
        split = next((_SPLIT_NAMES[p] for p in parts if p in _SPLIT_NAMES), None)
        if positive_class.lower() in parts:
            label = AIRCRAFT
        elif negative_class.lower() in parts:
            label = BACKGROUND
        else:
            continue
        if split is None:
            continue
        overlap = int("augmented_train" in parts)
        records.append((path.relative_to(root).as_posix(), label, split, "", float("nan"), overlap))
    manifest = pd.DataFrame(records, columns=MANIFEST_COLUMNS)
    return manifest.sort_values(["split", "label", "path"]).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Manifests
# --------------------------------------------------------------------------- #

def read_manifest(path: str | Path) -> pd.DataFrame:
    """Read a manifest and resolve window paths relative to its folder."""
    path = Path(path)
    manifest = pd.read_csv(path)
    base = path.parent
    manifest["path"] = [p if Path(p).is_absolute() else str(base / p) for p in manifest["path"]]
    return manifest


def split_arrays(manifest: pd.DataFrame, split: str) -> tuple[list[str], np.ndarray]:
    part = manifest[manifest["split"] == split]
    return part["path"].tolist(), part["label"].to_numpy(dtype=np.int64)


def summarize(manifest: pd.DataFrame) -> pd.DataFrame:
    """Number of windows per class and split."""
    table = manifest.pivot_table(index="label", columns="split", values="path", aggfunc="count", fill_value=0)
    table = table.reindex(columns=[s for s in SPLITS if s in table.columns])
    table.index = [CLASS_NAMES[i] for i in table.index]
    table["total"] = table.sum(axis=1)
    return table
