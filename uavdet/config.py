"""Constants shared by every stage of the pipeline."""

SAMPLE_RATE = 16_000          # Hz; all audio is resampled to this rate
WINDOW_SECONDS = 1.0          # one decision per second
WINDOW_SAMPLES = int(SAMPLE_RATE * WINDOW_SECONDS)
OVERLAP_HOP_SECONDS = 0.2     # hop of the extra training windows of a minority class

SPLIT_RATIOS = (0.70, 0.15, 0.15)   # train / validation / test, at the recording level
SPLITS = ("train", "val", "test")

AIRCRAFT = 1                  # positive class in every metric
BACKGROUND = 0
CLASS_NAMES = {AIRCRAFT: "aircraft", BACKGROUND: "background"}

SEED = 42
