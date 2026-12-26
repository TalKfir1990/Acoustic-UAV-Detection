"""Frozen pretrained audio models used as reference backbones.

Each backbone turns a one-second, 16 kHz waveform into a single embedding
vector (the mean over time of its output frames).
"""

from __future__ import annotations

import numpy as np

from .audio import load_window
from .config import SAMPLE_RATE

YAMNET_HANDLE = "https://tfhub.dev/google/yamnet/1"
AST_CHECKPOINT = "MIT/ast-finetuned-audioset-10-10-0.4593"
WAV2VEC2_CHECKPOINT = "facebook/wav2vec2-base"


class YAMNetBackbone:
    """YAMNet (MobileNetV1, AudioSet); 1024-dimensional embedding."""
    name, dim = "yamnet", 1024

    def __init__(self):
        import tensorflow_hub as hub
        self._model = hub.load(YAMNET_HANDLE)

    def embed(self, waveforms) -> np.ndarray:
        import tensorflow as tf
        out = []
        for waveform in waveforms:
            _, embeddings, _ = self._model(tf.convert_to_tensor(waveform, dtype=tf.float32))
            out.append(embeddings.numpy().mean(axis=0))
        return np.stack(out).astype(np.float32)

    def size_bytes(self) -> int:
        import tensorflow as tf
        variables = getattr(self._model, "weights", None) or getattr(self._model, "variables", [])
        return int(sum(int(np.prod(v.shape)) * tf.as_dtype(v.dtype).size for v in variables))


class _TorchBackbone:
    def __init__(self):
        import torch
        self._torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def size_bytes(self) -> int:
        params = sum(p.nelement() * p.element_size() for p in self._model.parameters())
        buffers = sum(b.nelement() * b.element_size() for b in self._model.buffers())
        return int(params + buffers)


class ASTBackbone(_TorchBackbone):
    """Audio Spectrogram Transformer fine-tuned on AudioSet; 768-dimensional embedding."""
    name, dim = "ast", 768

    def __init__(self, pretrained: bool = True):
        super().__init__()
        from transformers import ASTConfig, ASTFeatureExtractor, ASTForAudioClassification
        if pretrained:
            self._processor = ASTFeatureExtractor.from_pretrained(AST_CHECKPOINT)
            self._model = ASTForAudioClassification.from_pretrained(AST_CHECKPOINT)
        else:  # untrained weights (smoke test)
            self._processor = ASTFeatureExtractor()
            self._model = ASTForAudioClassification(ASTConfig())
        self._model.to(self.device).eval()

    def embed(self, waveforms) -> np.ndarray:
        inputs = self._processor(list(waveforms), sampling_rate=SAMPLE_RATE, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with self._torch.inference_mode():
            hidden = self._model(**inputs, output_hidden_states=True).hidden_states[-1]
        return hidden.mean(dim=1).cpu().numpy().astype(np.float32)


class Wav2Vec2Backbone(_TorchBackbone):
    """wav2vec 2.0 base (self-supervised, LibriSpeech); 768-dimensional embedding."""
    name, dim = "wav2vec2", 768

    def __init__(self, pretrained: bool = True):
        super().__init__()
        from transformers import Wav2Vec2Config, Wav2Vec2FeatureExtractor, Wav2Vec2Model
        if pretrained:
            self._processor = Wav2Vec2FeatureExtractor.from_pretrained(WAV2VEC2_CHECKPOINT)
            self._model = Wav2Vec2Model.from_pretrained(WAV2VEC2_CHECKPOINT)
        else:  # untrained weights (smoke test)
            self._processor = Wav2Vec2FeatureExtractor()
            self._model = Wav2Vec2Model(Wav2Vec2Config())
        self._model.to(self.device).eval()

    def embed(self, waveforms) -> np.ndarray:
        inputs = self._processor(list(waveforms), sampling_rate=SAMPLE_RATE, return_tensors="pt", padding=True)
        with self._torch.inference_mode():
            hidden = self._model(input_values=inputs.input_values.to(self.device)).last_hidden_state
        return hidden.mean(dim=1).cpu().numpy().astype(np.float32)


BACKBONES = {"yamnet": YAMNetBackbone, "ast": ASTBackbone, "wav2vec2": Wav2Vec2Backbone}


def get_backbone(name: str):
    if name not in BACKBONES:
        raise ValueError(f"unknown backbone '{name}'; choose from {sorted(BACKBONES)}")
    return BACKBONES[name]()


def extract(backbone, paths, batch_size: int = 4, progress: bool = True) -> np.ndarray:
    """Embeddings for a list of prepared one-second windows."""
    paths = list(paths)
    starts = range(0, len(paths), batch_size)
    if progress:
        from tqdm import tqdm
        starts = tqdm(starts, desc=backbone.name, unit="batch")
    features = [backbone.embed([load_window(p) for p in paths[i:i + batch_size]]) for i in starts]
    return np.vstack(features) if features else np.zeros((0, backbone.dim), dtype=np.float32)
