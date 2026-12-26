"""Tiny raw-waveform networks: Mini-SE-Net and its two variants.

All three networks take a peak-normalized one-second waveform (16,000 samples)
and end with the same classifier: global average pooling followed by dense
layers of 32, 16 and 2 units.
"""

from __future__ import annotations

import numpy as np
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import Model, layers

from .config import AIRCRAFT, SEED, WINDOW_SAMPLES

SE_REDUCTION = 8
LEARNING_RATE = 3e-4
BATCH_SIZE = 32
MAX_EPOCHS = 30
EARLY_STOPPING_PATIENCE = 10
LR_PATIENCE = 3
LR_FACTOR = 0.5
CALIBRATION_WINDOWS = 200


# --------------------------------------------------------------------------- #
# Architectures
# --------------------------------------------------------------------------- #

@tf.keras.utils.register_keras_serializable(package="uavdet")
class LayerNorm(layers.Layer):
    """Layer normalization over the channels of each time step.

    Written with element-wise operations that all have int8 kernels, so the
    quantized model runs without floating-point arithmetic.
    """

    def __init__(self, epsilon: float = 1e-3, **kwargs):
        super().__init__(**kwargs)
        self.epsilon = epsilon

    def build(self, input_shape):
        channels = int(input_shape[-1])
        self.gamma = self.add_weight(name="gamma", shape=(channels,), initializer="ones")
        self.beta = self.add_weight(name="beta", shape=(channels,), initializer="zeros")

    def call(self, inputs):
        mean = tf.reduce_mean(inputs, axis=-1, keepdims=True)
        variance = tf.reduce_mean(tf.math.squared_difference(inputs, mean), axis=-1, keepdims=True)
        return (inputs - mean) * tf.math.rsqrt(variance + self.epsilon) * self.gamma + self.beta

    def get_config(self):
        return {**super().get_config(), "epsilon": self.epsilon}


def _conv_block(x, filters: int, dilation: int = 1, norm: bool = True, pool: bool = True):
    x = layers.Conv1D(filters, 3, padding="same", dilation_rate=dilation, activation="relu")(x)
    if norm:
        x = LayerNorm()(x)
    if pool:
        x = layers.MaxPooling1D(2)(x)
    return x


def _squeeze_excitation(x, reduction: int = SE_REDUCTION):
    channels = x.shape[-1]
    w = layers.GlobalAveragePooling1D()(x)
    w = layers.Dense(channels // reduction, activation="relu")(w)
    w = layers.Dense(channels, activation="sigmoid")(w)
    w = layers.Reshape((1, channels))(w)
    return layers.Multiply()([x, w])


def _classifier(x, n_classes: int):
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(32, activation="relu")(x)
    x = layers.Dense(16, activation="relu")(x)
    return layers.Dense(n_classes, activation="softmax")(x)


def build_mini_se_net(input_len: int = WINDOW_SAMPLES, n_classes: int = 2) -> Model:
    """Mini-SE-Net: two Conv(32) blocks with a squeeze-and-excitation block between them."""
    inp = layers.Input(shape=(input_len, 1))
    x = _conv_block(inp, 32)
    x = _squeeze_excitation(x)
    x = _conv_block(x, 32)
    return Model(inp, _classifier(x, n_classes), name="mini_se_net")


def build_global_tinyml(input_len: int = WINDOW_SAMPLES, n_classes: int = 2) -> Model:
    """Global-TinyML: two Conv(16) blocks, no squeeze-and-excitation."""
    inp = layers.Input(shape=(input_len, 1))
    x = _conv_block(inp, 16)
    x = _conv_block(x, 16, norm=False)
    return Model(inp, _classifier(x, n_classes), name="global_tinyml")


def build_mini_dilated(input_len: int = WINDOW_SAMPLES, n_classes: int = 2) -> Model:
    """Mini-Dilated: Conv(16/32/32) blocks with dilation rates 1, 2 and 4, pooling after the first and last."""
    inp = layers.Input(shape=(input_len, 1))
    x = _conv_block(inp, 16, dilation=1)
    x = _conv_block(x, 32, dilation=2, pool=False)
    x = _conv_block(x, 32, dilation=4)
    return Model(inp, _classifier(x, n_classes), name="mini_dilated")


ARCHITECTURES = {
    "mini_se_net": build_mini_se_net,
    "global_tinyml": build_global_tinyml,
    "mini_dilated": build_mini_dilated,
}
PARAMETER_COUNTS = {"mini_se_net": 5270, "global_tinyml": 1986, "mini_dilated": 6514}


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #

def train(model: Model, x_train, y_train, x_val, y_val, epochs: int = MAX_EPOCHS,
          batch_size: int = BATCH_SIZE, seed: int = SEED, verbose: int = 2):
    """Train with Adam and class-weighted cross-entropy; keep the best validation weights."""
    tf.keras.utils.set_random_seed(seed)
    classes = np.unique(y_train)
    weights = compute_class_weight("balanced", classes=classes, y=y_train)
    class_weight = {int(c): float(w) for c, w in zip(classes, weights)}

    model.compile(optimizer=tf.keras.optimizers.Adam(LEARNING_RATE),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=EARLY_STOPPING_PATIENCE,
                                         restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=LR_PATIENCE, factor=LR_FACTOR),
    ]
    return model.fit(x_train, y_train, validation_data=(x_val, y_val), epochs=epochs,
                     batch_size=batch_size, class_weight=class_weight, callbacks=callbacks, verbose=verbose)


# --------------------------------------------------------------------------- #
# Full 8-bit integer quantization
# --------------------------------------------------------------------------- #

def to_int8_tflite(model: Model, calibration_windows, n_calibration: int = CALIBRATION_WINDOWS,
                   seed: int = SEED) -> bytes:
    """Convert to a fully int8 TensorFlow Lite model (weights, activations, input and output)."""
    rng = np.random.default_rng(seed)
    n = min(n_calibration, len(calibration_windows))
    indices = np.sort(rng.choice(len(calibration_windows), size=n, replace=False))

    def representative_dataset():
        for i in indices:
            yield [np.asarray(calibration_windows[i:i + 1], dtype=np.float32)]

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_dataset
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    return converter.convert()


def _make_interpreter(model_content: bytes):
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        Interpreter = tf.lite.Interpreter
    return Interpreter(model_content=model_content)


class Int8Model:
    """Runs an int8 TensorFlow Lite model one window at a time (batch size 1)."""

    def __init__(self, model_content: bytes):
        self.size_bytes = len(model_content)
        self._interpreter = _make_interpreter(model_content)
        self._interpreter.allocate_tensors()
        self._input = self._interpreter.get_input_details()[0]
        self._output = self._interpreter.get_output_details()[0]
        self._in_scale, self._in_zero = self._input["quantization"]
        self._out_scale, self._out_zero = self._output["quantization"]

    @classmethod
    def from_file(cls, path):
        with open(path, "rb") as f:
            return cls(f.read())

    def predict_one(self, window: np.ndarray) -> np.ndarray:
        """Class probabilities for one float window of shape (WINDOW_SAMPLES,) or (WINDOW_SAMPLES, 1)."""
        x = np.asarray(window, dtype=np.float32).reshape(self._input["shape"])
        q = np.clip(np.round(x / self._in_scale + self._in_zero), -128, 127).astype(np.int8)
        self._interpreter.set_tensor(self._input["index"], q)
        self._interpreter.invoke()
        out = self._interpreter.get_tensor(self._output["index"])[0].astype(np.float32)
        return (out - self._out_zero) * self._out_scale

    def predict_proba(self, windows) -> np.ndarray:
        return np.stack([self.predict_one(windows[i]) for i in range(len(windows))])

    def tensor_types(self) -> set[str]:
        """Data types of the tensors in the model (no float32 in an integer-only model)."""
        return {np.dtype(t["dtype"]).name for t in self._interpreter.get_tensor_details()}


def decide(probabilities: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Decision (class with the highest output) and aircraft score for the AUC."""
    return probabilities.argmax(axis=1), probabilities[:, AIRCRAFT]
