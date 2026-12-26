"""Metric-learning head: a small projection network trained with a triplet loss.

Anchor and positive are aircraft windows; the negative is a background window.
The projection maps a backbone embedding to a 128-dimensional, L2-normalized
vector on which the same classifiers are then trained.
"""

from __future__ import annotations

import numpy as np
import tensorflow as tf
from tensorflow.keras import Model, layers

from .config import AIRCRAFT, BACKGROUND, SEED

EMBEDDING_DIM = 128
MARGIN = 0.5
LEARNING_RATE = 1e-4
EPOCHS = 10
TRIPLETS_PER_EPOCH = 1000
BATCH_SIZE = 32
DROPOUT = 0.3


@tf.keras.utils.register_keras_serializable(package="uavdet")
class L2Normalize(layers.Layer):
    def call(self, inputs):
        return tf.math.l2_normalize(inputs, axis=1)


def build_projection(input_dim: int, embedding_dim: int = EMBEDDING_DIM) -> Model:
    """Dense 512-256-128 network with dropout and L2 normalization at the output."""
    inp = layers.Input(shape=(input_dim,))
    x = layers.Dense(512, activation="relu")(inp)
    x = layers.Dropout(DROPOUT)(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(DROPOUT)(x)
    x = layers.Dense(embedding_dim)(x)
    return Model(inp, L2Normalize()(x), name="triplet_projection")


def triplet_loss(anchor, positive, negative, margin: float = MARGIN):
    pos_dist = tf.reduce_sum(tf.square(anchor - positive), axis=-1)
    neg_dist = tf.reduce_sum(tf.square(anchor - negative), axis=-1)
    return tf.reduce_mean(tf.maximum(0.0, pos_dist - neg_dist + margin))


def fit_projection(features: np.ndarray, labels, epochs: int = EPOCHS,
                   triplets_per_epoch: int = TRIPLETS_PER_EPOCH, batch_size: int = BATCH_SIZE,
                   seed: int = SEED, verbose: bool = True) -> Model:
    """Train the projection on randomly sampled (aircraft, aircraft, background) triplets."""
    tf.keras.utils.set_random_seed(seed)
    rng = np.random.default_rng(seed)
    features = np.asarray(features, dtype=np.float32)
    labels = np.asarray(labels)
    aircraft = np.flatnonzero(labels == AIRCRAFT)
    background = np.flatnonzero(labels == BACKGROUND)
    if len(aircraft) < 2 or len(background) < 1:
        raise ValueError("triplets need at least two aircraft windows and one background window")

    model = build_projection(features.shape[1])
    optimizer = tf.keras.optimizers.Adam(LEARNING_RATE)

    for epoch in range(epochs):
        anchors = rng.choice(aircraft, size=triplets_per_epoch)
        offsets = rng.integers(1, len(aircraft), size=triplets_per_epoch)
        positives = aircraft[(np.searchsorted(aircraft, anchors) + offsets) % len(aircraft)]
        negatives = rng.choice(background, size=triplets_per_epoch)
        order = rng.permutation(triplets_per_epoch)
        losses = []
        for start in range(0, triplets_per_epoch, batch_size):
            batch = order[start:start + batch_size]
            with tf.GradientTape() as tape:
                loss = triplet_loss(model(features[anchors[batch]], training=True),
                                    model(features[positives[batch]], training=True),
                                    model(features[negatives[batch]], training=True))
            grads = tape.gradient(loss, model.trainable_variables)
            optimizer.apply_gradients(zip(grads, model.trainable_variables))
            losses.append(float(loss))
        if verbose:
            print(f"triplet epoch {epoch + 1}/{epochs} - loss {np.mean(losses):.4f}")
    return model


def project(model: Model, features: np.ndarray, batch_size: int = 256) -> np.ndarray:
    return model.predict(np.asarray(features, dtype=np.float32), batch_size=batch_size, verbose=0)
