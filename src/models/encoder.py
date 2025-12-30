from typing import Optional

import tensorflow as tf

from src.config.config import AppConfig
from src.preprocess.text import standardize


def build_encoder(config: AppConfig) -> tf.keras.Model:
    """Create a lightweight text encoder using Keras primitives."""
    text_input = tf.keras.Input(shape=(), dtype=tf.string, name="text")

    vectorizer = tf.keras.layers.TextVectorization(
        max_tokens=config.vocab_size,
        output_mode="int",
        output_sequence_length=config.sequence_length,
        standardize=standardize,
        name="text_vectorizer",
    )

    # Placeholder to be adapted on data before training.
    tokens = vectorizer(text_input)
    embedding = tf.keras.layers.Embedding(
        input_dim=config.vocab_size,
        output_dim=config.embedding_dim,
        embeddings_initializer="uniform",
        name="token_embedding",
    )(tokens)
    pooled = tf.keras.layers.GlobalAveragePooling1D()(embedding)
    normalized = tf.keras.layers.Lambda(lambda x: tf.math.l2_normalize(x, axis=1), name="unit_norm")(pooled)

    model = tf.keras.Model(inputs=text_input, outputs=normalized, name="text_encoder")
    return model


def save_encoder(model: tf.keras.Model, model_dir: str) -> None:
    model.save(model_dir)


def load_encoder(model_dir: str) -> Optional[tf.keras.Model]:
    try:
        return tf.keras.models.load_model(model_dir)
    except Exception:
        return None
