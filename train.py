import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from src.config.config import AppConfig
from src.data.loader import load_pairs, split_train_val
from src.models.encoder import build_encoder, save_encoder


def prepare_datasets(df: pd.DataFrame, batch_size: int = 32) -> tuple[tf.data.Dataset, tf.data.Dataset]:
    train_df, val_df = split_train_val(df)

    def _make_ds(frame: pd.DataFrame) -> tf.data.Dataset:
        targets = frame["match_score"].astype(float).to_numpy() / 100.0
        targets = (targets * 2.0) - 1.0  # scale to [-1, 1]
        ds = tf.data.Dataset.from_tensor_slices(
            (
                {
                    "resume_text": frame["resume"].astype(str).to_numpy(),
                    "job_text": frame["job_description"].astype(str).to_numpy(),
                },
                targets,
            )
        )
        return ds.shuffle(len(frame)).batch(batch_size).prefetch(tf.data.AUTOTUNE)

    return _make_ds(train_df), _make_ds(val_df)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a lightweight TF/Keras resume-JD matcher")
    parser.add_argument("--train_csv", default="data/sample_train.csv", help="Path to training CSV")
    parser.add_argument("--model_dir", default=None, help="Where to save the encoder (defaults to config.model_dir)")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    args = parser.parse_args()

    config = AppConfig.default()
    if args.model_dir:
        config.model_dir = args.model_dir

    df = load_pairs(args.train_csv)
    train_ds, val_ds = prepare_datasets(df, batch_size=args.batch_size)

    encoder = build_encoder(config)
    vectorizer = encoder.get_layer("text_vectorizer")
    text_corpus = pd.concat([df["resume"], df["job_description"]]).astype(str).to_numpy()
    vectorizer.adapt(tf.data.Dataset.from_tensor_slices(text_corpus).batch(256))

    resume_input = tf.keras.Input(shape=(), dtype=tf.string, name="resume_text")
    jd_input = tf.keras.Input(shape=(), dtype=tf.string, name="job_text")
    resume_emb = encoder(resume_input)
    jd_emb = encoder(jd_input)
    cosine = tf.keras.layers.Dot(axes=1, normalize=False, name="cosine_similarity")([resume_emb, jd_emb])

    model = tf.keras.Model(inputs=[resume_input, jd_input], outputs=cosine)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="mse",
        metrics=[tf.keras.metrics.MeanSquaredError(name="mse")],
    )

    callbacks = [tf.keras.callbacks.EarlyStopping(patience=2, restore_best_weights=True, monitor="val_mse")]

    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks)

    Path(config.model_dir).parent.mkdir(parents=True, exist_ok=True)
    save_encoder(encoder, config.model_dir)
    print(f"Saved encoder to {config.model_dir}")


if __name__ == "__main__":
    main()
