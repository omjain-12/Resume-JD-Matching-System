import tensorflow as tf


def cosine_scores(emb_a: tf.Tensor, emb_b: tf.Tensor) -> tf.Tensor:
    sim = tf.reduce_sum(emb_a * emb_b, axis=1)
    clipped = tf.clip_by_value(sim, -1.0, 1.0)
    return (clipped + 1.0) * 50.0
