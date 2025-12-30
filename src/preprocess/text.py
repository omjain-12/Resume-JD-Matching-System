import tensorflow as tf


def standardize(text: tf.Tensor) -> tf.Tensor:
    """Lowercase and strip URLs, punctuation, digits, and extra whitespace."""

    text = tf.strings.lower(text)
    text = tf.strings.regex_replace(text, r"http\S+|www\S+", " ")
    text = tf.strings.regex_replace(text, r"[^a-z0-9\s]", " ")
    text = tf.strings.regex_replace(text, r"\d+", " ")
    text = tf.strings.regex_replace(text, r"\s+", " ")
    return tf.strings.strip(text)
