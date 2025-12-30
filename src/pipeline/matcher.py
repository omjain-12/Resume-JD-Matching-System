from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import tensorflow as tf

from src.config.config import AppConfig
from src.models.similarity import cosine_scores


@dataclass
class Matcher:
    encoder: tf.keras.Model
    config: AppConfig

    def __post_init__(self) -> None:
        taxonomy = tf.constant(self.config.job_taxonomy)
        self._job_embeddings = self.encoder(taxonomy)

    def score_pair(self, resume_text: str, jd_text: str) -> float:
        pairs = tf.constant([resume_text]), tf.constant([jd_text])
        resume_emb = self.encoder(pairs[0])
        jd_emb = self.encoder(pairs[1])
        score = cosine_scores(resume_emb, jd_emb)
        return float(score.numpy()[0])

    def top_matches(self, resume_text: str, top_k: int = 5) -> List[Tuple[str, float]]:
        resume_emb = self.encoder(tf.constant([resume_text]))
        sims = cosine_scores(resume_emb, self._job_embeddings)[0].numpy()
        indices = np.argsort(sims)[::-1][:top_k]
        return [(self.config.job_taxonomy[i], float(sims[i])) for i in indices]
