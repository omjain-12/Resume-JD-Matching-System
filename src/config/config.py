from dataclasses import dataclass, field
from typing import List


@dataclass
class AppConfig:
    """Configuration for model training and inference."""

    model_dir: str = "artifacts/model"
    vocab_size: int = 20000
    sequence_length: int = 256
    embedding_dim: int = 128
    job_taxonomy: List[str] = field(default_factory=lambda: [
        "System Administrator",
        "Database Administrator",
        "Web Developer",
        "Security Analyst",
        "Network Administrator",
        "Data Scientist",
        "DevOps Engineer",
        "Cloud Engineer",
        "Machine Learning Engineer",
        "Software Engineer",
    ])

    @classmethod
    def default(cls) -> "AppConfig":
        return cls()
