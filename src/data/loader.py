from typing import Tuple

import pandas as pd


def load_pairs(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if "resume" not in df.columns or "job_description" not in df.columns:
        raise ValueError("CSV must include 'resume' and 'job_description' columns")
    if "match_score" not in df.columns:
        df["match_score"] = 100.0
    df = df[["resume", "job_description", "match_score"]].dropna()
    df["match_score"] = df["match_score"].astype(float).clip(0, 100)
    return df


def split_train_val(df: pd.DataFrame, val_ratio: float = 0.1) -> Tuple[pd.DataFrame, pd.DataFrame]:
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    cutoff = int(len(df) * (1 - val_ratio))
    return df.iloc[:cutoff], df.iloc[cutoff:]
