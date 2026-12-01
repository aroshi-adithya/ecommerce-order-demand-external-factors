import pandas as pd
from src.config.config import DATA_RAW_PATH


def preprocess_run() -> pd.DataFrame:
    """Step 1: read the raw file, parse dates, drop empty and invalid rows."""
    df = pd.read_csv(DATA_RAW_PATH)
    df["date"] = pd.to_datetime(df["date"])
    df = df.dropna()
    df = df[df["orders"] >= 0]
    df = df[df["marketing_spend"] >= 0]
    df["rainfall_mm"] = df["rainfall_mm"].clip(lower=0)       # rainfall cannot be negative
    return df.reset_index(drop=True)
