"""Logistic Regression-specific feature selection, shared splits, and scaled pipeline."""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent.parent
FEATURES_PATH = ROOT / "features" / "monitored_20" / "features.csv"
OPEN_WORLD_PATH = ROOT / "open_world" / "features" / "features.csv"
RESULTS_DIR = ROOT / "results" / "logistic_regression"

REMOVE_FEATURES = [
    "f3_incoming_fraction",
    "f8_sum_packet_counts",
    "f20_outgoing_first30",
    "f13_min_concentration",
    "f6_median_concentration",
    "f12_max_concentration",
    "f22_mean_interarrival_time",
]


def get_feature_columns(df):
    available = [col for col in df.columns if col.startswith("f") and col[1:2].isdigit()]
    columns = [col for col in available if col not in REMOVE_FEATURES]
    if len(columns) != 17:
        raise ValueError(f"Expected 17 selected features, got {len(columns)}")
    return columns


def load_closed_world_data():
    if not FEATURES_PATH.is_file():
        raise FileNotFoundError(f"Missing {FEATURES_PATH}. Run python3 feature_extraction.py first.")
    df = pd.read_csv(FEATURES_PATH)
    columns = get_feature_columns(df)
    X = df[columns]
    y = df["website_label"]
    return X, y


def get_closed_world_split():
    X, y = load_closed_world_data()
    return train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)


def load_open_world_data():
    if not OPEN_WORLD_PATH.is_file():
        raise FileNotFoundError(f"Missing {OPEN_WORLD_PATH}. Run python3 feature_extraction.py first.")
    df = pd.read_csv(OPEN_WORLD_PATH)
    columns = get_feature_columns(df)
    X = df[columns]
    y = df["open_world_label"]  # 1 for monitored, -1 for unmonitored
    return X, y


def get_open_world_split():
    X, y = load_open_world_data()
    return train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)


def make_model():
    # StandardScaler is mandatory for Logistic Regression optimization stability and convergence
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=1.0,
            max_iter=1000,
            random_state=42,
        )
    )
