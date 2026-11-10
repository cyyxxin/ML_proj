"""Random Forest-specific feature selection and shared train/test split."""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
FEATURES_PATH = ROOT / "features" / "monitored_20" / "features.csv"
RESULTS_DIR = ROOT / "results" / "random_forest"


REMOVE_FEATURES = [
    "f3_incoming_fraction",        # f2 + f3 = 1
    "f8_sum_packet_counts",        # f8 = 2 * f10
    "f20_outgoing_first30",       # f19 + f20 = 30 on these traces
    "f13_min_concentration",      # low variability/importance
    "f6_median_concentration",    # removed based on RF CV tests
    "f12_max_concentration",      # removed based on RF CV tests
    "f22_mean_interarrival_time", # removing slightly improved RF CV
]


def get_feature_columns(df):
    available = [col for col in df.columns if col.startswith("f") and col[1:2].isdigit()]
    missing = set(REMOVE_FEATURES) - set(available)
    if missing:
        raise ValueError(f"Missing expected features: {sorted(missing)}")
    columns = [col for col in available if col not in REMOVE_FEATURES]
    if len(columns) != 17:
        raise ValueError(f"Expected 17 selected features, got {len(columns)}")
    return columns


def load_data():
    if not FEATURES_PATH.is_file():
        raise FileNotFoundError(
            f"Missing {FEATURES_PATH}. Run python3 feature_extraction.py first."
        )
    df = pd.read_csv(FEATURES_PATH)
    if "website_label" not in df.columns:
        raise ValueError("CSV must contain website_label as the target column")
    columns = get_feature_columns(df)
    # url_id is deliberately excluded: it directly reveals the website label.
    X = df[columns]
    y = df["website_label"]
    return X, y


def get_split():
    X, y = load_data()
    return train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)


def make_model():
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        max_features="sqrt",
        min_samples_leaf=1,
        min_samples_split=2,
        random_state=42,
        n_jobs=-1,
    )


if __name__ == "__main__":
    X, y = load_data()
    print(f"RF selected features ({X.shape[1]}):")
    for col in X.columns:
        print(" -", col)
    print(f"Samples: {len(y):,}; website classes: {y.nunique()}")
