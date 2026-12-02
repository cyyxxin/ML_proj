"""SVM feature selection, train/test split, and scaling."""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent.parent
FEATURES_PATH = ROOT / "features" / "monitored_20" / "features.csv"
RESULTS_DIR = ROOT / "results" / "svm"


# Same 17 features Random Forest settled on, reused for consistency.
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
    # Same split as Random Forest, so both models see the same rows.
    return train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)


def get_scaled_split():
    # Fit the scaler on train only, so test data never leaks into it.
    X_train, X_test, y_train, y_test = get_split()
    scaler = StandardScaler().fit(X_train)
    X_train_scaled = scaler.transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, y_train, y_test


def make_model(kernel="rbf", C=100, gamma="scale"):
    # Best params found by svm_model_selection.py.
    return SVC(kernel=kernel, C=C, gamma=gamma, random_state=42)


if __name__ == "__main__":
    X, y = load_data()
    print(f"SVM selected features ({X.shape[1]}):")
    for col in X.columns:
        print(" -", col)
    print(f"Samples: {len(y):,}; website classes: {y.nunique()}")
