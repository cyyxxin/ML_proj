"""Open-world binary SVM, features, train/test split, and scaling"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from svm_feature_selection import (
    get_feature_columns,
)  # same 17 features as closed world

ROOT = Path(__file__).resolve().parent.parent
FEATURES_PATH = ROOT / "open_world" / "features" / "features.csv"
RESULTS_DIR = ROOT / "results" / "svm" / "open_world_binary"


def load_data():
    if not FEATURES_PATH.is_file():
        raise FileNotFoundError(
            f"Missing {FEATURES_PATH}. Run python3 feature_extraction.py first."
        )
    df = pd.read_csv(FEATURES_PATH)
    columns = get_feature_columns(df)
    # url_id / website_label are deliberately excluded: they reveal the label.
    X = df[columns]
    y = df["open_world_label"]
    return X, y


def get_split():
    X, y = load_data()
    return train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)


def get_scaled_split():
    # Fit the scaler on train only, so test data never leaks into it.
    X_train, X_test, y_train, y_test = get_split()
    scaler = StandardScaler().fit(X_train)
    X_train_scaled = scaler.transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, y_train, y_test


def make_model(kernel="rbf", C=10, gamma=1):
    # Best params found by svm_open_world_binary_model_selection.py.
    return SVC(kernel=kernel, C=C, gamma=gamma, random_state=42)


if __name__ == "__main__":
    X, y = load_data()
    print(f"Open-world binary SVM features ({X.shape[1]}):")
    for col in X.columns:
        print(" -", col)
    print(f"Samples: {len(y):,}")
    print(y.value_counts().to_string())
