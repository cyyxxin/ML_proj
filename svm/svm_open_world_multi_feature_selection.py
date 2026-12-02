"""Open-world multi-class SVM (95 websites + unmonitored), features, split, and scaling"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from svm_feature_selection import (
    get_feature_columns,
)  # same 17 features as closed world
from svm_open_world_binary_feature_selection import FEATURES_PATH, ROOT

RESULTS_DIR = ROOT / "results" / "svm" / "open_world_multi"


def load_data():
    if not FEATURES_PATH.is_file():
        raise FileNotFoundError(
            f"Missing {FEATURES_PATH}. Run python3 feature_extraction.py first."
        )
    df = pd.read_csv(FEATURES_PATH)
    columns = get_feature_columns(df)
    # url_id / open_world_label are deliberately excluded: they reveal the label.
    X = df[columns]
    y = df["website_label"]  # 0-94 = monitored sites, -1 = unmonitored (96 classes)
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


def make_model(kernel="rbf", C=100, gamma=0.1):
    # Best params found by svm_open_world_multi_model_selection.py.
    return SVC(kernel=kernel, C=C, gamma=gamma, random_state=42)


if __name__ == "__main__":
    X, y = load_data()
    print(f"Open-world multi-class SVM features ({X.shape[1]}):")
    for col in X.columns:
        print(" -", col)
    print(f"Samples: {len(y):,}; classes: {y.nunique()}")
    print(y.value_counts().head().to_string())
