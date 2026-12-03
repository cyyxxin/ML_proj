"""Check that the closed-world feature set also works for open-world LR and SVM.

5-fold CV on the open-world training split only (test set is never used).
"""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent
FEATURES_PATH = ROOT / "open_world" / "features" / "features.csv"
RESULTS_DIR = ROOT / "results"

REDUNDANT = ["f3_incoming_fraction", "f8_sum_packet_counts", "f20_outgoing_first30"]
RF_BASED = ["f13_min_concentration", "f6_median_concentration",
            "f12_max_concentration", "f22_mean_interarrival_time"]


def main():
    df = pd.read_csv(FEATURES_PATH)
    all24 = [c for c in df.columns if c.startswith("f") and c[1:2].isdigit()]
    feature_sets = {
        "all 24": all24,
        "21 (drop redundant)": [c for c in all24 if c not in REDUNDANT],
        "17 (current)": [c for c in all24 if c not in REDUNDANT + RF_BASED],
    }

    # Same hyperparameters as the open-world make_model() defaults
    tasks = {
        "SVM binary": ("open_world_label", SVC(C=10, gamma=1, random_state=42), "f1"),
        "LR binary": ("open_world_label", LogisticRegression(max_iter=1000, random_state=42), "f1"),
        "SVM multi": ("website_label", SVC(C=100, gamma=0.1, random_state=42), "accuracy"),
    }

    rows = []
    for task, (label, clf, metric) in tasks.items():
        X_train, _, y_train, _ = train_test_split(
            df[all24], df[label], test_size=0.20, random_state=42, stratify=df[label]
        )
        model = make_pipeline(StandardScaler(), clf)
        for name, cols in feature_sets.items():
            scores = cross_val_score(model, X_train[cols], y_train, cv=5, scoring=metric, n_jobs=-1)
            rows.append({"task": task, "metric": metric, "features": name,
                         "cv_mean": round(scores.mean(), 4), "cv_std": round(scores.std(), 4)})
            print(rows[-1])

    results = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output = RESULTS_DIR / "open_world_feature_comparison.csv"
    results.to_csv(output, index=False)
    print(results.to_string(index=False))
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
