"""Evaluate open-world Random Forest across monitored sites and unmonitored."""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support

from rf_open_world_binary import evaluate_binary
from rf_open_world_multi_feature_selection import RESULTS_DIR, get_split, make_model


def main():
    X_train, X_test, y_train, y_test = get_split()
    model = make_model().fit(X_train, y_train)
    y_pred = model.predict(X_test)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="macro", zero_division=0
    )
    scores = {
        "accuracy": accuracy_score(y_test, y_pred),
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1": f1,
    }
    print(f"Training samples: {len(y_train):,}; test samples: {len(y_test):,}")
    for metric, value in scores.items():
        print(f"{metric}: {value:.4f} ({value:.2%})")
    print(classification_report(y_test, y_pred, digits=4, zero_division=0))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output = RESULTS_DIR / "final_test_metrics.csv"
    pd.DataFrame([scores]).to_csv(output, index=False)
    print(f"Saved: {output}")

    # Sum probability across monitored websites for the ROC and PR curves.
    unmonitored_index = list(model.classes_).index(-1)
    y_score = 1.0 - model.predict_proba(X_test)[:, unmonitored_index]
    print("\nBinary diagnostics from the multiclass model")
    evaluate_binary(
        np.where(y_test == -1, -1, 1),
        np.where(y_pred == -1, -1, 1),
        y_score,
        RESULTS_DIR,
        "open_world_binary_diagnostics.csv",
        "Random Forest — Open-World Multiclass (collapsed)",
    )


if __name__ == "__main__":
    main()
