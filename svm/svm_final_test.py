"""Reproduce the established final SVM test configuration (rbf, C=100, scale).

For strict holdout evaluation, do not change features/hyperparameters based
on this test result. Re-running the same test only reproduces the evaluation.
"""
import pandas as pd
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, classification_report)
from svm_feature_selection import get_scaled_split, make_model, RESULTS_DIR


def main():
    X_train, X_test, y_train, y_test = get_scaled_split()
    model = make_model()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    scores = {
        "accuracy": accuracy_score(y_test, y_pred),
        "macro_precision": precision_score(y_test, y_pred, average="macro", zero_division=0),
        "macro_recall": recall_score(y_test, y_pred, average="macro", zero_division=0),
        "macro_f1": f1_score(y_test, y_pred, average="macro", zero_division=0),
    }
    print(f"Training samples: {len(y_train):,}; test samples: {len(y_test):,}")
    for metric, value in scores.items():
        print(f"{metric}: {value:.4f} ({value:.2%})")
    print("\nClassification report (95 original website classes):")
    print(classification_report(y_test, y_pred, digits=4, zero_division=0))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([scores]).to_csv(RESULTS_DIR / "final_test_metrics.csv", index=False)
    print(f"Saved: {RESULTS_DIR / 'final_test_metrics.csv'}")


if __name__ == "__main__":
    main()
