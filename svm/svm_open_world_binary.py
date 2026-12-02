"""Final open-world binary SVM test"""

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)
from svm_open_world_binary_feature_selection import (
    get_scaled_split,
    make_model,
    RESULTS_DIR,
)


def main():
    X_train, X_test, y_train, y_test = get_scaled_split()
    model = make_model()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[-1, 1]).ravel()
    scores = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, pos_label=1),
        "recall_tpr": recall_score(y_test, y_pred, pos_label=1),
        "f1": f1_score(y_test, y_pred, pos_label=1),
    }
    print(f"Training samples: {len(y_train):,}; test samples: {len(y_test):,}")
    print(f"Confusion matrix: TP={tp}  FN={fn}  FP={fp}  TN={tn}")
    for metric, value in scores.items():
        print(f"{metric}: {value:.4f} ({value:.2%})")
    print("\nClassification report (-1 = unmonitored, 1 = monitored):")
    print(classification_report(y_test, y_pred, digits=4))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([scores]).to_csv(RESULTS_DIR / "final_test_metrics.csv", index=False)
    print(f"Saved: {RESULTS_DIR / 'final_test_metrics.csv'}")


if __name__ == "__main__":
    main()
