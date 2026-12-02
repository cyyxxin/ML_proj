"""Final open-world multi-class SVM test (95 websites + unmonitored = 96 classes)"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score,
)
from svm_open_world_multi_feature_selection import (
    get_scaled_split,
    make_model,
    RESULTS_DIR,
)


def main():
    X_train, X_test, y_train, y_test = get_scaled_split()
    model = make_model()
    # Needed for a calibrated score for ROC/AUC below; doesn't change predict().
    model.probability = True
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
    print("\nClassification report (0-94 = monitored sites, -1 = unmonitored):")
    print(classification_report(y_test, y_pred, digits=4, zero_division=0))

    # Open-world binary diagnostic: collapse "0..94" into "monitored" and
    # "-1" into "unmonitored", derived from this same 96-class model.
    y_binary = np.where(np.asarray(y_test) == -1, -1, 1)
    y_pred_binary = np.where(y_pred == -1, -1, 1)
    tn, fp, fn, tp = confusion_matrix(y_binary, y_pred_binary, labels=[-1, 1]).ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    unmon_idx = list(model.classes_).index(-1)
    y_score = 1.0 - model.predict_proba(X_test)[:, unmon_idx]

    fpr_curve, tpr_curve, _ = roc_curve(y_binary, y_score, pos_label=1)
    roc_auc = auc(fpr_curve, tpr_curve)
    precision_vals, recall_vals, _ = precision_recall_curve(y_binary, y_score, pos_label=1)
    ap_score = average_precision_score(y_binary, y_score, pos_label=1)

    binary_scores = {
        "derived_binary_accuracy": accuracy_score(y_binary, y_pred_binary),
        "recall_tpr": tpr,
        "false_positive_rate": fpr,
        "roc_auc": roc_auc,
        "average_precision": ap_score,
    }
    print("\nOpen-world binary diagnostic derived from the 96-class model")
    print("(monitored = any of 0-94, unmonitored = -1):")
    print(f"Confusion matrix: TP={tp}  FN={fn}  FP={fp}  TN={tn}")
    print(f"derived_binary_accuracy: {binary_scores['derived_binary_accuracy']:.4f}")
    print(f"recall_tpr: {tpr:.4f} ({tpr:.2%})")
    print(f"false_positive_rate: {fpr:.4f} ({fpr:.2%})")
    print(f"roc_auc: {roc_auc:.4f} ({roc_auc:.2%})")
    print(f"average_precision: {ap_score:.4f} ({ap_score:.2%})")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([scores]).to_csv(RESULTS_DIR / "final_test_metrics.csv", index=False)
    print(f"Saved: {RESULTS_DIR / 'final_test_metrics.csv'}")
    pd.DataFrame([binary_scores]).to_csv(RESULTS_DIR / "open_world_binary_diagnostics.csv", index=False)
    print(f"Saved: {RESULTS_DIR / 'open_world_binary_diagnostics.csv'}")

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr_curve, tpr_curve, color="darkorange", lw=2, label=f"ROC curve (AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--", label="Random Guess")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("SVM — Open-World Multi-Class (collapsed) ROC Curve")
    ax.legend(loc="lower right")
    fig.tight_layout()
    roc_path = RESULTS_DIR / "roc_curve.png"
    fig.savefig(roc_path, dpi=200)
    plt.close(fig)
    print(f"Saved: {roc_path}")

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(recall_vals, precision_vals, color="blue", lw=2, label=f"PR curve (AP = {ap_score:.4f})")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("SVM — Open-World Multi-Class (collapsed) Precision-Recall Curve")
    ax.legend(loc="lower left")
    fig.tight_layout()
    pr_path = RESULTS_DIR / "precision_recall_curve.png"
    fig.savefig(pr_path, dpi=200)
    plt.close(fig)
    print(f"Saved: {pr_path}")


if __name__ == "__main__":
    main()
