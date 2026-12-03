"""Final open-world binary Random Forest test."""

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score,
)
from rf_open_world_binary_feature_selection import (
    get_split,
    make_model,
    RESULTS_DIR,
)


def evaluate_binary(y_test, y_pred, y_score, results_dir, filename, title):
    fpr_curve, tpr_curve, _ = roc_curve(y_test, y_score, pos_label=1)
    roc_auc = auc(fpr_curve, tpr_curve)
    precision_vals, recall_vals, _ = precision_recall_curve(y_test, y_score, pos_label=1)
    ap_score = average_precision_score(y_test, y_score, pos_label=1)

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[-1, 1]).ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    scores = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, pos_label=1, zero_division=0),
        "recall_tpr": tpr,
        "false_positive_rate": fpr,
        "f1": f1_score(y_test, y_pred, pos_label=1, zero_division=0),
        "roc_auc": roc_auc,
        "average_precision": ap_score,
    }
    print(f"Confusion matrix: TP={tp}  FN={fn}  FP={fp}  TN={tn}")
    for metric, value in scores.items():
        print(f"{metric}: {value:.4f} ({value:.2%})")
    print("\nClassification report (-1 = unmonitored, 1 = monitored):")
    print(classification_report(y_test, y_pred, digits=4, zero_division=0))

    results_dir.mkdir(parents=True, exist_ok=True)
    output = results_dir / filename
    pd.DataFrame([scores]).to_csv(output, index=False)
    print(f"Saved: {output}")

    # ROC curve
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr_curve, tpr_curve, color="darkorange", lw=2, label=f"ROC curve (AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--", label="Random Guess")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"{title} ROC Curve")
    ax.legend(loc="lower right")
    fig.tight_layout()
    roc_path = results_dir / "roc_curve.png"
    fig.savefig(roc_path, dpi=200)
    plt.close(fig)
    print(f"Saved: {roc_path}")

    # Precision-Recall curve
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(recall_vals, precision_vals, color="blue", lw=2, label=f"PR curve (AP = {ap_score:.4f})")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"{title} Precision-Recall Curve")
    ax.legend(loc="lower left")
    fig.tight_layout()
    pr_path = results_dir / "precision_recall_curve.png"
    fig.savefig(pr_path, dpi=200)
    plt.close(fig)
    print(f"Saved: {pr_path}")


def main():
    X_train, X_test, y_train, y_test = get_split()
    model = make_model().fit(X_train, y_train)
    y_pred = model.predict(X_test)
    monitored_index = list(model.classes_).index(1)
    y_score = model.predict_proba(X_test)[:, monitored_index]

    print(f"Training samples: {len(y_train):,}; test samples: {len(y_test):,}")
    evaluate_binary(
        y_test, y_pred, y_score, RESULTS_DIR, "final_test_metrics.csv",
        "Random Forest — Open-World Binary",
    )


if __name__ == "__main__":
    main()
