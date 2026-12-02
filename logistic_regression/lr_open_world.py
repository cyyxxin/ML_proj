"""Open-world binary evaluation for Logistic Regression (Monitored vs Unmonitored)."""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_curve, auc,
    precision_recall_curve, average_precision_score
)
from lr_feature_selection import get_open_world_split, make_model, RESULTS_DIR


def main():
    X_train, X_test, y_train, y_test = get_open_world_split()
    model = make_model()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    # Get probability scores for positive class (1 = Monitored)
    pos_class_idx = list(model.classes_).index(1)
    y_score = model.predict_proba(X_test)[:, pos_class_idx]

    # Compute ROC curve and AUC
    fpr_curve, tpr_curve, _ = roc_curve(y_test, y_score, pos_label=1)
    roc_auc = auc(fpr_curve, tpr_curve)

    # Compute Precision-Recall curve and Average Precision
    precision_vals, recall_vals, _ = precision_recall_curve(y_test, y_score, pos_label=1)
    ap_score = average_precision_score(y_test, y_score, pos_label=1)

    # Compute confusion matrix for binary classification (labels: [-1, 1])
    # cm[0,0] = TN, cm[0,1] = FP, cm[1,0] = FN, cm[1,1] = TP
    cm = confusion_matrix(y_test, y_pred, labels=[-1, 1])
    tn, fp, fn, tp = cm.ravel()
    
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0  # Same as recall for positive class

    scores = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, pos_label=1, zero_division=0),
        "recall_tpr": tpr,
        "false_positive_rate": fpr,
        "f1": f1_score(y_test, y_pred, pos_label=1, zero_division=0),
        "roc_auc": roc_auc,
        "average_precision": ap_score,
    }

    print(f"Open-world training samples: {len(y_train):,}; test samples: {len(y_test):,}")
    for metric, value in scores.items():
        print(f"{metric}: {value:.4f} ({value:.2%})")
        
    print(f"\nConfusion Matrix (Rows: True [-1, 1], Cols: Pred [-1, 1]):")
    print(cm)
    print("\nClassification report (Open-world binary: 1 = Monitored, -1 = Unmonitored):")
    print(classification_report(y_test, y_pred, digits=4, zero_division=0))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([scores]).to_csv(RESULTS_DIR / "open_world_test_metrics.csv", index=False)
    print(f"Saved: {RESULTS_DIR / 'open_world_test_metrics.csv'}")

    # Plot ROC Curve
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr_curve, tpr_curve, color="darkorange", lw=2, label=f"ROC curve (AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--", label="Random Guess")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Logistic Regression — Open-World ROC Curve")
    ax.legend(loc="lower right")
    fig.tight_layout()
    roc_path = RESULTS_DIR / "roc_curve.png"
    fig.savefig(roc_path, dpi=200)
    plt.close(fig)
    print(f"Saved: {roc_path}")

    # Plot Precision-Recall Curve
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(recall_vals, precision_vals, color="blue", lw=2, label=f"PR curve (AP = {ap_score:.4f})")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Logistic Regression — Open-World Precision-Recall Curve")
    ax.legend(loc="lower left")
    fig.tight_layout()
    pr_path = RESULTS_DIR / "precision_recall_curve.png"
    fig.savefig(pr_path, dpi=200)
    plt.close(fig)
    print(f"Saved: {pr_path}")


if __name__ == "__main__":
    main()
