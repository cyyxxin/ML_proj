"""Final open-world binary SVM test"""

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
from svm_open_world_binary_feature_selection import (
    get_scaled_split,
    make_model,
    RESULTS_DIR,
)

# NOTE (team dataset-artifact warning): the unmonitored set was downsized to
# avoid Colab OOM issues, and a near-constant early-packet direction pattern
# (first ~14 packets) was introduced that almost perfectly separates
# monitored vs. unmonitored traces by chance. Two of our 17 selected features
# (f14_first_block_outgoing, f19_incoming_first30) partially summarize that
# same early-packet region, so this binary open-world result may be
# optimistic / not representative of real-world performance. Treat it as a
# secondary diagnostic; the open-world MULTI-CLASS result is the one to rely
# on, per team guidance.


def main():
    X_train, X_test, y_train, y_test = get_scaled_split()
    model = make_model()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # Distance to the decision boundary; classes_ is sorted [-1, 1], so this
    # is the score for the positive (monitored, label 1) class.
    y_score = model.decision_function(X_test)

    fpr_curve, tpr_curve, _ = roc_curve(y_test, y_score, pos_label=1)
    roc_auc = auc(fpr_curve, tpr_curve)
    precision_vals, recall_vals, _ = precision_recall_curve(y_test, y_score, pos_label=1)
    ap_score = average_precision_score(y_test, y_score, pos_label=1)

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[-1, 1]).ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    scores = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, pos_label=1),
        "recall_tpr": tpr,
        "false_positive_rate": fpr,
        "f1": f1_score(y_test, y_pred, pos_label=1),
        "roc_auc": roc_auc,
        "average_precision": ap_score,
    }
    print("NOTE: see dataset-artifact caveat at top of this script before trusting this result.")
    print(f"Training samples: {len(y_train):,}; test samples: {len(y_test):,}")
    print(f"Confusion matrix: TP={tp}  FN={fn}  FP={fp}  TN={tn}")
    for metric, value in scores.items():
        print(f"{metric}: {value:.4f} ({value:.2%})")
    print("\nClassification report (-1 = unmonitored, 1 = monitored):")
    print(classification_report(y_test, y_pred, digits=4))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([scores]).to_csv(RESULTS_DIR / "final_test_metrics.csv", index=False)
    print(f"Saved: {RESULTS_DIR / 'final_test_metrics.csv'}")

    # ROC curve
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr_curve, tpr_curve, color="darkorange", lw=2, label=f"ROC curve (AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--", label="Random Guess")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("SVM — Open-World Binary ROC Curve")
    ax.legend(loc="lower right")
    fig.tight_layout()
    roc_path = RESULTS_DIR / "roc_curve.png"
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
    ax.set_title("SVM — Open-World Binary Precision-Recall Curve")
    ax.legend(loc="lower left")
    fig.tight_layout()
    pr_path = RESULTS_DIR / "precision_recall_curve.png"
    fig.savefig(pr_path, dpi=200)
    plt.close(fig)
    print(f"Saved: {pr_path}")


if __name__ == "__main__":
    main()
