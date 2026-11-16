import numpy as np
import matplotlib
matplotlib.use("Agg")  # Save images even when running without a graphical display.
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, accuracy_score
from svm_feature_selection import get_scaled_split, make_model, RESULTS_DIR


GROUP_LABELS = [
    "0-9", "10-19", "20-29", "30-39", "40-49",
    "50-58", "59-67", "68-76", "77-85", "86-94",
]


def assign_group(label):
    label = int(label)
    if not 0 <= label < 95:
        raise ValueError(f"Unexpected website label: {label}")
    return label // 10 if label < 50 else 5 + (label - 50) // 9


def main():
    X_train, X_test, y_train, y_test = get_scaled_split()
    model = make_model()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Original 95-class test accuracy: {accuracy_score(y_test, y_pred):.2%}")

    # 95x95: exact errors between individual website classes.
    cm_full = confusion_matrix(y_test, y_pred, labels=np.arange(95))
    fig, ax = plt.subplots(figsize=(17, 15))
    ConfusionMatrixDisplay(cm_full, display_labels=np.arange(95)).plot(
        ax=ax, cmap="Blues", include_values=False, colorbar=True, xticks_rotation=90
    )
    ax.set_title("SVM (RBF) — 95-Class Closed-World Confusion Matrix")
    fig.tight_layout()
    full_path = RESULTS_DIR / "confusion_matrix_95.png"
    fig.savefig(full_path, dpi=200)
    plt.close(fig)

    # 10x10: aggregate actual and predicted classes without discarding errors.
    true_groups = np.array([assign_group(v) for v in y_test])
    pred_groups = np.array([assign_group(v) for v in y_pred])
    cm_grouped = confusion_matrix(true_groups, pred_groups, labels=np.arange(10))
    fig, ax = plt.subplots(figsize=(11, 9))
    ConfusionMatrixDisplay(cm_grouped, display_labels=GROUP_LABELS).plot(
        ax=ax, cmap="Blues", values_format="d", colorbar=True, xticks_rotation=45
    )
    ax.set_title("SVM (RBF) — Grouped Confusion Matrix (visualization only)")
    ax.set_xlabel("Predicted Website Group")
    ax.set_ylabel("True Website Group")
    fig.tight_layout()
    grouped_path = RESULTS_DIR / "confusion_matrix_grouped.png"
    fig.savefig(grouped_path, dpi=200)
    plt.close(fig)

    print(f"Saved: {full_path}")
    print(f"Saved: {grouped_path}")
    print("Note: grouped diagonal includes wrong-website predictions within the same group.")


if __name__ == "__main__":
    main()
