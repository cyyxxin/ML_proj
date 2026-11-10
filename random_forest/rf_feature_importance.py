"""Train RF on the training split and save impurity-based feature importance."""
import pandas as pd
from rf_feature_selection import get_split, make_model, RESULTS_DIR


def main():
    X_train, _, y_train, _ = get_split()
    model = make_model()
    model.fit(X_train, y_train)
    importance = pd.DataFrame({
        "feature": X_train.columns,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output = RESULTS_DIR / "feature_importance.csv"
    importance.to_csv(output, index=False)
    print("Random Forest feature importance (training split only):")
    print(importance.to_string(index=False))
    print(f"Saved: {output}")
    print("Note: impurity-based importance is descriptive, not causal.")


if __name__ == "__main__":
    main()
