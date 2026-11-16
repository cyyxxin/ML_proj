"""SVM kernel + hyperparameter tuning, same GridSearchCV approach as lab2_tune.ipynb."""
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.svm import SVC
from svm_feature_selection import get_scaled_split, RESULTS_DIR


def main():
    X_train, _, y_train, _ = get_scaled_split()

    # gamma is ignored for kernel="linear", so those combos repeat the same fit.
    param_grid = {
        "kernel": ["linear", "rbf"],
        "C": [0.1, 1, 10, 100],
        "gamma": ["scale", 0.01, 0.001],
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    search = GridSearchCV(
        estimator=SVC(random_state=42),
        param_grid=param_grid,
        scoring="accuracy",
        cv=cv,
        n_jobs=-1,
        verbose=2,
        refit=True,
    )
    print("Starting 24 combinations x 5 folds = 120 CV fits")
    search.fit(X_train, y_train)
    print("Best parameters:", search.best_params_)
    print(f"Best CV accuracy: {search.best_score_:.4f}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(search.cv_results_).sort_values("rank_test_score")
    output = RESULTS_DIR / "grid_search_results.csv"
    results.to_csv(output, index=False)
    print(f"Saved full GridSearchCV results: {output}")
    print("Update svm_feature_selection.make_model() defaults with the best params above.")


if __name__ == "__main__":
    main()
