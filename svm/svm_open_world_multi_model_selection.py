"""Open-world multi-class SVM hyperparameter tuning using GridSearchCV."""

import pandas as pd
from sklearn.model_selection import GridSearchCV
from sklearn.svm import SVC
from svm_open_world_multi_feature_selection import get_scaled_split, RESULTS_DIR


def main():
    X_train, _, y_train, _ = get_scaled_split()

    param_grid = {
        "C": [0.1, 1, 10, 100],
        "gamma": [1, 0.1, 0.01, 0.001],
        "kernel": ["rbf"],
    }

    grid = GridSearchCV(
        SVC(random_state=42), param_grid, refit=True, cv=5, n_jobs=-1, verbose=2
    )
    print("Starting 16 combinations x 5 folds = 80 CV fits")
    grid.fit(X_train, y_train)
    print("Best parameters:", grid.best_params_)
    print(f"Best CV accuracy: {grid.best_score_:.4f}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(grid.cv_results_).sort_values("rank_test_score")
    output = RESULTS_DIR / "grid_search_results.csv"
    results.to_csv(output, index=False)
    print(f"Saved full GridSearchCV results: {output}")
    print(
        "Update make_model() defaults in svm_open_world_multi_feature_selection.py "
        "with the best params above."
    )


if __name__ == "__main__":
    main()
