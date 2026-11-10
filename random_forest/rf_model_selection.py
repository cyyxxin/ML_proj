"""Optional EXPENSIVE Random Forest GridSearchCV on training data only.

96 parameter combinations * 5 folds = 480 CV fits.
The held-out test data is never evaluated by this script.
"""
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from rf_feature_selection import get_split, RESULTS_DIR


def main():
    X_train, _, y_train, _ = get_split()
    param_grid = {
        "n_estimators": [100, 200, 300],
        "max_depth": [20, 30, 40, None],
        "min_samples_split": [2, 5],
        "min_samples_leaf": [1, 2],
        "max_features": ["sqrt", "log2"],
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    search = GridSearchCV(
        estimator=RandomForestClassifier(random_state=42, n_jobs=1),
        param_grid=param_grid,
        scoring="f1_macro",
        cv=cv,
        n_jobs=2,
        verbose=2,
        return_train_score=True,
        refit=True,
    )
    print("Starting 96 combinations x 5 folds = 480 CV fits")
    search.fit(X_train, y_train)
    print("Best parameters:", search.best_params_)
    print(f"Best CV macro F1: {search.best_score_:.4f}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(search.cv_results_).sort_values("rank_test_score")
    output = RESULTS_DIR / "grid_search_results.csv"
    results.to_csv(output, index=False)
    print(f"Saved full GridSearchCV results: {output}")
    print("CV fold shuffling can change the score compared with an older unshuffled run.")


if __name__ == "__main__":
    main()
