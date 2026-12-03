"""Tune open-world Random Forest on the training partition."""

import json

import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from rf_feature_selection import make_model
from rf_open_world_binary_feature_selection import RESULTS_DIR, get_split


def tune(X_train, y_train, results_dir, scoring):
    param_grid = {
        "n_estimators": [100, 200],
        "max_depth": [20, None],
        "min_samples_leaf": [1, 2],
        "class_weight": [None, "balanced"],
    }
    search = GridSearchCV(
        make_model().set_params(n_jobs=1),
        param_grid,
        scoring=scoring,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        n_jobs=2,
        refit=False,
        verbose=1,
    )
    search.fit(X_train, y_train)
    print(f"Best parameters: {search.best_params_}")
    print(f"Best CV {scoring}: {search.best_score_:.4f}")

    results_dir.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(search.cv_results_).sort_values("rank_test_score")
    results.to_csv(results_dir / "grid_search_results.csv", index=False)
    (results_dir / "best_parameters.json").write_text(
        json.dumps(search.best_params_, indent=2) + "\n"
    )


def main():
    X_train, _, y_train, _ = get_split()
    tune(X_train, y_train, RESULTS_DIR, scoring="average_precision")


if __name__ == "__main__":
    main()
