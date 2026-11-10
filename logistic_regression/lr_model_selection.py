"""GridSearchCV for Logistic Regression hyperparameter tuning on training data only."""
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from lr_feature_selection import get_closed_world_split, RESULTS_DIR


def main():
    X_train, _, y_train, _ = get_closed_world_split()
    
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(max_iter=1000, random_state=42))
    ])

    # Testing L2 regularization C values
    param_grid = {
        "lr__C": [0.01, 0.1, 1.0, 10.0, 100.0],
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring="f1_macro",
        cv=cv,
        n_jobs=2,
        verbose=2,
        return_train_score=True,
        refit=True,
    )
    print("Starting Logistic Regression GridSearchCV (5 folds, L2 penalty)...")
    search.fit(X_train, y_train)
    print("Best parameters:", search.best_params_)
    print(f"Best CV macro F1: {search.best_score_:.4f}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(search.cv_results_).sort_values("rank_test_score")
    output = RESULTS_DIR / "grid_search_results.csv"
    results.to_csv(output, index=False)
    print(f"Saved full GridSearchCV results: {output}")


if __name__ == "__main__":
    main()
