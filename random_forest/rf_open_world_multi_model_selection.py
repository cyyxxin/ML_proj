"""Tune multiclass open-world Random Forest using macro F1."""

from rf_open_world_binary_model_selection import tune
from rf_open_world_multi_feature_selection import RESULTS_DIR, get_split


def main():
    X_train, _, y_train, _ = get_split()
    tune(X_train, y_train, RESULTS_DIR, scoring="f1_macro")


if __name__ == "__main__":
    main()
