"""Load features and split data for binary open-world Random Forest."""

import json

import pandas as pd
from sklearn.model_selection import train_test_split

from rf_feature_selection import ROOT, get_feature_columns, make_model as make_base_model

FEATURES_PATH = ROOT / "open_world" / "features" / "features.csv"
RESULTS_DIR = ROOT / "results" / "random_forest" / "open_world_binary"


def load_data(target="open_world_label"):
    if not FEATURES_PATH.is_file():
        raise FileNotFoundError(
            f"Missing {FEATURES_PATH}. Run python3 feature_extraction.py first."
        )
    df = pd.read_csv(FEATURES_PATH)
    return df[get_feature_columns(df)], df[target]


def get_split(target="open_world_label"):
    X, y = load_data(target)
    return train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)


def make_model(results_dir=RESULTS_DIR):
    model = make_base_model()
    parameters_path = results_dir / "best_parameters.json"
    if parameters_path.is_file():
        model.set_params(**json.loads(parameters_path.read_text()))
    return model
