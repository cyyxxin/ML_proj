"""Load features and split data for 95 monitored classes plus unmonitored."""

from rf_feature_selection import ROOT
from rf_open_world_binary_feature_selection import (
    get_split as split_open_world_data,
    make_model as make_open_world_model,
)

RESULTS_DIR = ROOT / "results" / "random_forest" / "open_world_multi"


def get_split():
    return split_open_world_data(target="website_label")


def make_model():
    return make_open_world_model(RESULTS_DIR)
