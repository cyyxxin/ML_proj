
"""
Run feature extraction and ML model pipelines
(Random Forest, Logistic Regression, and SVM).

Usage:
    python3 run_all.py                 # Run all models
    python3 run_all.py --model rf      # Random Forest only
    python3 run_all.py --model lr      # Logistic Regression only
    python3 run_all.py --model svm     # SVM only
    python3 run_all.py --extract       # Force feature extraction
    python3 run_all.py --tune          # Also run GridSearchCV
"""

import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent

FEATURES = ROOT / "features" / "monitored_20" / "features.csv"
OPEN_WORLD_FEATURES = ROOT / "open_world" / "features" / "features.csv"


def run_script(relative_path):
    script = ROOT / relative_path

    if not script.is_file():
        raise FileNotFoundError(f"Required script not found: {script}")

    print(f"\n=== Running {relative_path} ===", flush=True)

    subprocess.run(
        [sys.executable, str(script)],
        cwd=ROOT,
        check=True
    )


def main():
    parser = argparse.ArgumentParser(
        description="Run the Website Fingerprinting ML pipelines"
    )

    parser.add_argument(
        "--extract",
        action="store_true",
        help="Rebuild feature CSVs"
    )

    parser.add_argument(
        "--tune",
        action="store_true",
        help="Run GridSearchCV scripts (slow)"
    )

    parser.add_argument(
        "--model",
        type=str,
        default="all",
        choices=["rf", "lr", "svm", "all"],
        help="Model to run: rf, lr, svm, or all"
    )

    args = parser.parse_args()

    # Feature extraction
    if (
        args.extract
        or not FEATURES.exists()
        or not OPEN_WORLD_FEATURES.exists()
    ):
        run_script("feature_extraction.py")
    else:
        print("Using existing feature CSV files")

    run_rf = args.model in ["rf", "all"]
    run_lr = args.model in ["lr", "all"]
    run_svm = args.model in ["svm", "all"]

    # RANDOM FOREST
    if run_rf:
        print("\n--- Running Random Forest ---", flush=True)

        run_script("random_forest/rf_feature_importance.py")

        if args.tune:
            run_script("random_forest/rf_model_selection.py")

        run_script("random_forest/rf_final_test.py")
        run_script("random_forest/rf_confusion_matrix.py")

        if args.tune:
            run_script("random_forest/rf_open_world_binary_model_selection.py")
        run_script("random_forest/rf_open_world_binary.py")

        if args.tune:
            run_script("random_forest/rf_open_world_multi_model_selection.py")
        run_script("random_forest/rf_open_world_multi.py")

        print("Done. RF results are in results/random_forest/")

    # LOGISTIC REGRESSION
    if run_lr:
        print("\n--- Running Logistic Regression ---", flush=True)

        if args.tune:
            run_script("logistic_regression/lr_model_selection.py")

        run_script("logistic_regression/lr_final_test.py")
        run_script("logistic_regression/lr_open_world.py")
        run_script("logistic_regression/lr_confusion_matrix.py")

        print("Done. LR results are in results/logistic_regression/")

    # SUPPORT VECTOR MACHINE
    if run_svm:
        print("\n--- Running SVM ---", flush=True)

        # Closed-world
        if args.tune:
            run_script("svm/svm_model_selection.py")

        run_script("svm/svm_final_test.py")
        run_script("svm/svm_confusion_matrix.py")

        # Open-world binary
        if args.tune:
            run_script("svm/svm_open_world_binary_model_selection.py")

        run_script("svm/svm_open_world_binary.py")

        # Open-world multi-class
        if args.tune:
            run_script("svm/svm_open_world_multi_model_selection.py")

        run_script("svm/svm_open_world_multi.py")

        print("Done. SVM results are in results/svm/")


if __name__ == "__main__":
    main()
