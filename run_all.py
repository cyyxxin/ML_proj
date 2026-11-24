"""Run feature extraction + Random Forest and SVM (closed world, open-world binary and multi-class).

python3 run_all.py             # Skip feature extraction if CSVs exist; skip tuning
python3 run_all.py --extract   # Force feature extraction from the .pkl files
python3 run_all.py --tune      # ALSO run the grid searches (slow)

Future models (e.g. Logistic Regression) can be added here later.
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
    subprocess.run([sys.executable, str(script)], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description="Run the RF and SVM analysis")
    parser.add_argument("--extract", action="store_true", help="Rebuild features CSVs")
    parser.add_argument(
        "--tune", action="store_true", help="Run the GridSearchCV scripts (slow)"
    )
    args = parser.parse_args()

    if args.extract or not FEATURES.exists() or not OPEN_WORLD_FEATURES.exists():
        run_script("feature_extraction.py")
    else:
        print(f"Using existing features: {FEATURES}")

    # The feature-selection files are imported by the model scripts, not run separately.
    run_script("random_forest/rf_feature_importance.py")
    if args.tune:
        run_script("random_forest/rf_model_selection.py")
    run_script("random_forest/rf_final_test.py")
    run_script("random_forest/rf_confusion_matrix.py")

    if args.tune:
        run_script("svm/svm_model_selection.py")
    run_script("svm/svm_final_test.py")
    run_script("svm/svm_confusion_matrix.py")

    if args.tune:
        run_script("svm/svm_open_world_binary_model_selection.py")
    run_script("svm/svm_open_world_binary.py")

    if args.tune:
        run_script("svm/svm_open_world_multi_model_selection.py")
    run_script("svm/svm_open_world_multi.py")

    print(
        "\nDone. RF results are in results/random_forest/, SVM results are in results/svm/",
        flush=True,
    )


if __name__ == "__main__":
    main()
