"""Run the current shared feature extraction + Random Forest workflow.

python3 run_all.py             # Skip feature extraction if CSV exists; skip tuning
python3 run_all.py --extract   # Force feature extraction from mon_standard.pkl
python3 run_all.py --tune      # ALSO run expensive 480-fit grid search

Future models (Logistic Regression/SVM) can be added here later.
"""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
FEATURES = ROOT / "features" / "monitored_20" / "features.csv"


def run_script(relative_path):
    script = ROOT / relative_path
    if not script.is_file():
        raise FileNotFoundError(f"Required script not found: {script}")
    print(f"\n=== Running {relative_path} ===", flush=True)
    subprocess.run([sys.executable, str(script)], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description="Run the Random Forest analysis")
    parser.add_argument("--extract", action="store_true", help="Rebuild features.csv")
    parser.add_argument("--tune", action="store_true", help="Run 480-fit GridSearchCV (slow)")
    args = parser.parse_args()

    if args.extract or not FEATURES.exists():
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

    print("\nDone. RF results are in results/random_forest/, SVM results are in results/svm/", flush=True)


if __name__ == "__main__":
    main()
