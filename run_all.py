"""Run the feature extraction and model pipelines (Random Forest and Logistic Regression).

python3 run_all.py                 # Run Random Forest closed-world workflow
python3 run_all.py --model lr      # Run Logistic Regression closed-world & open-world workflow
python3 run_all.py --model all     # Run both RF and LR pipelines
python3 run_all.py --extract       # Force feature extraction from pickle files
python3 run_all.py --tune          # ALSO run expensive grid search for models
"""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
FEATURES = ROOT / "features" / "monitored_20" / "features.csv"
OPEN_WORLD = ROOT / "open_world" / "features" / "features.csv"


def run_script(relative_path):
    script = ROOT / relative_path
    if not script.is_file():
        raise FileNotFoundError(f"Required script not found: {script}")
    print(f"\n=== Running {relative_path} ===", flush=True)
    subprocess.run([sys.executable, str(script)], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description="Run the Website Fingerprinting ML pipelines")
    parser.add_argument("--extract", action="store_true", help="Rebuild features.csv")
    parser.add_argument("--tune", action="store_true", help="Run GridSearchCV (slow)")
    parser.add_argument("--model", type=str, default="rf", choices=["rf", "lr", "all"], help="Model to run: rf, lr, or all")
    args = parser.parse_args()

    if args.extract or not FEATURES.exists() or not OPEN_WORLD.exists():
        run_script("feature_extraction.py")
    else:
        print(f"Using existing features: {FEATURES} and {OPEN_WORLD}")

    run_rf = args.model in ["rf", "all"]
    run_lr = args.model in ["lr", "all"]

    if run_rf:
        print("\n--- Running Random Forest Pipeline ---", flush=True)
        run_script("random_forest/rf_feature_importance.py")
        if args.tune:
            run_script("random_forest/rf_model_selection.py")
        run_script("random_forest/rf_final_test.py")
        run_script("random_forest/rf_confusion_matrix.py")
        print("Done. RF results are in results/random_forest/", flush=True)

    if run_lr:
        print("\n--- Running Logistic Regression Pipeline ---", flush=True)
        if args.tune:
            run_script("logistic_regression/lr_model_selection.py")
        run_script("logistic_regression/lr_final_test.py")
        run_script("logistic_regression/lr_open_world.py")
        run_script("logistic_regression/lr_confusion_matrix.py")
        print("Done. LR results are in results/logistic_regression/", flush=True)


if __name__ == "__main__":
    main()
