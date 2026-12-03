# Website Fingerprinting ML Project

A machine learning pipeline for Website Fingerprinting utilizing network traffic features and multiple classifiers (Random Forest, Logistic Regression, and Support Vector Machines), including both closed-world and open-world evaluations.

**Authors:**

- Alette Mariane Braathen Sæveraas: IES26598
- Arthur Loup Philippe Lefebvre: IES26748
- Caroline Betele Stenbro: IES26542
- Chu Yi Xin: IES26801
- Mariya Tykhonchuk: IES26430

## Project Structure

- `feature_extraction.py`: Extracts statistical and traffic features from raw network traffic data.
- `logistic_regression/`: Feature selection, model tuning, confusion matrix evaluation, and final testing for Logistic Regression.
- `random_forest/`: Feature selection, feature importance analysis, model tuning, and evaluation for Random Forest.
- `svm/`: Feature selection, model selection, open-world binary/multi-class classification, and final testing for SVM.
- `run_all.py`: Script to run feature extraction and model pipelines.
- `results/`: Generated metrics (CSV) and plots (confusion matrices, ROC/PR curves) per model. Not tracked in git; regenerate with `run_all.py`.

## Results Summary

- Closed-world: all three models done (RF 87.8%, SVM 86.3%, LR 54.8% accuracy).

## Usage

Run the full pipeline or specific models using `run_all.py`:

```bash
# Run all models (using existing features)
python3 run_all.py

# Force feature extraction and run all models
python3 run_all.py --extract

# Run a specific model pipeline only
python3 run_all.py --model rf
python3 run_all.py --model lr
python3 run_all.py --model svm

# Include hyperparameter tuning
python3 run_all.py --tune
```

## AI Declaration

AI tools were used as assistance for troubleshooting and refactoring poorly structured code. All AI-generated or assisted suggestions were used with caution, critically evaluated, and thoroughly verified before being integrated into the codebase.
