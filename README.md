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

| Model | Closed-world accuracy | Open-world binary accuracy | Open-world binary F1 | Open-world binary false positive rate | Open-world multiclass accuracy | Open-world multiclass macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Random Forest | 87.82% | 94.88% | 96.08% | 6.70% | 88.98% | 86.79% |
| SVM | 86.32% | 93.91% | 95.34% | 8.10% | 88.69% | 86.60% |
| Logistic Regression | 54.82% | 76.86% | 83.40% | 45.60% | — | — |

Binary F1 treats monitored traffic as the positive class. The false positive rate is the share of unmonitored traces classified as monitored. Multiclass open world covers 95 monitored websites and one unmonitored class. The dashes indicate that the Logistic Regression pipeline only runs the binary open-world evaluation.

## Usage

Run the full pipeline or select a model with `run_all.py`. Random Forest and SVM each run closed-world, binary open-world, and multiclass open-world evaluations. Logistic Regression runs closed-world and binary open-world evaluations. Add `--tune` to run hyperparameter searches.

```bash
# Run all models (extract features if the CSVs are missing)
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
