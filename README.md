<div align="center">

# Ames Housing Price Prediction

A reproducible study of feature engineering, regression models, and RMSLE for Kaggle House Prices.

[![Kaggle Competition](https://img.shields.io/badge/Kaggle-House_Prices-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-modeling-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)

[Setup](#setup) &middot; [Workflow](#workflow) &middot; [Results](#results) &middot; [Experiments](exps/README.md) &middot; [Concepts](docs/concepts.md)

</div>

## Setup

```bash
python -m pip install -r requirements.txt
```

Join the [competition](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques), accept its rules, and download its data. Place `train.csv` and `test.csv` in `data/raw/`. The data files are excluded from version control.

## Workflow

```bash
python scripts/split_data.py
python exps/01_feature_engineering_cv.py
python exps/02_model_comparison_cv.py
python exps/03_tune_models_cv.py
python exps/04_repeated_cv_holdout_check.py
```

The target is modeled as `log1p(SalePrice)` and evaluated with RMSLE; lower is better. A fixed 80:20 split reserves validation data for the final check. Imputation and encoding are fit inside each CV fold. See [`eda.ipynb`](eda.ipynb) for the field guide and initial analysis; Kaggle's [`data_description.txt`](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data) documents the variables.

## Results

| Candidate | Repeated 5-fold CV RMSLE | Holdout RMSLE |
|---|---:|---:|
| Ridge, `log_aggregates` features | 0.12788 +/- 0.01779 | 0.13143 |
| XGBoost baseline | **0.12061 +/- 0.01366** | 0.12901 |
| XGBoost tuned | 0.12113 +/- 0.01268 | **0.12672** |

Log transforms with house-level aggregates gave the strongest Ridge feature set. XGBoost led model comparison. Tuning improved the holdout score, while repeated-CV performance was effectively unchanged; treat the holdout gain as tentative. Both leading XGBoost candidates were submitted to Kaggle; public leaderboard scores are listed below.

| Kaggle submission | Public RMSLE |
|---|---:|
| XGBoost baseline | 0.12752 |
| XGBoost tuned | **0.12540** |

Scores are from the public leaderboard and may not reflect private leaderboard performance. Submission files are in [`submissions/`](submissions/); [`exps/05_create_submissions.py`](exps/05_create_submissions.py) reproduces them by fitting on all labeled rows.

See [`exps/README.md`](exps/README.md) for feature ablations, model comparisons, and tuning details.

## References

- [Competition overview and tutorials](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques)
- [Comprehensive Data Exploration with Python](https://www.kaggle.com/pmarcelino/comprehensive-data-exploration-with-python/)
- [A Study on Regression Applied to the Ames Dataset](https://www.kaggle.com/juliencs/a-study-on-regression-applied-to-the-ames-dataset)
- [Regularized Linear Models](https://www.kaggle.com/apapiu/regularized-linear-models)

## Project layout

```text
data/raw/        Competition files (download separately; ignored by Git)
data/processed/  Reproducible train/validation split (ignored by Git)
eda.ipynb        Field guide and exploratory analysis
exps/            Numbered experiments and result notes
submissions/     Kaggle submission files
scripts/         Shared preprocessing and data splitting
docs/            High-level explanations of methods and metrics
```
