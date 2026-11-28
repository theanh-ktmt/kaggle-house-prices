# Concepts and Methods

A high-level guide to the ideas used in this House Prices project. The goal is to explain what each method is for and how to interpret the experiments.

## The prediction task

This is a **regression** problem: predict a numeric `SalePrice` for each home. The competition training data includes the price; the test data does not. Models learn from the training rows and produce predictions for the test rows.

## Features and preprocessing

- **Feature / predictor:** an input column, such as `OverallQual`, `GrLivArea`, or `Neighborhood`.
- **Feature engineering (FE):** creating useful inputs from existing columns. Examples here include `TotalSF` (combined floor area) and `AgeAtSale`.
- **Log transform:** `log1p(x)` means `log(1 + x)`. It compresses large values and can make a strongly right-skewed feature easier for a model to use.
- **Imputation:** filling in missing values using a rule learned from training data, such as the median for numeric columns or a dedicated “missing” category.
- **One-hot encoding:** representing a category such as `Neighborhood` using separate 0/1 columns, without implying that categories have a numeric order.
- **Scaling:** standardizing numeric columns to comparable ranges. It is important for regularized linear models, but usually unnecessary for tree models.
- **Ablation:** adding, removing, or replacing a feature group to check whether it improves validation performance.

Preprocessing is fit inside each CV fold. This prevents a fold's validation rows from influencing imputation, scaling, or category encoding during that fold's training.

## Models

### Ridge

Ridge is linear regression with an **L2 penalty** on large coefficients. The model combines weighted inputs to predict price; the penalty discourages extreme weights. This can make the result more stable when several inputs carry similar information, such as related area measurements. `alpha` controls penalty strength: larger values mean stronger shrinkage.

### Lasso

Lasso is linear regression with an **L1 penalty**. Its penalty can shrink some coefficients exactly to zero, so it can act as a simple form of feature selection. When inputs are strongly correlated, which feature it keeps can be less stable.

### ElasticNet

ElasticNet combines L1 and L2 penalties. It can shrink some coefficients to zero like Lasso while also sharing information across correlated inputs like Ridge.

### Random Forest and Extra Trees

These models train many decision trees and average their predictions. Trees can capture non-linear patterns and interactions without requiring the user to write every rule explicitly. Random Forest and Extra Trees use different forms of randomness when creating trees to reduce overfitting to any single tree.

### Gradient Boosting

Gradient boosting builds trees in sequence. Each new tree focuses on errors left by the previous ensemble. HistGradientBoosting bins values to train efficiently; XGBoost adds regularization and other controls to manage tree complexity and improve training.

For XGBoost, common settings include `n_estimators` (number of trees), `max_depth` (tree complexity), `learning_rate` (each tree's contribution), `subsample` and `colsample_bytree` (row/feature sampling), and `reg_lambda` (L2 regularization).

## Evaluation and experiment terms

- **RMSLE:** Root Mean Squared Logarithmic Error. It compares `log(1 + predicted price)` with `log(1 + actual price)`, squares the differences, averages them, and takes the square root. Lower is better; 0 is perfect. Because prices are compared on a log scale, it emphasizes relative errors more than raw dollar differences.
- **Log target transform:** the models learn `log1p(SalePrice)` and convert predictions back with `expm1`. This can make the highly skewed price target easier to model. RMSLE is aligned with this transformed target.
- **Holdout / validation set:** the fixed 20% split used for a final local check. It is separate from CV and from Kaggle's hidden-label test set.
- **Cross-validation (CV):** divide training data into folds; train on all but one fold and score on the held-out fold, repeating until all folds have been held out. Repeated CV uses several fold assignments to show variability.
- **Mean +/- standard deviation:** average CV score and spread across folds. A lower mean is better for RMSLE; the standard deviation describes fold-to-fold variation, not certainty about future data.
- **Hyperparameter tuning:** search model settings such as tree depth or regularization strength. Searching many settings can overfit the validation process itself, so compare tuned models with repeated CV and a separate holdout.
- **Data leakage:** information from validation or test data accidentally affecting training. It can make local scores look better than actual unseen-data performance.
- **Public leaderboard:** Kaggle score computed on a portion of the hidden test labels. It is useful feedback, but repeated submissions or tuning against it can overfit that portion; private leaderboard performance can differ.

## How to read this project's results

Log transforms plus selected house-level aggregates improved the Ridge baseline. XGBoost had the best repeated-CV result among the compared models. The tuned XGBoost scored better on the local holdout and public leaderboard, but not on repeated-CV mean, so that gain is not conclusive. See [`../exps/README.md`](../exps/README.md) for the measured results and [`../README.md`](../README.md) for the project overview.
