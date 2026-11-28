# RMSLE, Validation, and Results

## Log-transforming the target

House prices are positive and strongly right-skewed. The pipeline fits the transformed target

$$y_i^*=\ln(1+y_i)$$

rather than raw dollars. After prediction it converts back to price with the inverse transform

$$\hat y_i=\exp(\hat y_i^*)-1$$

This reduces the influence of the most expensive houses during squared-error fitting and aligns training with the competition metric.

## RMSLE

The competition uses **Root Mean Squared Logarithmic Error**:

$$\operatorname{RMSLE}=\sqrt{\frac{1}{n}\sum_{i=1}^{n}\left[\ln(1+\hat y_i)-\ln(1+y_i)\right]^2}$$

- $y_i$: actual price for house $i$.
- $\hat y_i$: predicted price.
- $n$: number of houses being evaluated.
- The logarithmic differences are squared, averaged, and square-rooted.

**Lower is better; 0 is perfect.** Since the difference is measured after taking logs, RMSLE emphasizes relative error more than raw dollar error. For example, predicting 110,000 for a 100,000 home and 220,000 for a 200,000 home gives approximately the same log difference: both are 10% too high. `+1` keeps the logarithm defined when a price or prediction is zero.

## Holdout and cross-validation

- **Holdout / validation set:** this project reserves a fixed 20% of the labeled rows for a final local check. It is not the Kaggle test set.
- **K-fold cross-validation (CV):** split the remaining training rows into $K$ folds. Fit on $K-1$ folds and score on the remaining fold, repeating until every fold was held out once. The mean is

  $$\bar s=\frac{1}{K}\sum_{k=1}^{K}s_k$$

  where $s_k$ is the RMSLE for fold $k$. Lower mean is better. This project repeats five-fold CV twice for the main comparisons.
- **Standard deviation:** describes how much fold scores vary. It measures variability across these splits; it does not guarantee the same performance on future data.
- **Hyperparameter tuning:** search settings such as XGBoost tree depth or learning rate, selecting them using CV. Searching many settings can overfit the validation process itself, so a separate holdout is useful.

The holdout uses one split and CV uses multiple splits, so their scores can disagree without either calculation being wrong.

## Leakage and the Kaggle leaderboard

**Data leakage** is when validation or test information influences fitting, including preprocessing. It makes local estimates optimistic. The pipelines fit imputation and encoding separately inside each CV fold to avoid that.

The **public leaderboard** uses one portion of the hidden test labels; the **private leaderboard** uses another. A public score is helpful feedback, but is not a complete estimate of private performance. Repeatedly selecting models by the public score can overfit the public portion.

## Reading this project's results

`log_aggregates` was the best tested feature set for Ridge. XGBoost had the best repeated-CV mean. Tuned XGBoost had the best local holdout and public leaderboard results, but its repeated-CV mean did not improve over baseline. That disagreement is why the repo reports each evaluation separately rather than treating one score as definitive.

See [`../exps/README.md`](../exps/README.md) for experiment numbers and results, and [`../README.md`](../README.md) for the project summary.
