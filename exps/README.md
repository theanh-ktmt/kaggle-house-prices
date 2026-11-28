# Experiment Log

Evaluation target: `log1p(SalePrice)`. Scores are RMSLE on original prices; lower is better. CV runs use the fixed training split, repeated 5-fold CV means 5 folds x 2 repeats, and the 20% validation set is reserved for the final comparison.

## Feature engineering

Experiment 01 compares feature groups with fixed Ridge regression (`alpha=10`) before model tuning.

| Feature set | Repeated 5-fold CV RMSLE | Takeaway |
|---|---:|---|
| `log_aggregates` | **0.12788 +/- 0.01779** | Best tested set; combines log1p versions of skewed positive features with total area/bath/porch and age-at-sale aggregates. |
| `log_skewed` | 0.12836 +/- 0.01802 | Log transforms help strongly versus raw features. |
| `log_ordinal` | 0.13098 +/- 0.01890 | Ordered quality codes plus log features did not help. |
| `all` | 0.13032 +/- 0.01851 | Combining every engineered group was worse than the focused set. |
| `aggregates` | 0.14159 +/- 0.02907 | Aggregates alone did not help this Ridge baseline. |
| `raw` | 0.14330 +/- 0.02904 | Original feature baseline. |
| `ordinal` | 0.14390 +/- 0.02824 | Replacing quality labels with ordinal scores alone did not help. |

The aggregate features are `TotalSF`, `TotalBath`, `TotalOutdoorSF`, `AgeAtSale`, `YearsSinceRemodel`, `GarageAgeAtSale`, `HasGarage`, `HasBasement`, and `HasPool`. Log features use `log1p` on nonnegative skew-prone area/value fields. Quality categories map `Po` through `Ex` to 1-5, with missing/absent as 0.

## Models and tuning

| Experiment | Model / setup | CV RMSLE | Holdout RMSLE |
|---:|---|---:|---:|
| 02 | Ridge, alpha 10 | 0.12788 +/- 0.01779 | - |
| 02 | HistGradientBoosting | 0.12719 +/- 0.01406 | - |
| 02 | Lasso | 0.12803 +/- 0.02045 | - |
| 02 | ElasticNet | 0.12912 +/- 0.01888 | - |
| 02 | GradientBoosting | 0.13344 +/- 0.01679 | - |
| 02 | ExtraTrees | 0.13847 +/- 0.01321 | - |
| 02 | RandomForest | 0.14089 +/- 0.01411 | - |
| 02 | XGBoost baseline | **0.12061 +/- 0.01366** | 0.12901 |
| 03 | Ridge alpha search; best alpha 10 | 0.12709 (5-fold search) | - |
| 03 | XGBoost randomized search; 24 sampled candidates | 0.12159 (best 5-fold search) | - |
| 04 | XGBoost baseline, repeated CV | 0.12061 +/- 0.01366 | 0.12901 |
| 04 | XGBoost tuned, repeated CV | 0.12113 +/- 0.01268 | **0.12672** |
| 04 | Ridge alpha 10 | 0.12788 +/- 0.01779 | 0.13143 |

The tuned XGBoost parameters were 1,000 trees, depth 3, learning rate 0.03, subsample 0.7, column sample 0.6, minimum child weight 3, and L2 regularization 5. It improved holdout RMSLE by 0.00229 but did not improve repeated-CV mean, so the gain may depend on the split. The single-search CV score is not directly comparable to repeated-CV results because the folds differ.

## Interpretation

- Feature engineering was evaluated before model and parameter selection, using identical folds.
- Log-transforming skewed positive predictors was more useful than ordinal recoding or adding every aggregate.
- XGBoost generalized best in repeated CV; its tuned variant performed best on the reserved holdout. Keep both results visible rather than claiming a definitive winner from one split.
- Experiment 05 refits baseline and tuned XGBoost on all 1,460 labeled rows and writes two Kaggle-format submissions. Public leaderboard RMSLE: baseline 0.12752; tuned 0.12540. Public scores are provisional and do not indicate private leaderboard performance.


## Kaggle submissions

| Candidate | Public RMSLE |
|---|---:|
| XGBoost baseline | 0.12752 |
| XGBoost tuned | **0.12540** |

The tuned candidate ranks ahead on the public leaderboard, consistent with its lower holdout RMSLE. The public leaderboard is only a partial evaluation; retain both candidates until private results are available. Recreate the files with `python exps/05_create_submissions.py`.
