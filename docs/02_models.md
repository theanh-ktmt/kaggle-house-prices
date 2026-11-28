# Regression Models

## Linear regression

A linear model predicts a weighted sum of the input features:

$$\hat y_i=b+\sum_{j=1}^{p}w_jx_{ij}$$

$x_{ij}$ is feature $j$ for house $i$, $w_j$ is its learned coefficient, $b$ is the intercept, and $p$ is the number of encoded features. Ordinary least squares chooses weights to minimize the residual sum of squares:

$$\operatorname{RSS}(w,b)=\sum_{i=1}^{n}(y_i-\hat y_i)^2$$

If many predictors overlap, coefficients can become unstable. Regularization adds a penalty for large coefficients.

### Ridge (L2)

$$\operatorname{Objective}_{Ridge}=\operatorname{RSS}+\alpha\sum_jw_j^2$$

The squared penalty shrinks coefficients toward zero but usually does not remove them entirely. This is often stable when predictors are correlated, such as several measurements of house area.

### Lasso (L1)

$$\operatorname{Objective}_{Lasso}=\operatorname{RSS}+\alpha\sum_j|w_j|$$

The absolute-value penalty can make some coefficients exactly zero, acting as a simple form of feature selection. When predictors are highly correlated, the particular one retained can be unstable.

### ElasticNet

$$\operatorname{Objective}_{ElasticNet}=\operatorname{RSS}+\alpha\left[r\sum_j|w_j|+\frac{1-r}{2}\sum_jw_j^2\right]$$

`r` is `l1_ratio`: `r=1` is Lasso-like; `r=0` is Ridge-like. `alpha` controls overall penalty strength. Larger `alpha` means more shrinkage. Libraries may normalize the loss differently, but the role of the penalties is the same.

In this project, these models fit the log-transformed price target described in the evaluation guide.

## Random Forest and Extra Trees

A decision tree makes a sequence of threshold rules, such as a rule checking whether `OverallQual` is greater than 6 It naturally represents non-linear relationships and interactions between features.

A Random Forest trains many trees on bootstrap samples and averages their predictions:

$$\hat y(x)=\frac{1}{M}\sum_{m=1}^{M}T_m(x)$$

where $T_m$ is tree $m$ and $M$ is the number of trees. Random feature subsets make trees less alike; averaging reduces reliance on any single tree. Extra Trees adds randomness to the split thresholds too.

## Gradient Boosting and XGBoost

Gradient boosting adds trees in sequence. Each new tree tries to correct errors left by the current ensemble:

$$F_m(x)=F_{m-1}(x)+\eta h_m(x)$$

$h_m$ is the newly added tree, and $\eta$ (`learning_rate`) controls its contribution. Smaller steps usually require more trees.

XGBoost minimizes prediction error while penalizing complex trees. A simplified objective is

$$\operatorname{Objective}=\sum_iL(y_i,\hat y_i)+\sum_m\Omega(h_m)$$

$L$ measures prediction error; $\Omega$ penalizes tree complexity. This project uses squared error on log prices. HistGradientBoosting is another boosting model; it bins numeric values to find splits efficiently.

### XGBoost settings used in this project

- `n_estimators`: number of boosting steps / trees.
- `max_depth`: maximum tree depth; larger values allow more complex rules.
- `learning_rate`: contribution of each new tree.
- `subsample`: fraction of training rows sampled for a tree.
- `colsample_bytree`: fraction of input columns sampled for a tree.
- `min_child_weight`: how much row weight is required in a child; larger values make splits harder.
- `reg_lambda`: L2 penalty on leaf weights.

Tuning changes these settings, not the input data. A setting that helps on one validation split may not help on other splits.
