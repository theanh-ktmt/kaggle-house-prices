# Problem, Features, and Preprocessing

## The prediction task

For house $i$, the input features are $x_i$ and the observed price is $y_i=\text{SalePrice}_i$. This is **regression**: learn a function $f$ that predicts a number,

$$\hat y_i=f(x_i)$$

The training file includes the true price. Kaggle's test file contains input features only and is used to make final predictions.

## Features and feature engineering

A **feature** (or predictor) is an input such as `OverallQual`, `GrLivArea`, or `Neighborhood`. **Feature engineering (FE)** transforms or combines existing columns to make useful patterns easier to learn. Examples in the experiments include:

- `TotalSF`: basement + first-floor + second-floor area.
- `AgeAtSale`: `YrSold - YearBuilt`.
- `TotalBath`: full bathrooms plus half of each half-bath.

A derived feature is not automatically useful. **Ablation** adds, removes, or replaces a feature group and compares scores on data not used to fit the model.

## Missing values and encoding

- **Imputation:** fill in missing values using a rule learned on training rows, such as the numeric median or an explicit missing-category label. A blank can mean that a feature is absent (for example, no pool), so missingness may contain information.
- **One-hot encoding:** represent a category such as `Neighborhood` with one 0/1 indicator per possible category. This lets a model use categories without imposing an arbitrary order on their names.
- **Standardization:** transform a numeric feature as

  $$z=\frac{x-\mu}{\sigma}$$

  where $\mu$ is the training mean and $\sigma$ is the training standard deviation. It puts numeric columns on comparable scales, which matters for regularized linear models. Tree models generally do not need it.

These steps are fit inside each CV training fold. For example, the validation fold must not contribute to the median used to fill missing training values. Otherwise, validation information leaks into the training process.

## Log transforms

The `log1p` transform is

$$\operatorname{log1p}(x)=\ln(1+x)$$

It compresses large positive values. For example, doubling a small area and doubling a large area create similar changes on the log scale. This can help when a feature such as lot area has a long right tail. The transform is only applied to selected non-negative area/value columns in these experiments.
