"""Shared data preparation and pipeline helpers for the Ames Housing experiments."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TARGET = "SalePrice"
ID = "Id"
CATEGORICAL_CODE_COLUMNS = ["MSSubClass", "MoSold", "YrSold"]
QUALITY_COLUMNS = [
    "ExterQual", "ExterCond", "BsmtQual", "BsmtCond", "HeatingQC",
    "KitchenQual", "FireplaceQu", "GarageQual", "GarageCond", "PoolQC",
]
QUALITY_MAP = {"Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5}
SKEWED_POSITIVE_COLUMNS = [
    "LotArea", "MasVnrArea", "BsmtFinSF1", "BsmtFinSF2", "BsmtUnfSF",
    "TotalBsmtSF", "1stFlrSF", "2ndFlrSF", "LowQualFinSF", "GrLivArea",
    "GarageArea", "WoodDeckSF", "OpenPorchSF", "EnclosedPorch", "3SsnPorch",
    "ScreenPorch", "PoolArea", "MiscVal",
]


def add_engineered_features(data: pd.DataFrame, variant: str) -> pd.DataFrame:
    """Return a copy with a selected deterministic feature-engineering variant."""
    result = data.drop(columns=[ID], errors="ignore").copy()
    if variant not in {"raw", "aggregates", "ordinal", "log_skewed", "log_aggregates", "log_ordinal", "all"}:
        raise ValueError(f"Unknown feature variant: {variant}")

    if variant in {"aggregates", "log_aggregates", "all"}:
        result["TotalSF"] = result[["TotalBsmtSF", "1stFlrSF", "2ndFlrSF"]].sum(axis=1, min_count=1)
        result["TotalBath"] = (
            result["FullBath"] + result["BsmtFullBath"]
            + 0.5 * (result["HalfBath"] + result["BsmtHalfBath"])
        )
        porch_cols = ["WoodDeckSF", "OpenPorchSF", "EnclosedPorch", "3SsnPorch", "ScreenPorch"]
        result["TotalOutdoorSF"] = result[porch_cols].sum(axis=1, min_count=1)
        result["AgeAtSale"] = result["YrSold"] - result["YearBuilt"]
        result["YearsSinceRemodel"] = result["YrSold"] - result["YearRemodAdd"]
        result["GarageAgeAtSale"] = result["YrSold"] - result["GarageYrBlt"]
        result["HasGarage"] = result["GarageType"].notna().astype(int)
        result["HasBasement"] = result["BsmtQual"].notna().astype(int)
        result["HasPool"] = result["PoolArea"].fillna(0).gt(0).astype(int)

    if variant in {"ordinal", "log_ordinal", "all"}:
        for column in QUALITY_COLUMNS:
            if column in result.columns:
                result[column] = result[column].map(QUALITY_MAP).fillna(0).astype(float)

    if variant in {"log_skewed", "log_aggregates", "log_ordinal", "all"}:
        for column in SKEWED_POSITIVE_COLUMNS:
            if column in result.columns:
                result[f"Log_{column}"] = np.log1p(result[column].clip(lower=0))

    return result


def make_preprocessor(features: pd.DataFrame, scale_numeric: bool = True, dense: bool = False) -> ColumnTransformer:
    categorical_columns = [
        column for column in features.columns
        if pd.api.types.is_string_dtype(features[column])
        or pd.api.types.is_object_dtype(features[column])
        or column in CATEGORICAL_CODE_COLUMNS
    ]
    numeric_columns = [column for column in features.columns if column not in categorical_columns]

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=not dense)),
        ]
    )
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    numeric_pipeline = Pipeline(steps=numeric_steps)
    return ColumnTransformer(
        transformers=[
            ("categorical", categorical_pipeline, categorical_columns),
            ("numeric", numeric_pipeline, numeric_columns),
        ],
        remainder="drop",
        sparse_threshold=0 if dense else 0.3,
    )


def make_price_model(estimator, features: pd.DataFrame, scale_numeric: bool = True, dense: bool = False) -> TransformedTargetRegressor:
    pipeline = Pipeline(
        steps=[
            ("preprocessor", make_preprocessor(features, scale_numeric=scale_numeric, dense=dense)),
            ("regressor", estimator),
        ]
    )
    return TransformedTargetRegressor(
        regressor=pipeline,
        func=np.log1p,
        inverse_func=np.expm1,
        check_inverse=False,
    )


def rmsle(y_true, y_pred) -> float:
    """Compute Kaggle's RMSLE, clipping predictions to valid nonnegative prices."""
    from sklearn.metrics import root_mean_squared_log_error

    return float(root_mean_squared_log_error(y_true, np.maximum(y_pred, 0)))
