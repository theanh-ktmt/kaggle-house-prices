"""Compare baseline/tuned XGBoost and Ridge with repeated CV and the held-out set."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import RepeatedKFold, cross_val_score
from xgboost import XGBRegressor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from ames_utils import add_engineered_features, make_price_model, rmsle

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FEATURE_VARIANT = "log_aggregates"


def main() -> None:
    train = pd.read_csv(PROCESSED_DIR / "train_split.csv")
    validation = pd.read_csv(PROCESSED_DIR / "validation_split.csv")
    y_train = train["SalePrice"]
    y_validation = validation["SalePrice"]
    x_train = add_engineered_features(train.drop(columns=["SalePrice"]), FEATURE_VARIANT)
    x_validation = add_engineered_features(validation.drop(columns=["SalePrice"]), FEATURE_VARIANT)

    candidates = [
        (
            "Ridge alpha=10",
            make_price_model(Ridge(alpha=10), x_train, scale_numeric=True),
        ),
        (
            "XGBoost baseline",
            make_price_model(
                XGBRegressor(
                    n_estimators=1000, max_depth=3, learning_rate=0.03,
                    subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0,
                    objective="reg:squarederror", tree_method="hist", n_jobs=1,
                    random_state=42,
                ),
                x_train,
                scale_numeric=False,
            ),
        ),
        (
            "XGBoost tuned",
            make_price_model(
                XGBRegressor(
                    n_estimators=1000, max_depth=3, learning_rate=0.03,
                    subsample=0.7, colsample_bytree=0.6, min_child_weight=3,
                    reg_lambda=5.0, reg_alpha=0, gamma=0,
                    objective="reg:squarederror", tree_method="hist", n_jobs=1,
                    random_state=42,
                ),
                x_train,
                scale_numeric=False,
            ),
        ),
    ]
    cv = RepeatedKFold(n_splits=5, n_repeats=2, random_state=42)
    print("Feature set: log_aggregates; lower RMSLE is better")
    for name, model in candidates:
        cv_scores = -cross_val_score(
            model,
            x_train,
            y_train,
            cv=cv,
            scoring="neg_root_mean_squared_log_error",
            n_jobs=-1,
        )
        model.fit(x_train, y_train)
        holdout_predictions = model.predict(x_validation)
        holdout_score = rmsle(y_validation, holdout_predictions)
        print(
            f"{name:20s} | repeated CV {cv_scores.mean():.5f} +/- {cv_scores.std(ddof=1):.5f}"
            f" | holdout {holdout_score:.5f}"
        )


if __name__ == "__main__":
    main()
