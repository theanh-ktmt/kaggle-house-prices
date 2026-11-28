"""Compare regularized linear and tree models on the selected engineered features."""

import sys
from pathlib import Path

import pandas as pd
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.model_selection import RepeatedKFold, cross_val_score
from xgboost import XGBRegressor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from ames_utils import add_engineered_features, make_price_model

TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "train_split.csv"
FEATURE_VARIANT = "log_aggregates"


def main() -> None:
    data = pd.read_csv(TRAIN_PATH)
    target = data["SalePrice"]
    features = add_engineered_features(data.drop(columns=["SalePrice"]), FEATURE_VARIANT)
    cv = RepeatedKFold(n_splits=5, n_repeats=2, random_state=42)
    candidates = [
        ("Ridge", Ridge(alpha=10.0), True, False),
        ("Lasso", Lasso(alpha=0.0005, max_iter=20000), True, False),
        ("ElasticNet", ElasticNet(alpha=0.0005, l1_ratio=0.5, max_iter=20000), True, False),
        (
            "RandomForest",
            RandomForestRegressor(n_estimators=400, min_samples_leaf=2, max_features=0.8, random_state=42, n_jobs=1),
            False,
            False,
        ),
        (
            "ExtraTrees",
            ExtraTreesRegressor(n_estimators=400, min_samples_leaf=2, max_features=0.8, random_state=42, n_jobs=1),
            False,
            False,
        ),
        (
            "GradientBoosting",
            GradientBoostingRegressor(n_estimators=300, learning_rate=0.03, max_depth=2, loss="huber", random_state=42),
            False,
            False,
        ),
        (
            "HistGradientBoosting",
            HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0, random_state=42),
            False,
            True,
        ),
        (
            "XGBoost",
            XGBRegressor(
                n_estimators=1000,
                max_depth=3,
                learning_rate=0.03,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=5.0,
                objective="reg:squarederror",
                tree_method="hist",
                n_jobs=1,
                random_state=42,
            ),
            False,
            False,
        ),
    ]
    results = []
    for name, estimator, scale, dense in candidates:
        model = make_price_model(estimator, features, scale_numeric=scale, dense=dense)
        scores = -cross_val_score(
            model,
            features,
            target,
            cv=cv,
            scoring="neg_root_mean_squared_log_error",
            n_jobs=-1,
        )
        results.append((scores.mean(), scores.std(ddof=1), name, scores))

    results.sort(key=lambda row: row[0])
    print(f"Feature set: {FEATURE_VARIANT}; repeated 5-fold CV (2 repeats); lower RMSLE is better")
    for mean, std, name, scores in results:
        score_text = ", ".join(f"{score:.4f}" for score in scores)
        print(f"{name:24s} | {mean:.5f} +/- {std:.5f} | folds: {score_text}")


if __name__ == "__main__":
    main()
