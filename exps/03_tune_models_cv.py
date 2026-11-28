"""Tune XGBoost and Ridge on the selected engineered features using 5-fold CV."""

import sys
from pathlib import Path

import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV
from xgboost import XGBRegressor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from ames_utils import add_engineered_features, make_price_model

TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "train_split.csv"


def main() -> None:
    data = pd.read_csv(TRAIN_PATH)
    target = data["SalePrice"]
    features = add_engineered_features(data.drop(columns=["SalePrice"]), "log_aggregates")
    cv = KFold(n_splits=5, shuffle=True, random_state=42)

    ridge = make_price_model(Ridge(), features, scale_numeric=True)
    ridge_search = GridSearchCV(
        ridge,
        param_grid={"regressor__regressor__alpha": [0.1, 1, 3, 10, 30, 100, 300]},
        cv=cv,
        scoring="neg_root_mean_squared_log_error",
        n_jobs=-1,
        refit=True,
    )
    ridge_search.fit(features, target)
    print(f"Ridge best CV RMSLE: {-ridge_search.best_score_:.5f}")
    print(f"Ridge best params: {ridge_search.best_params_}")

    xgb = make_price_model(
        XGBRegressor(
            objective="reg:squarederror",
            tree_method="hist",
            n_jobs=1,
            random_state=42,
        ),
        features,
        scale_numeric=False,
    )
    parameter_space = {
        "regressor__regressor__n_estimators": [500, 800, 1000, 1400],
        "regressor__regressor__max_depth": [2, 3, 4],
        "regressor__regressor__learning_rate": [0.01, 0.02, 0.03, 0.05],
        "regressor__regressor__subsample": [0.7, 0.85, 1.0],
        "regressor__regressor__colsample_bytree": [0.6, 0.8, 1.0],
        "regressor__regressor__min_child_weight": [1, 3, 5],
        "regressor__regressor__reg_lambda": [1, 5, 10],
        "regressor__regressor__reg_alpha": [0, 0.001, 0.1],
        "regressor__regressor__gamma": [0, 0.1, 0.5],
    }
    xgb_search = RandomizedSearchCV(
        xgb,
        param_distributions=parameter_space,
        n_iter=24,
        cv=cv,
        scoring="neg_root_mean_squared_log_error",
        n_jobs=-1,
        random_state=42,
        refit=True,
        return_train_score=False,
    )
    xgb_search.fit(features, target)
    print(f"\nXGBoost candidates evaluated: {len(xgb_search.cv_results_)}")
    print(f"XGBoost best CV RMSLE: {-xgb_search.best_score_:.5f}")
    print(f"XGBoost best params: {xgb_search.best_params_}")
    results = pd.DataFrame(xgb_search.cv_results_).sort_values("rank_test_score")
    columns = [
        "mean_test_score", "std_test_score",
        "param_regressor__regressor__n_estimators",
        "param_regressor__regressor__max_depth",
        "param_regressor__regressor__learning_rate",
        "param_regressor__regressor__subsample",
        "param_regressor__regressor__colsample_bytree",
        "param_regressor__regressor__min_child_weight",
        "param_regressor__regressor__reg_lambda",
    ]
    print("\nTop XGBoost candidates:")
    print(results[columns].head(8).to_string(index=False))
    print("\nReference XGBoost before tuning: repeated CV RMSLE 0.12061")


if __name__ == "__main__":
    main()
