"""Fit the leading XGBoost candidates on all labeled data and write submissions."""

import sys
from pathlib import Path

import pandas as pd
from xgboost import XGBRegressor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from ames_utils import add_engineered_features, make_price_model

RAW_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "submissions"
FEATURE_VARIANT = "log_aggregates"


def main() -> None:
    train = pd.read_csv(RAW_DIR / "train.csv")
    test = pd.read_csv(RAW_DIR / "test.csv")
    sample = pd.read_csv(RAW_DIR / "sample_submission.csv")
    y_train = train["SalePrice"]
    x_train = add_engineered_features(train.drop(columns=["SalePrice"]), FEATURE_VARIANT)
    x_test = add_engineered_features(test, FEATURE_VARIANT)

    candidates = {
        "xgboost_baseline": XGBRegressor(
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
        "xgboost_tuned": XGBRegressor(
            n_estimators=1000,
            max_depth=3,
            learning_rate=0.03,
            subsample=0.7,
            colsample_bytree=0.6,
            min_child_weight=3,
            reg_lambda=5.0,
            reg_alpha=0,
            gamma=0,
            objective="reg:squarederror",
            tree_method="hist",
            n_jobs=1,
            random_state=42,
        ),
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, estimator in candidates.items():
        model = make_price_model(estimator, x_train, scale_numeric=False)
        model.fit(x_train, y_train)
        predictions = model.predict(x_test).clip(min=0)
        submission = sample.copy()
        submission["SalePrice"] = predictions
        output_path = OUTPUT_DIR / f"{name}.csv"
        submission.to_csv(output_path, index=False)
        print(f"{name}: {len(submission)} rows -> {output_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
