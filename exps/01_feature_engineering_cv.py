"""Compare feature-engineering groups with a fixed Ridge regression and repeated CV."""

import sys
from pathlib import Path

import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import RepeatedKFold, cross_val_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from ames_utils import add_engineered_features, make_price_model

TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "train_split.csv"
VARIANTS = ["raw", "aggregates", "ordinal", "log_skewed", "log_aggregates", "log_ordinal", "all"]


def main() -> None:
    data = pd.read_csv(TRAIN_PATH)
    target = data["SalePrice"]
    raw_features = data.drop(columns=["SalePrice"])
    cv = RepeatedKFold(n_splits=5, n_repeats=2, random_state=42)
    results = []

    for variant in VARIANTS:
        features = add_engineered_features(raw_features, variant)
        model = make_price_model(Ridge(alpha=10.0), features, scale_numeric=True)
        scores = -cross_val_score(
            model,
            features,
            target,
            cv=cv,
            scoring="neg_root_mean_squared_log_error",
            n_jobs=-1,
        )
        results.append((scores.mean(), scores.std(ddof=1), variant, features.shape[1], scores))

    results.sort(key=lambda row: row[0])
    print("Ridge alpha=10; repeated 5-fold CV (2 repeats); lower RMSLE is better")
    for mean, std, variant, n_features, scores in results:
        score_text = ", ".join(f"{score:.4f}" for score in scores)
        print(f"{variant:12s} | {mean:.5f} +/- {std:.5f} | {n_features:2d} input cols | folds: {score_text}")


if __name__ == "__main__":
    main()
