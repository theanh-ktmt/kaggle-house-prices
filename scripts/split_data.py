"""Create the fixed 80:20 training/validation split for Ames Housing."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SOURCE = PROJECT_ROOT / "data" / "raw" / "train.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"


def main() -> None:
    data = pd.read_csv(SOURCE)
    train_data, validation_data = train_test_split(
        data,
        test_size=0.2,
        random_state=42,
        shuffle=True,
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    train_path = OUTPUT_DIR / "train_split.csv"
    validation_path = OUTPUT_DIR / "validation_split.csv"
    train_data.to_csv(train_path, index=False)
    validation_data.to_csv(validation_path, index=False)
    print(f"Training rows: {len(train_data)} -> {train_path.relative_to(PROJECT_ROOT)}")
    print(f"Validation rows: {len(validation_data)} -> {validation_path.relative_to(PROJECT_ROOT)}")
    print(f"Seed: 42; validation fraction: 0.20")


if __name__ == "__main__":
    main()
