from pathlib import Path
import pandas as pd

RAW_PATH = Path("data/raw/mental_tiredness_cleaned.csv")
OUTPUT_PATH = Path("data/ingested/mental_tiredness.csv")

TARGET = "mental_tiredness_score"

# Columns created in Sprint 1 that must NOT be model inputs:
#  - label-encoded copies of mood / work_type / work_environment
#    (the pipeline one-hot encodes the original text columns instead)
#  - precomputed screen-time transforms (duplicate information)
#  - tiredness_category (a label derived from the target = leakage)
NON_FEATURE_COLUMNS = [
    "tiredness_category",
    "mood_encoded",
    "work_type_encoded",
    "work_environment_encoded",
    "screen_time_log",
    "screen_time_sqrt",
]


def main():
    if not RAW_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {RAW_PATH}. Put mental_tiredness_cleaned.csv at this location."
        )

    data = pd.read_csv(RAW_PATH)

    if data.empty:
        raise ValueError("The input dataset is empty.")
    if TARGET not in data.columns:
        raise ValueError(f"Target column '{TARGET}' is missing.")

    # Keep only model-relevant columns (features + target).
    data = data.drop(columns=[c for c in NON_FEATURE_COLUMNS if c in data.columns])

    # The pipeline has no imputer, so missing values must be resolved in Sprint 1.
    missing = data.isna().sum()
    missing = missing[missing > 0]
    if not missing.empty:
        raise ValueError(
            "Dataset still has missing values (clean them in Sprint 1 or add an "
            f"imputer to the pipeline):\n{missing}"
        )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(OUTPUT_PATH, index=False)

    print(f"Data ingestion completed: {data.shape[0]} rows, {data.shape[1]} columns")
    print(f"Columns kept: {data.columns.tolist()}")
    print(f"Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
