from pathlib import Path
import pandas as pd

TRAIN_INPUT = Path("data/processed/train.csv")
TEST_INPUT = Path("data/processed/test.csv")

X_TRAIN_PATH = Path("data/processed/X_train.csv")
X_TEST_PATH = Path("data/processed/X_test.csv")
Y_TRAIN_PATH = Path("data/processed/y_train.csv")
Y_TEST_PATH = Path("data/processed/y_test.csv")

TARGET = "mental_tiredness_score"


def transform_split(input_path):
    data = pd.read_csv(input_path)

    if TARGET not in data.columns:
        raise ValueError(f"Missing target column '{TARGET}' in {input_path}")

    # We do not invent new features here. Every remaining column (after
    # data_ingestion.py removed the Sprint 1 helper columns) is a model input.
    # Scaling and one-hot encoding stay INSIDE the sklearn Pipeline
    # (src/model_building.py) so cross-validation and the train/test split
    # cannot leak information.
    X = data.drop(columns=[TARGET]).copy()
    y = data[TARGET].copy()

    return X, y


def main():
    X_train, y_train = transform_split(TRAIN_INPUT)
    X_test, y_test = transform_split(TEST_INPUT)

    # Train and test must have identical feature columns in identical order.
    if X_train.columns.tolist() != X_test.columns.tolist():
        raise ValueError("Train and test feature columns do not match.")

    X_TRAIN_PATH.parent.mkdir(parents=True, exist_ok=True)

    X_train.to_csv(X_TRAIN_PATH, index=False)
    X_test.to_csv(X_TEST_PATH, index=False)
    y_train.to_frame(name=TARGET).to_csv(Y_TRAIN_PATH, index=False)
    y_test.to_frame(name=TARGET).to_csv(Y_TEST_PATH, index=False)

    print("Feature selection and target separation completed.")
    print(f"Features ({X_train.shape[1]}): {X_train.columns.tolist()}")
    print(f"X_train: {X_train.shape}, X_test: {X_test.shape}")
    print(f"Saved split files under: {X_TRAIN_PATH.parent}")


if __name__ == "__main__":
    main()
