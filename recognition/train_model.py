
import csv
import math
from pathlib import Path

import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# Project paths
ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "gesture_data.csv"
MODEL_PATH = ROOT / "models" / "gesture_classifier.pkl"

# Six gestures we want to recognize
EXPECTED_GESTURES = [
    "OPEN_PALM",
    "CLOSED_FIST",
    "THUMBS_UP",
    "VICTORY",
    "POINTING",
    "PINCH"
]

FEATURE_COLUMNS = [
    f"feature_{i}" for i in range(63)
]


def load_dataset():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    features = []
    labels = []

    with open(
        DATA_PATH,
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        reader = csv.DictReader(file)

        required_columns = ["label"] + FEATURE_COLUMNS

        if not reader.fieldnames or not all(
            column in reader.fieldnames
            for column in required_columns
        ):
            raise ValueError(
                "Dataset is missing required columns."
            )

        for row_number, row in enumerate(reader, start=2):

            label = row["label"].strip()

            if label not in EXPECTED_GESTURES:
                raise ValueError(
                    f"Unexpected gesture at CSV row {row_number}: {label}"
                )

            try:
                sample = [
                    float(row[column])
                    for column in FEATURE_COLUMNS
                ]

            except (ValueError, TypeError):
                raise ValueError(
                    f"Invalid feature at CSV row {row_number}"
                )

            if not all(math.isfinite(value) for value in sample):
                raise ValueError(
                    f"Non-finite feature at CSV row {row_number}"
                )

            features.append(sample)
            labels.append(label)

    return features, labels


def main():

    print("\nLoading gesture dataset...")

    X, y = load_dataset()

    # Count samples per gesture
    print("\nSamples per gesture:")

    for gesture in EXPECTED_GESTURES:
        count = y.count(gesture)
        print(f"{gesture}: {count}")

        if count < 2:
            raise ValueError(
                f"Not enough samples for {gesture}"
            )

    if len(set(y)) != len(EXPECTED_GESTURES):
        raise ValueError(
            "Your dataset must contain all six gestures."
        )

    print(f"\nTotal samples: {len(X)}")

    # Split into training and testing datasets
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")

    # Create Random Forest classifier
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    # Train the model
    print("\nTraining Random Forest...")

    model.fit(X_train, y_train)

    print("Training complete!")

    # Evaluate model
    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    print("\n--------------------------------")
    print("MODEL EVALUATION")
    print("--------------------------------")

    print(f"\nAccuracy: {accuracy * 100:.2f}%")

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            predictions,
            labels=EXPECTED_GESTURES,
            zero_division=0
        )
    )

    print("Confusion Matrix:")

    print(
        confusion_matrix(
            y_test,
            predictions,
            labels=EXPECTED_GESTURES
        )
    )

    # Save trained model and metadata
    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    model_data = {
        "model": model,
        "features": FEATURE_COLUMNS,
        "gestures": EXPECTED_GESTURES
    }

    joblib.dump(
        model_data,
        MODEL_PATH
    )

    print("\n--------------------------------")
    print("MODEL SAVED")
    print("--------------------------------")

    print(f"Saved to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
