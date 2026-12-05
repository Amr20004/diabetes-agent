# scripts/download_dataset.py
"""Download the Pima Indians Diabetes dataset to data/raw/diabetes.csv.

Run: python -m scripts.download_dataset
If the download fails, get diabetes.csv from Kaggle (uciml/pima-indians-diabetes-database)
and put it in data/raw/ yourself.
"""
import io

import pandas as pd
import requests

from src.config import DATASET_PATH

URL = "https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv"
EXPECTED_COLUMNS = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin",
                    "BMI", "DiabetesPedigreeFunction", "Age", "Outcome"]


def main():
    response = requests.get(URL, timeout=30)
    response.raise_for_status()
    df = pd.read_csv(io.StringIO(response.text))

    if list(df.columns) != EXPECTED_COLUMNS:
        raise ValueError(f"Unexpected columns: {list(df.columns)}")

    DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATASET_PATH, index=False)
    print(f"Saved {len(df)} rows to {DATASET_PATH}")
    print(df["Outcome"].value_counts().rename({0: "no diabetes", 1: "diabetes"}))


if __name__ == "__main__":
    main()
