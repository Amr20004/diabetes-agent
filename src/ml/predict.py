from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from src.config import MODEL_PATH

REQUIRED = {"Glucose": (40, 400), "BMI": (10, 70), "Age": (18, 100)}
OPTIONAL = {"Pregnancies": (0, 20), "BloodPressure": (30, 150), "SkinThickness": (5, 100),
            "Insulin": (10, 900), "DiabetesPedigreeFunction": (0.05, 2.5)}
RANGES = {**REQUIRED, **OPTIONAL}

LOW_BELOW, HIGH_FROM = 0.3, 0.6
DISCLAIMER = "Educational estimate from a small dataset, not a medical diagnosis."


@lru_cache(maxsize=1)
def _load():
    bundle = joblib.load(MODEL_PATH)
    return bundle["model"], bundle["features"]


def predict_diabetes_risk(features: dict) -> dict:
    """features: e.g. {"Glucose": 150, "BMI": 33, "Age": 50} (other keys optional)."""
    if not isinstance(features, dict):
        return {"error": "features must be a dictionary of feature name -> number"}

    unknown = [k for k in features if k not in RANGES]
    if unknown:
        return {"error": f"unknown features: {unknown}", "valid_features": list(RANGES)}

    missing = [f for f in REQUIRED if features.get(f) is None]
    if missing:
        return {"error": "missing_required_features", "missing": missing,
                "hint": "Ask the user for these values; do not guess them."}

    try:
        model, feature_order = _load()
    except FileNotFoundError:
        return {"error": f"model file not found at {MODEL_PATH}; run python -m src.ml.train"}

    row, used, imputed = {}, {}, []
    for name in feature_order:
        value = features.get(name)
        if value is None:
            row[name] = np.nan          
            imputed.append(name)
            continue
        try:
            value = float(value)
        except (TypeError, ValueError):
            return {"error": f"{name} must be a number, got {value!r}"}
        low, high = RANGES[name]
        if not low <= value <= high:
            return {"error": f"{name}={value} is outside the plausible range {low}-{high}"}
        row[name] = value
        used[name] = value

    probability = float(model.predict_proba(pd.DataFrame([row], columns=feature_order))[0, 1])
    if probability < LOW_BELOW:
        category = "low"
    elif probability < HIGH_FROM:
        category = "moderate"
    else:
        category = "high"

    return {
        "risk_category": category,
        "probability": round(probability, 2),
        "inputs_used": used,
        "imputed_with_median": imputed,
        "note": DISCLAIMER,
    }


if __name__ == "__main__":
    print(predict_diabetes_risk({"Glucose": 150, "BMI": 33, "Age": 50}))
    print(predict_diabetes_risk({"Glucose": 95, "BMI": 22, "Age": 25}))
    print(predict_diabetes_risk({"BMI": 30}))
