import os

import joblib
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "best_model.pkl")
METADATA_PATH = os.path.join(HERE, "best_model_metadata.pkl")

_model = None
_metadata = None


def load_model():
    global _model, _metadata
    if _model is None:
        if not os.path.exists(MODEL_PATH) or not os.path.exists(METADATA_PATH):
            raise FileNotFoundError(
                "best_model.pkl and best_model_metadata.pkl must sit next to predict.py. "
                "Run Model_Comparison.ipynb to create them."
            )
        _model = joblib.load(MODEL_PATH)
        _metadata = joblib.load(METADATA_PATH)
    return _model, _metadata


def get_input_ranges():
    _, metadata = load_model()
    return metadata["input_ranges"]


def _check_range(name, value):
    _, metadata = load_model()
    ranges = metadata["input_ranges"]
    if name not in ranges:
        return
    low = ranges[name]["min"]
    high = ranges[name]["max"]
    if not low <= value <= high:
        raise ValueError(
            f"{name} = {value} is outside the training range {low} to {high}. "
            "The prediction would be a guess."
        )


def predict_calories(gender, age, height, weight, duration, heart_rate, body_temp):
    model, metadata = load_model()

    encoding = metadata["gender_encoding"]
    if isinstance(gender, str):
        key = gender.strip().lower()
        if key not in encoding:
            raise ValueError(f"gender must be one of {list(encoding)}, got {gender!r}")
        gender_value = encoding[key]
    else:
        gender_value = int(gender)

    values = {
        "Gender": gender_value,
        "Age": age,
        "Height": height,
        "Weight": weight,
        "Duration": duration,
        "Heart_Rate": heart_rate,
        "Body_Temp": body_temp,
    }

    if "BMI" in metadata["features"]:
        values["BMI"] = weight / (height / 100) ** 2

    for name in metadata["features"]:
        _check_range(name, values[name])

    row = pd.DataFrame([[values[name] for name in metadata["features"]]], columns=metadata["features"])

    prediction = model.predict(row)[0]
    return float(prediction)


if __name__ == "__main__":
    calories = predict_calories(
        gender="male",
        age=25,
        height=175,
        weight=70,
        duration=20,
        heart_rate=100,
        body_temp=40.0,
    )
    print(f"Predicted calories: {calories:.1f}")
