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
        missing = [
            name
            for name, path in (
                ("best_model.pkl", MODEL_PATH),
                ("best_model_metadata.pkl", METADATA_PATH),
            )
            if not os.path.exists(path)
        ]
        if missing:
            raise FileNotFoundError(
                "Missing " + " and ".join(missing) + " in " + HERE + ".\n"
                "Open Model_Comparison.ipynb and run every cell from top to bottom. "
                "The cells near the end train the model and save those two files next to the "
                "notebook. Then run predict.py from the same folder.\n"
                "predict.py does not train the model itself, so it cannot fill these in for you."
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
