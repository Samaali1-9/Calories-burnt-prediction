import os

import streamlit as st

from predict import get_input_ranges, predict_calories

HERE = os.path.dirname(os.path.abspath(__file__))
REQUIRED_FILES = ["best_model.pkl", "best_model_metadata.pkl"]

st.title("Calories Burnt Prediction")
st.write("Set the numbers for one exercise session and the model estimates the calories burnt. The limits come from the training data.")

missing = [name for name in REQUIRED_FILES if not os.path.exists(os.path.join(HERE, name))]

if missing:
    st.error(
        "This app cannot start yet. It needs " + " and ".join(missing) + " in the same folder as app.py.\n\n"
        "Run Model_Comparison.ipynb (Hamza's notebook, branch hamza) from top to bottom once. "
        "It trains the model and writes both files. Copy them next to app.py and reload this page.\n\n"
        "The app reads those two file names. The main branch stores a different model as "
        "final_svr_model.pkl and svr_metadata.pkl, which this app does not read."
    )
    st.stop()

try:
    ranges = get_input_ranges()
except FileNotFoundError as error:
    st.error(str(error))
    st.stop()

age_low, age_high = ranges["Age"]["min"], ranges["Age"]["max"]
height_low, height_high = ranges["Height"]["min"], ranges["Height"]["max"]
weight_low, weight_high = ranges["Weight"]["min"], ranges["Weight"]["max"]
duration_low, duration_high = ranges["Duration"]["min"], ranges["Duration"]["max"]
heart_low, heart_high = ranges["Heart_Rate"]["min"], ranges["Heart_Rate"]["max"]
temp_low, temp_high = ranges["Body_Temp"]["min"], ranges["Body_Temp"]["max"]

left, right = st.columns(2)

with left:
    gender = st.selectbox("Gender", ["male", "female"])
    age = st.number_input(
        "Age (years)",
        min_value=int(age_low),
        max_value=int(age_high),
        value=int((age_low + age_high) // 2),
        step=1,
    )
    height = st.number_input(
        "Height (cm)",
        min_value=int(height_low),
        max_value=int(height_high),
        value=int((height_low + height_high) // 2),
        step=1,
    )
    weight = st.number_input(
        "Weight (kg)",
        min_value=float(weight_low),
        max_value=float(weight_high),
        value=float(round((weight_low + weight_high) / 2, 1)),
        step=0.1,
    )

with right:
    duration = st.slider(
        "Duration (minutes)",
        min_value=int(duration_low),
        max_value=int(duration_high),
        value=int(round((duration_low + duration_high) / 2)),
        step=1,
    )
    heart_rate = st.slider(
        "Heart rate (bpm)",
        min_value=int(heart_low),
        max_value=int(heart_high),
        value=int(round((heart_low + heart_high) / 2)),
        step=1,
    )
    body_temp = st.slider(
        "Body temperature (C)",
        min_value=float(temp_low),
        max_value=float(temp_high),
        value=float(round((temp_low + temp_high) / 2, 1)),
        step=0.1,
    )

try:
    calories = predict_calories(gender, age, height, weight, duration, heart_rate, body_temp)
except (FileNotFoundError, ValueError) as error:
    st.error(str(error))
else:
    st.metric("Predicted calories", f"{calories:.1f}")
