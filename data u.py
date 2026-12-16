"""The one data function for the project.

The app and the notebooks behind it use the same seven features, the same split
and the same seed, so a row in one table can be read against a row in another.
The function is the same one Sama wrote in her cleaning notebook
(`Cleaning_Preprocessing.ipynb`, kept on her own branch); it lives here as well
because a notebook cannot import another notebook.
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

LOCAL = Path(__file__).with_name("calories.csv")
URL = "https://raw.githubusercontent.com/Samaali1-9/Calories-burnt-prediction/main/calories.csv"

FEATURES = ["Gender", "Age", "Height", "Weight", "Duration", "Heart_Rate", "Body_Temp"]
TARGET = "Calories"
RANDOM_STATE = 42
TEST_SIZE = 0.2


def load_data():
    """Use the copy next to the code, and the copy on GitHub only if it is missing."""
    return pd.read_csv(LOCAL if LOCAL.exists() else URL)


def get_data(scaled=False):
    """Load calories.csv, drop User_ID, encode Gender and make the 80/20 split.

    Seven features, no BMI: BMI is built from Height and Weight and does not
    help the models. Pass scaled=True for the models that need scaled features.
    """
    data = load_data().drop(columns=["User_ID"])
    data["Gender"] = data["Gender"].map({"female": 0, "male": 1})
    if data["Gender"].isna().any():
        raise ValueError("Gender encoding produced missing values")

    X = data[FEATURES]
    y = data[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    if scaled:
        scaler = StandardScaler()
        # keep the original row index so X stays aligned with y_train / y_test
        X_train = pd.DataFrame(scaler.fit_transform(X_train), columns=X.columns, index=X_train.index)
        X_test = pd.DataFrame(scaler.transform(X_test), columns=X.columns, index=X_test.index)
    return X_train, X_test, y_train, y_test
