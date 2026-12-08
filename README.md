# Model Comparison — Calories Burnt Prediction

This branch holds my part of the project: one notebook that runs every model on the same data and picks the best one for the GUI, and `predict.py`, the small script the app calls.

## What it does

Six models are trained and scored on the same 80/20 split, the same seven features and the same target:

- Dummy (predicts the average), as the floor
- Linear Regression
- Decision Tree
- SVR (RBF), using the settings found in `SVR_update 5.ipynb`
- XGBoost and LightGBM, tuned with a small grid

Best result: SVR (RBF), test RMSE 0.3098, R2 0.99998. The notebook also checks whether adding BMI changes anything (it does not) and saves the winning model for the app.

## How to run it

1. `pip install -r requirements.txt`
2. Open `Model_Comparison.ipynb` in Jupyter or Google Colab.
3. Run every cell from top to bottom. It takes about 40 seconds.
4. The cells near the end write `best_model.pkl` and `best_model_metadata.pkl` next to the notebook.
5. `python predict.py` should then print one prediction.

`predict.py` does not train anything. If the two `.pkl` files are missing it stops and says so, because a model trained on the fly would not be the model the notebook reported.

## Files

| File | What it is |
| --- | --- |
| `Model_Comparison.ipynb` | The comparison, the BMI check and the model saving |
| `predict.py` | Loads the saved model and predicts from seven inputs |
| `calories.csv` | The dataset (15,000 rows) |
| `requirements.txt` | Pinned versions |
| `best_model.pkl` | Created by the notebook, not stored in the repo |
| `best_model_metadata.pkl` | Created by the notebook: feature order, gender encoding, input ranges, scores |

The notebook reads `calories.csv` from its own folder and only falls back to the copy on GitHub if the local file is missing.

## Why R2 is so high

Because calories in this dataset are almost a deterministic function of the seven inputs, so a near-perfect fit says more about the data than about the model. It is not proof that the model predicts a new person well.

## Requirements

Python 3.10. `scikit-learn` 1.7.2 is the newest version that installs on 3.10; 1.8 and later need 3.11. `xgboost` 3.2.0 is the newest that installs on 3.10; 3.3 and later need 3.12.
