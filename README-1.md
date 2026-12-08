# Linear Models and the Streamlit app — Calories Burnt Prediction

This branch holds the three linear models and the GUI: `Linear_Models.ipynb` and `app.py`.

## What it does

`Linear_Models.ipynb` fits Linear Regression, Ridge and Lasso on the same seven features and the same 80/20 split as `Model_Comparison.ipynb`, so its rows can sit next to that table without adjustment. It also looks at what the coefficients mean and what the larger penalties do.

`app.py` is a small Streamlit form: seven inputs, one predicted number.

## How to run the notebook

1. `pip install -r requirements.txt`
2. Open `Linear_Models.ipynb` in Jupyter or Google Colab.
3. Run every cell from top to bottom.

## How to run the app

The app needs a trained model first.

1. Open `Model_Comparison.ipynb` (Hamza's notebook, branch `hamza`) and run it from top to bottom. It writes `best_model.pkl` and `best_model_metadata.pkl`.
2. Copy those two files next to `app.py`.
3. `pip install -r requirements.txt`
4. `streamlit run app.py`

If the two files are missing, the app says which ones and which notebook to run, and stops. It does not train anything by itself.

## Note on the file names

The app reads `best_model.pkl` and `best_model_metadata.pkl`, the names `Model_Comparison.ipynb` writes. The main branch stores a different model as `final_svr_model.pkl` and `svr_metadata.pkl`, so the app will not pick that up without a rename or a code change. Writing it down here so it is not a surprise at the demo.

## Files

| File | What it is |
| --- | --- |
| `Linear_Models.ipynb` | Linear Regression, Ridge, Lasso, coefficients, residual plot |
| `app.py` | The Streamlit GUI |
| `predict.py` | Loads the saved model and predicts from seven inputs |
| `calories.csv` | The dataset (15,000 rows) |
| `requirements.txt` | Pinned versions |

## Requirements

Python 3.10. `scikit-learn` 1.7.2 is the newest version that installs on 3.10.
