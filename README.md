# Model comparison (branch `hamza`)

This is my part of the Calories Burnt Prediction project: comparing the models on the same data and picking the best one for the app. The branch has two notebooks, the dataset, two figures and `requirements.txt`. The Streamlit app is not here, it is on `main`.

## Files

- `Model_Comparison.ipynb` - Dummy, Linear Regression, Decision Tree, SVR, XGBoost and LightGBM on one 80/20 split with the same seven features, compared in a table and a few charts. It also checks whether BMI helps.
- `Newer_Model_Experiment.ipynb` - compares the three course models, then tries newer SVM versions (a wider SVR grid, nu-SVR, LS-SVR, an ARD kernel and random Fourier features) against the SVR baseline, with a bootstrap check.
- `model_comparison.png` - the SVR variants compared, written by `Newer_Model_Experiment.ipynb`.
- `error_breakdown.png` - where the errors sit, written by `Newer_Model_Experiment.ipynb`.
- `calories.csv` - the dataset, 15,000 rows.
- `requirements.txt` - the library versions I used.

`Model_Comparison.ipynb` writes `best_model.pkl` and `best_model_metadata.pkl` next to itself when it runs. Neither file is committed, and `predict.py` was removed from this branch. The app on `main` uses its own saved model.

## Results

SVR (RBF) is the best model in `Model_Comparison.ipynb`, with test RMSE 0.3098 and R2 0.99998. BMI does not change the result. In `Newer_Model_Experiment.ipynb` nu-SVR comes out slightly better than the baseline. R2 is this high because calories in this dataset are almost a function of the seven inputs, which does not mean the model will be that accurate on a new person.

## How to run

Use Python 3.10 and run `pip install -r requirements.txt`. Open a notebook in Jupyter or Google Colab and run the cells from the top. `Model_Comparison.ipynb` takes about 40 seconds, and `Newer_Model_Experiment.ipynb` is slower because of the SVR fits. Some cells download `calories.csv` from `main` on GitHub, so they need an internet connection.
