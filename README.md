# Linear Models: Calories Burnt Prediction

Linear Regression, Ridge and Lasso, in `Linear_Models.ipynb`. It uses the same seven features and the same 80/20 split as `Model_Comparison.ipynb`, so the numbers can be read against that table. It also shows the coefficients and a residual plot.

## How to run

1. `pip install -r requirements.txt`
2. Open `Linear_Models.ipynb` in Jupyter or Google Colab.
3. Run all the cells.

The notebook loads `calories.csv` from this folder. If it is missing, it downloads the copy from `main`.

## Files

| File | What it is |
| --- | --- |
| `Linear_Models.ipynb` | The three linear models |
| `calories.csv` | The dataset, 15,000 rows |
| `requirements.txt` | Package versions |

Python 3.10. scikit-learn 1.7.2 is the newest version that installs on it.
