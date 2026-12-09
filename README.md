# Linear Models: Calories Burnt Prediction

`Linear_Models.ipynb` fits Linear Regression, Ridge and Lasso on the same seven features and the same 80/20 split as `Model_Comparison.ipynb`, so its rows can sit next to that table without adjustment. It also looks at what the coefficients mean and what the larger penalties do.

## How to run

1. `pip install -r requirements.txt`
2. Open `Linear_Models.ipynb` in Jupyter or Google Colab.
3. Run every cell from top to bottom.

The notebook reads `calories.csv` from this folder, and falls back to the copy on `main` only if the local file is missing.

## Files

| File | What it is |
| --- | --- |
| `Linear_Models.ipynb` | Linear Regression, Ridge, Lasso, coefficients, residual plot |
| `calories.csv` | The dataset (15,000 rows) |
| `requirements.txt` | Pinned versions |

## Requirements

Python 3.10. `scikit-learn` 1.7.2 is the newest version that installs on 3.10.
