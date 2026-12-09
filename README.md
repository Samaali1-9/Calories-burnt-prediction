# Model Comparison and Newer Model Experiment (branch `hamza`)

This branch holds my part of the Calories Burnt Prediction project: the analysis. It has two notebooks, the dataset, two figures and a requirements file. There is no app code here. The Streamlit app lives on `main`.

## Files

| File | What it is |
| --- | --- |
| `Model_Comparison.ipynb` | Trains Dummy, Linear Regression, Decision Tree, SVR (RBF), XGBoost and LightGBM on one 80/20 split with the same seven features, and compares them with a table and charts. Also checks BMI, and states that there is no public score to beat. |
| `Newer_Model_Experiment.ipynb` | Compares the three course models, then tries newer SVM ideas (a wider SVR grid, nu-SVR, LS-SVR, an ARD kernel, random Fourier features) against the SVR baseline, with a bootstrap check of the difference. |
| `model_comparison.png` | Figure saved by `Newer_Model_Experiment.ipynb`: the SVR variants compared. |
| `error_breakdown.png` | Figure saved by `Newer_Model_Experiment.ipynb`: where the errors sit. |
| `calories.csv` | The dataset, 15,000 rows. |
| `requirements.txt` | Pinned library versions. |

`predict.py` was removed from this branch (commit 42d9639), and no `.pkl` file is committed. `Model_Comparison.ipynb` writes `best_model.pkl` and `best_model_metadata.pkl` next to itself when you run it, but they are not stored here.

## Results

- In `Model_Comparison.ipynb`, SVR (RBF) is best with test RMSE 0.3098 and R2 0.99998. BMI makes no real difference.
- In `Newer_Model_Experiment.ipynb`, nu-SVR is slightly better than the SVR baseline. Its conclusion cell has the numbers.
- R2 is so high because calories in this dataset are almost a function of the seven inputs. It does not show the model would work as well on a new person.

## How to run

1. Use Python 3.10 and run `pip install -r requirements.txt`.
2. Open a notebook in Jupyter or Google Colab and run every cell from top to bottom.
3. `Model_Comparison.ipynb` takes about 40 seconds. `Newer_Model_Experiment.ipynb` is slower because of the SVR fits.
4. Both notebooks need an internet connection for a few cells, which read `calories.csv` from the `main` branch on GitHub.
