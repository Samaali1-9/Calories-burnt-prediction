Calories Burnt Prediction

About the Project

Our project is about predicting the number of calories burned during exercise using different information about a person, such as age, weight, height, exercise duration, heart rate, and body temperature.

We use Machine Learning regression models to make these predictions.

Dataset

* Source: Kaggle – Calories Burnt Prediction by RK
* File: calories.csv
* Number of rows: 15,000
* Number of columns: 9
* Target column: Calories

The dataset contains the following columns:

User_ID, Gender, Age, Height, Weight, Duration, Heart_Rate, Body_Temp, and Calories.

We removed User_ID because it is just an ID and does not help with prediction.

Team Members

| Task | Member | Branch |
| --- | --- | --- |
| Repository, Dataset, EDA, Cleaning & Preprocessing | Sama | `sama` |
| Linear Models | Gamal | `gamal` |
| Decision Tree | Salma | `salma` |
| SVR | Mariam | `mariam` |
| Analysis and Model Comparison | Hamza | `hamza` |
| Bonus Model | Loay | `louay` |

**How the repository is organised.** This branch (`main`) holds only the dataset and the app (the GUI). Each member's notebooks are on that member's own branch, together with the files they need to run (see the Project Files section below).

Project Workflow

1. EDA

We explored the dataset to understand the features and their relationships with Calories.

Some findings:

* The dataset has no missing values.
* Duration has the strongest correlation with Calories (0.96).
* Heart_Rate has a correlation of 0.90 with Calories.
* Body_Temp has a correlation of 0.82 with Calories.
* Height and Weight are highly correlated (0.96).
* The dataset contains 7,447 males and 7,553 females.

2. Data Cleaning

* Removed the User_ID column.
* Checked for missing values and invalid numerical values.
* Found one duplicated row after removing User_ID and kept it.
* Checked outliers and kept them because they may be valid values.

3. Preprocessing

* Converted Gender into numbers (Male = 1, Female = 0).
* Added a new column called BMI.
* Split the data into 80% training and 20% testing.
* Used random_state=42 to keep the same split.
* Applied StandardScaler to scale the features. The scaler was fitted on the training data only.

We also created a function called get_data() to make it easier for team members to get the same training and testing data. It is defined in `data.py`. The Decision Tree notebook imports it from there (its branch has its own copy of `data.py` next to the notebook). The Linear Models and Bonus notebooks carry a copy of the same function inside the notebook, and the SVR, Model Comparison and Newer Model notebooks repeat the same steps with the same settings (seven features, 80/20 split, random_state=42).

Use get_data(scaled=True) for models that need scaled data.

BMI did not help, so get_data() leaves it out and every model uses the same seven features.

Models

We are working with the following main models:

* Linear Models
* Decision Tree
* Support Vector Regression (SVR)

We also have a bonus model.

Model Analysis

After the three main models, we compared their results on the same split and the same features. SVR (RBF) came out on top of the course models and the bonus models, with a test RMSE of 0.3101.

Hamza did the comparison and checked for a newer version of the best model, which is where nu-SVR came from. On the same split the nu-SVR gets a test RMSE of 0.2993 against 0.3098 for the baseline SVR in that notebook, so nu-SVR is the best model in the project and it is the model the app shows first. He also helped with the GUI.

Results

Every row is a test score on the same 3,000 held-out rows of the 80/20 split.

| Model | Test RMSE | Test MAE | Test R2 | Notebook (branch) |
| --- | --- | --- | --- | --- |
| Dummy (mean) | 63.5667 | 53.9279 | -0.0012 | Model_Comparison.ipynb (`hamza`) |
| Linear Regression | 11.4889 | 8.4415 | 0.9673 | Model_Comparison.ipynb (`hamza`) |
| Decision Tree (tuned) | 5.0278 | 3.3228 | 0.9937 | decision_tree.ipynb (`salma`) |
| Decision Tree (refit) | 5.1015 | 3.3458 | 0.9935 | Model_Comparison.ipynb (`hamza`) |
| HistGradientBoosting (tuned) | 1.4099 | 0.9227 | 0.9995 | Bonus_Model.ipynb (`louay`) |
| LightGBM (tuned) | 1.3595 | 0.8961 | 0.9995 | Bonus_Model.ipynb (`louay`) |
| XGBoost (tuned) | 1.2694 | 0.8986 | 0.9996 | Bonus_Model.ipynb (`louay`) |
| SVR (RBF) | 0.3101 | 0.2624 | 0.99998 | Model_Comparison.ipynb (`hamza`) |
| nu-SVR | 0.2993 | 0.2558 | 0.99998 | Newer_Model_Experiment.ipynb (`hamza`) |

The bonus models use the same seven features as every other model.

Project Files

On `main`:

* calories.csv – the dataset. Keep this name and place: several notebooks download it from here when no local copy is next to them.
* app.py – the Streamlit app (the GUI).
* hero.jpg and `.streamlit/` – the photo and the theme of the app.
* final_svr_model.pkl, svr_metadata.pkl, nu_svr_model.pkl – the saved models the app loads.
* data.py – the shared get_data() function.
* requirements.txt – the libraries the app and the notebooks need. scikit-learn is fixed at 1.6.1 because the saved .pkl models were created with that version. streamlit is 1.49 or newer because the app uses the `width="stretch"` argument.

On the member branches (each branch has its own `calories.csv` next to the notebooks):

| Branch | Files |
| --- | --- |
| `sama` | EDA.ipynb – the exploratory analysis. Cleaning_Preprocessing.ipynb – the cleaning and the checks on the data. |
| `gamal` | Linear_Models u.ipynb – Linear Regression, Ridge and Lasso. |
| `salma` | decision_tree.ipynb – the decision tree, the depth check, the grid search and the pruning. It imports `data.py`, which is on the same branch. |
| `mariam` | SVR_update 5.ipynb – the SVR model, and final_svr_model.pkl. |
| `hamza` | Model_Comparison.ipynb – every model on the same split, the decision tree refit and the BMI check. Newer_Model_Experiment.ipynb – the wider SVR grid and the newer models, nu-SVR among them; it writes nu_svr_model.pkl. |
| `louay` | Bonus_Model.ipynb – the bonus models (XGBoost, LightGBM and HistGradientBoosting). |

How to Run

The app (from `main`):

1. `pip install -r requirements.txt`
2. `streamlit run app.py`

A notebook:

1. Open the member's branch on GitHub (the branch menu next to the file list), or run `git checkout <branch>`.
2. Open the notebook in Google Colab or Jupyter Notebook. In Colab, upload the notebook together with the other files of that branch (`calories.csv`, and `data.py` for the Decision Tree).
3. Locally, `pip install -r requirements.txt` from `main` covers the libraries of every notebook.
4. Run the cells in order.
