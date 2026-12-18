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

Task	Member
Repository, Dataset, EDA, Cleaning & Preprocessing	Sama
Linear Models	Gamal
Decision Tree	Salma
SVR	Mariam
Analysis and Model Comparison	Hamza
Bonus Model	Loay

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

We also created a function called get_data() to make it easier for team members to get the same training and testing data. It is defined in the cleaning notebook and kept in `data.py`, so the other notebooks can import it instead of writing their own copy. `Linear_Models.ipynb` and `Model_Comparison.ipynb` do.

Use get_data(scaled=True) for models that need scaled data.

BMI did not help, so get_data() leaves it out and every model uses the same seven features.

Models

We are working with the following main models:

* Linear Models
* Decision Tree
* Support Vector Regression (SVR)

We also have a bonus model.

Model Analysis

After the three main models, we compared their results on the same split and the same features. SVR (RBF) came out on top of the course models and the bonus models, with a test RMSE of 0.3098.

Hamza did the comparison and checked for a newer version of the best model, which is where nu-SVR came from. On the same split the nu-SVR gets a test RMSE of 0.2993 against 0.3098 for the SVR, so nu-SVR is the best model in the project and it is the model the app shows first. He also helped with the GUI.

Results

Every row is a test score on the same 3,000 held-out rows of the 80/20 split.

| Model | Test RMSE | Test MAE | Test R2 | Notebook |
| --- | --- | --- | --- | --- |
| Dummy (mean) | 63.5667 | 53.9279 | -0.0012 | Model_Comparison.ipynb |
| Linear Regression | 11.4889 | 8.4415 | 0.9673 | Model_Comparison.ipynb |
| Decision Tree (tuned) | 5.0278 | 3.3228 | 0.9937 | Decision_Tree.ipynb |
| Decision Tree (refit) | 5.1015 | 3.3458 | 0.9935 | Model_Comparison.ipynb |
| HistGradientBoosting (tuned) | 1.5989 | 1.0562 | 0.9994 | Bonus_Model.ipynb |
| LightGBM (tuned) | 1.5283 | 1.0215 | 0.9994 | Bonus_Model.ipynb |
| XGBoost (tuned) | 1.5057 | 1.0677 | 0.9994 | Bonus_Model.ipynb |
| SVR (RBF) | 0.3098 | 0.2622 | 0.99998 | Model_Comparison.ipynb |
| nu-SVR | 0.2993 | 0.2558 | 0.99998 | Newer_Model_Experiment.ipynb |

The two bonus models are trained on eight features in Bonus_Model.ipynb, which keeps the BMI column. On the seven-feature split in Model_Comparison.ipynb the same two models get 1.2694 and 1.3595.

Project Files

* calories.csv – the dataset.
* EDA (3).ipynb – the exploratory analysis.
* Cleaning_Preproceesing (1).ipynb – the cleaning, the preprocessing and the get_data() function.
* SVR_update 5.ipynb – the SVR model.
* Bonus_Model.ipynb – the bonus models (XGBoost, LightGBM and HistGradientBoosting).
* Linear_Models.ipynb – Linear Regression, Ridge and Lasso.
* Decision_Tree.ipynb – the decision tree, the depth check, the grid search and the pruning.
* Model_Comparison.ipynb – every model on the same split, the decision tree refit and the BMI check.
* data.py – the shared get_data() function.
* Newer_Model_Experiment.ipynb – the three course models, the wider SVR grid and the newer models, nu-SVR among them. It writes nu_svr_model.pkl.
* app.py – the Streamlit app.
* hero.jpg – the photo at the top of the app.
* final_svr_model.pkl, svr_metadata.pkl, nu_svr_model.pkl – the saved models the app loads.
* requirements.txt – the libraries the app and the notebooks need. scikit-learn is fixed at 1.6.1 because the saved .pkl models were created with that version. streamlit is 1.49 or newer because the app uses the `width="stretch"` argument, and scipy is there for the ARD fit in the newer-model notebook.

Every member's notebooks are on this branch, and the same files also sit on each member's own branch.

How to Run

The app:

1. `pip install -r requirements.txt`
2. `streamlit run app.py`

A notebook:

1. `pip install -r requirements.txt`
2. Open the notebook in Google Colab or Jupyter Notebook.
3. Keep `calories.csv` and `data.py` next to the notebook. Both are in the repo, and the notebooks read the local `calories.csv` and only download it when it is missing.
4. Run the cells in order.
