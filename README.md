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
Linear Models & Part of GUI	Gamal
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

We also created a function called get_data() to make it easier for team members to get the same training and testing data.

Use get_data(scaled=True) for models that need scaled data.

Models

We are working with the following main models:

* Linear Models
* Decision Tree
* Support Vector Regression (SVR)

We also have a bonus model.

Model Analysis

After implementing the three main models, we will compare their results to find which one performs best.

Hamza will handle the comparison and check for possible newer versions or improvements to the best-performing model. He will also help with the GUI.

Project Files

* calories.csv – Dataset.
* EDA.ipynb – Exploratory Data Analysis.
* Cleaning_Preprocessing.ipynb – Data Cleaning and Preprocessing.

How to Run

1. Open the notebook in Google Colab or Jupyter Notebook.
2. Make sure the dataset is available.
3. Run the cells in order.
