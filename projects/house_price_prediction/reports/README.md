_House Price Prediction_

---

**Project Overview**

This project predicts residential property prices using classical machine learning regression models built with scikit-learn.

The goal is to estimate house market value based on structural, geographic, and categorical property attributes while comparing linear and nonlinear regression approaches.

The project is based on the Melbourne Housing Snapshot dataset, which contains real housing market transactions from Melbourne.

---

**Problem Statement**

House price estimation is a core regression problem in real estate analytics because pricing depends on multiple nonlinear interactions between physical house properties and location-based signals.

The dataset contains property-level features such as:

1. number of rooms
2. distance to city center
3. land size
4. building area
5. bathroom count
6. parking capacity
7. subrub
8. sale method
9. regional zone
10. geographic coordinates

Target variable: Price

Property prices show strong right-skewed distribution and significant dependence on geographic location.

---

**Tech stack:**

1. Python
2. Pandas
3. NumPy
4. Matplotlib
5. Sckit-Learn

----

**ML Workflow**

1. EDA (Exploratory Data Analysis)
2. Feature Engineering
3. Preprocessing Pipeline
4. Baseline Models Comparison
5. Cross-Validation
6. Hyperparameter Tuning
7. Feature Importance Analysis
8. Final Model Export

---

**Feature Engineering**

The following housing-oriented features were created:

1. seller frequency encoding
2. subrub frequency grouping
3. distance to CBD
4. seasonal sale extraction
5. grouped parking value imputation

---

**Models Tested**

1. Linear Regression
2. Ridge Regression
3. Lasso Regression
4. Random Forest
5. HistGradientBoostingRegressor

Final selected model: HistGradientBoostingRegressor

---

**Final Performance**

Main Metrics:
1. RMSE = 250797
2. MAE = 160306
3. R2 = 0.84

The final model demonstrates strong nonlinear price estimation performance.

---

**How to Run**

1. python -m projects.house_price_prediction.train
2. python -m projects.house_price_prediction.evaluate
3. python -m projects.house_price_prediction.inference

---

**Key Business Insight:**

The strongest house price drivers are:

1. Distance to CBD
2. Region
3. geographic location
4. Room count
5. Bathroom count

These signals confirm that both physical structure and location dominate market pricing.