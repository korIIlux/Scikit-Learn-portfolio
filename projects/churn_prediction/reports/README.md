_Customer Churn Prediction_ 

----

**Project Overview**

This project predicts telecom customer churn using classical machine learning models built with scikit-learn.

The aim is to identify customers with high churn probability and understand which behavioral features influence churn the most

-----

**Problem statement**

Customer churn is a critical business problem for telecom companies because retaining existing customers is often cheaper than acquiring new ones.

The dataset contains customer behavioral and billing-related features such as:

1. account duration
2. service renewal status
3. data plan usage
4. customer service calls 
5. daily minutes usage
6. roaming minutes 

Target variable: Churn (0 - retained; 1 - churned)

---
**Tech Stack**

1. Python
2. Pandas
3. Matplotlib
4. Scikit-Learn
---
**ML Workflow**

1. EDA (Exploratory Data Analysis)
2. Preprocessing Pipeline
3. Baseline Models Comparison
4. Cross-Validation
5. Hyperparameter Tuning
6. Feature Importance Analysis
7. Final Model Export

----
**Models Tested**

1. Logistic Regression
2. Random Forest
3. Gradient Boosting

Final selected model: Gradient Boosting Classifier

---
**Final Performance**

Main Metric: _ROC-AUC ≈ 0.86_

---

**How to run**

1. python -m projects.churn_prediction.train (Train model)
2. python -m projects.churn_prediction.evaluate (Evaluate model)
3. python -m projects.churn_prediction.inference (Run inference)

---

**Key business isight**

The strongest churn drivers are:
1. heavy daytime users are more price-sensitive
2. higher bills increase churn pressure
3. service friction predicts churn risk
