_Fraud Detection_

---
**Project Overview**

This project detects fraudulent financial transactions using classical machine learning models built with scikit-learn.

The goal is to identify suspicious transfers with high precision while preserving recall, minimizing false positives in highly imbalanced transactional data.

The project is based on the synthetic financial transaction dataset PaySim, designed to simulate real-world mobile payment fraud scenarios.

---
**Problem Statement**

Fraud detection is a critical problem in financial systems because even a small number of undetected fraudulent operations may lead to significant losses.

The dataset contains transaction-level behavioral and balance-related features such as:
1. transaction type
2. transaction amount
3. sender balance before and after transaction
4. receiver balance before and after transaction
5. sender and receiver account prefixes
6. transaction time (hour / day)

Target variable: Fraud (0 - legitimate, 1 - fraud)

Fraud cases are highly imbalanced and concentrated mainly in:
1. CASH-OUT
2. TRANSFER

---
**Tech Stack**

1. Python 
2. Pandas
3. NumPy
4. Matplotlib
5. Scikit-learn
---
**ML Workflow**

1. EDA (Exploratory Data Analysis)
2. Feature Engineering
3. Preprocessing Pipeline
4. Baseline Models Comparison
5. Cross-Validation
6. Feature Importance Analysis
7. Final Model Export
---
**Feature Engineering**

The following fraud-oriented features were created:
1. balance delta features
2. balance mismatch flag
3. zero balance indicators
4. transaction amount ratio
5. sender / receiver frequency encoding
6. account prefix extraction
7. hour and day extraction from transaction step
---
**Models Tested**

1. logistic Regression
2. K-Nearest-Neighbors
3. Random Forest

Final Selected model: Random Forest

---
**Final Performance**

Main Metrics:
1. Precision = 0.997
2. Recall = 0.977
3. F1-Score = 0.987
4. ROC-AUC = 0.997

The model demonstrates strong fraud separation while preserving high recall.

---
How to Run

1. python -m projects.fraud_detection.train - Train model
2. python -m projects.fraud_detection.evaluate - Evaluate model
3. python -m projects.fraud_detection.inference - Run inference
___
**Key Business Insight**

The strongest fraud drivers are:
1. balance inconsistency after transaction
2. sender balance depletion patterns
3. abnormal amount to-balance ratios
4. transfer category behavior
5. account prefix structure

These signals allow the model to detect fraud patterns beyond simple transaction amount thresholds.