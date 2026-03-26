**Scikit-Learn Portfolio**

5 applied machine learning projects. 5 different business problems. Same principle: clean pipelines, reproducible logic, readable code.

---
**Why this repository exists**

This repository is my applied machine learning portfolio built around classical ML using scikit-learn.

The goal was simple:

not ot collect random notebooks, but to build several realistic end-to-end ML projects the way they would be structured in actual work:
1. with preprocessing separated from training
2. with evaluation isolated from tuning
3. with feature importance treated seriously
4. with inference runnable without opening notebooks

---

**What's inside?**

Five projects, five different ML problems types. 

1. **Customer Churn Prediction**

Binary classification for telecom churn risk.

Focus on churn drivers, retention risk, ROC-AUC optimization.

---
2. **Customer Segmentation**

Unsupervised clustering for retail behavior analysis.

Focus on RFM logic, cluster interpretation, business profiling.

---
3. **Fraud Detection**

Imbalanced classification for financial fraud signals.

Focus on precision / recall balance, fraud-oriented feature engineering, anomaly-sensitive learning. 

---
4. **House Price Prediction**

Regression for residential property valuation.

Focus on nonlinear price formation, geographic signal extraction, feature importance.

---

5. **Spotify Recommendation System**

Content-based recommendation using nearest-neighbor retrieval.

Focus on similarity search, surrogate recommendation metrics, interpretable recommendation pipeline. 

---

**Common ML philosophy across all projects**

Every project follow roughly the same structure:
1. EDA
2. Feature Engineering
3. Preprocessing Pipeline
4. Baseline Models
5. Cross-Validation
6. Evaluation
7. Tuning
8. Feature Importance
9. Inference

---

**Tech Stack**

1. Python
2. scikit-learn
3. Pandas
4. NumPy
5. matplotlib
6. YAML-based configs

No heavy frameworks here by design.

This repository is intentionally focused on what classical ML still does extremely well when used properly.

---

**How to explore**

Each project has its own folder with:
1. project README
2. technical report
3. train/evaluate/inference entrypoints
4. saved artifacts

You can enter any project and run it directly.

Example: _python -m projects.house_price_prediction.train_

---

**Field Notes**

A lot of useful machine learning still happens far away from hype.

No GPUs, No giant models, No magic

Just clean data, clear business, honest validation and enough curiosity to ask thy the model behaves the way it does.

This discipline usually scales better than excitement.