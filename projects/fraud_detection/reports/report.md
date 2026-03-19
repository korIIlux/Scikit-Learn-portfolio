*Technical Report — Fraud Detection*

---

**Dataset Summary**

The working dataset contains 2,000,000 transaction records and engineered transactional features derived from the original PaySim data.

Observations:

1. no missing values
2. strong class imbalance (0.13% fraud)
3. fraud concentrated only in selected transaction types

Because of severe imbalance, Precision, Recall, F1-score, PR-AUC, and ROC-AUC were prioritized over Accuracy.

---

**EDA**

Main findings:

1. fraudulent transactions occur almost exclusively in TRANSFER and CASH_OUT
2. balance inconsistencies strongly correlate with fraud
3. zero balances are frequent in suspicious sender patterns
4. amount distributions are highly skewed

---

**Preprocessing Decisions**

Several preprocessing strategies were applied:

1. numerical features scaled for linear models
2. one-hot encoding applied to categorical transaction features
3. binary fraud indicators passed directly
4. preprocessing integrated into scikit-learn Pipeline to prevent leakage

Separate preprocessors were built for:

1. linear models
2. tree-based models

---

**Feature Engineering**

Created fraud-oriented features:

1. orig_delta
2. dest_delta
3. balance_mismatch
4. orig_zero
5. dest_zero
6. amount_ratio
7. sender frequency
8. receiver frequency
9. account prefixes
10. hour / day extraction

These features significantly improved fraud signal separability.

---

**Baseline Models**

Three baseline models were tested:

1. Logistic Regression
2. K-Nearest Neighbors
3. Random Forest

---

**Cross-Validation**

All models were evaluated using stratified cross-validation.

Best mean scores:

1. Precision ≈ 0.9968
2. Recall ≈ 0.9774
3. F1-score ≈ 0.9869
4. ROC-AUC ≈ 0.9966

This confirmed strong model stability.

---

**Feature Importance**

Top influential features identified by Random Forest:

1. balance_mismatch
2. orig_delta
3. amount_ratio
4. newbalanceOrig
5. oldbalanceOrg

Interpretation:

1. transaction consistency is the strongest fraud signal
2. sender balance dynamics strongly influence fraud probability
3. relative transaction size matters more than raw amount
4. fraud depends on multi-feature interaction rather than one dominant variable

---

**Final Conclusion**

Random Forest was selected as the final model because it delivered:

1. strongest fraud detection performance
2. stable cross-validation
3. interpretable feature importance
4. robust handling of nonlinear feature interactions

The final production version stores the full preprocessing + model pipeline as artifact for reproducible inference.

