_Technical Report - Customer churn prediction_

___

**Dataset Summary**

In dataset contains 3333 customer records and 11 numerical features.

Observations:
1. no missing values
2. no categorical features
3. moderate class imbalance (~15% churn)

Because of imbalance, ROC-AUC and F1-score were prioritized over accuracy.
___

**EDA**

Main findings:
1. strong correlation between DataUsage and DataPlan
2. MonthlyCharge partially depends on usage-related features
3. churn customers tend to have higher customer service interaction

___
**Preprocessing Decisions**

StandardScaler was applied since all features are numerical.

No encoding was required.

Preprocessing was integrated into sklearn Pipeline to avoid leakage.

___
**Baseline Models**

Three baseline models were tested:

1. Logistic Regression
2. Random Forest
3. Gradient Boosting

___

**Cross-Validation**

All models demonstrated stable CV scores.

Best mean ROC-AUC: _Gradient Boosting ≈ 0.915_

This confirmed model stability.

___

**Hyperparameter Tuning**

RandomizedSearchCV was applied to Gradient Boosting.

Optimized parameters improved ROC-AUC and balanced class prediction.

___
**Feature Importance**

Permutation importance identified the most influential features:

1. DayMins
2. MonthlyCharge
3. CustServCalls
4. DataUsage
5. ContractRenewal

Interpretation:

1. intensive daily usage strongly affects churn probability
2. billing level (MonthlyCharge) is directly connected to customer retention
3. frequent customer service calls indicate dissatisfaction
4. contract renewal remains one of the strongest retention signals
5. These features provide direct business value for churn prevention

___

**Final Conclusion**

Gradient Boosting was selected as final model because it delivered:

1. best ROC-AUC
2. stable CV performance
3. strong interpretability

The final production version stores the trained pipeline as artifact for reproducible inference.