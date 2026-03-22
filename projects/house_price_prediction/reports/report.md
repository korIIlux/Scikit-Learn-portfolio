_Technical Report — House Price Prediction_

---

**Dataset Summary**

The working dataset contains residential property sales records with engineered location and structural features derived from the Melbourne housing market dataset.

Observations:

1. moderate missing values in parking and building-related features
2. high cardinality categorical variables
3. strong location influence on target price

Because the task is regression, RMSE, MAE, and R2 were prioritized.

---

**EDA**

Main findings:

1. building area strongly correlates with price
2. room count and bathrooms have strong structural influence
3. longitude and latitude carry strong location signal
4. seller frequency contributes weak but usable signal
5. categorical suburb distribution is highly fragmented

---

**Preprocessing Decisions**

Several preprocessing strategies were applied:

1. numerical features scaled for linear models
2. one-hot encoding applied to categorical features
3. median imputation used for numerical missing values
4. preprocessing integrated into scikit-learn Pipeline to prevent leakage

Separate preprocessors were built for:

1. linear models
2. tree-based models

---

**Feature Engineering**

Created housing-oriented features:

1. SellerG frequency encoding
2. suburb frequency grouping
3. distance to CBD
4. season extraction from sale date
5. grouped parking imputation

These features improved nonlinear price learning.

---

**Baseline Models**

Five baseline models were tested:

1. Linear Regression
2. Ridge Regression
3. Lasso Regression
4. Random Forest
5. HistGradientBoostingRegressor

---

**Cross-Validation**

Best model was evaluated using 5-fold cross-validation.

Best mean scores:

1. stable RMSE across folds
2. low variance between splits
3. consistent nonlinear performance

This confirmed strong model stability.

---

**Feature Importance**

Top influential features identified by permutation importance:

1. BuildingArea
2. Rooms
3. Bathroom
4. DistanceToCBD
5. Landsize

Interpretation:

1. house physical size dominates price formation
2. central location strongly increases property value
3. room structure remains highly predictive
4. price depends on multi-feature nonlinear interaction

---

**Final Conclusion**

HistGradientBoostingRegressor was selected as the final model because it delivered:

1. strongest regression performance
2. stable cross-validation
3. robust nonlinear learning
4. strong handling of mixed numeric and categorical signals

The final production version stores the full preprocessing + model pipeline as artifact for reproducible inference.