import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

from projects.house_price_prediction.train.preprocessing import get_tree_preprocessor
from projects.house_price_prediction.utils import train_test_split_dataset

df = pd.read_csv("../datasets/interim/melb_interim.csv")

X = df.drop(columns=["Price"])
y = df["Price"]

X_train, X_test, y_train, y_test = train_test_split_dataset(X, y)

pipeline = Pipeline([
    ("preprocessor", get_tree_preprocessor()),
    ("model", HistGradientBoostingRegressor(random_state=42))
])

param_grid = {
    "model__learning_rate": [0.03, 0.05, 0.1],
    "model__max_depth": [3, 5, 7],
    "model__max_iter": [100, 200],
    "model__min_samples_leaf": [10, 20]
}

grid = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    cv=5,
    scoring="neg_root_mean_squared_error",
    n_jobs=-1,
    verbose=2
)

grid.fit(X_train, y_train)

print("\nBest Parameters:")
print(grid.best_params_)

print(f"\nBest CV RMSE: {-grid.best_score_:.2f}")

best_model = grid.best_estimator_

joblib.dump(best_model, "../artifacts/models/best_hist_gradient_boosting.pkl")

print("\nBest model saved successfully.")