import pandas as pd
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingRegressor

from projects.house_price_prediction.train.preprocessing import get_tree_preprocessor


df = pd.read_csv("../datasets/interim/melb_interim.csv")

X = df.drop(columns=["Price"])
y = df["Price"]

pipeline = Pipeline([
    ("preprocessor", get_tree_preprocessor()),
    ("model", HistGradientBoostingRegressor(random_state=42))
])

scores = cross_val_score(
    pipeline,
    X,
    y,
    cv=5,
    scoring="neg_root_mean_squared_error",
    n_jobs=-1
)

rmse_scores = -scores

# Output
print("\nCross-validation RMSE scores:")
print(rmse_scores)

print(f"\nMean RMSE: {rmse_scores.mean():.2f}")
print(f"Std RMSE: {rmse_scores.std():.2f}")