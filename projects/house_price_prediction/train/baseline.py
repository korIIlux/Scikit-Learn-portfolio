import pandas as pd
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge, Lasso, LinearRegression
from sklearn.pipeline import Pipeline

from projects.house_price_prediction.metrics import regression_metrics
from projects.house_price_prediction.train.preprocessing import get_linear_preprocessor, get_tree_preprocessor
from projects.house_price_prediction.utils import train_test_split_dataset


df = pd.read_csv("../datasets/interim/melb_interim.csv")
X = df.drop(columns=["Price"])
y = df["Price"]

X_train, X_test, y_train, y_test = train_test_split_dataset(X, y)

models = {
    "linear_regression": Pipeline([
        ("preprocessor", get_linear_preprocessor()),
        ("model", LinearRegression())
    ]),

    "ridge": Pipeline([
        ("preprocessor", get_linear_preprocessor()),
        ("model", Ridge())
    ]),

    "lasso": Pipeline([
        ("preprocessor", get_linear_preprocessor()),
        ("model", Lasso())
    ]),

    "random_forest": Pipeline([
        ("preprocessor", get_tree_preprocessor()),
        ("model", RandomForestRegressor(random_state=42))
    ]),

    "hist_gradient_boosting": Pipeline([
        ("preprocessor", get_tree_preprocessor()),
        ("model", HistGradientBoostingRegressor(random_state=42))
    ])
}

results = {}

for name, pipeline in models.items():
    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)

    results[name] = regression_metrics(y_test, preds)


results_df = pd.DataFrame(results).T
results_df.sort_values("RMSE", inplace=True)

results_df.to_csv("reports/baseline_results.csv")
# print("\nСравнение моделей (от лучшей к худшей):")
# print(results_df)