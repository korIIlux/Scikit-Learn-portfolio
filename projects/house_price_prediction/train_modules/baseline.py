import pandas as pd
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge, Lasso, LinearRegression
from sklearn.pipeline import Pipeline

from projects.house_price_prediction.utils.metrics import regression_metrics


def train_baseline_models(X_train, X_test, y_train, y_test, linear_regressor, tree_regressor, config):
    models = {
        "linear_regression": Pipeline([
            ("preprocessor", linear_regressor),
            ("model", LinearRegression())
        ]),

        "ridge": Pipeline([
            ("preprocessor", linear_regressor),
            ("model", Ridge())
        ]),

        "lasso": Pipeline([
            ("preprocessor", linear_regressor),
            ("model", Lasso())
        ]),

        "random_forest": Pipeline([
            ("preprocessor", tree_regressor),
            ("model", RandomForestRegressor(random_state=config["params"]["random_state"])),
        ]),

        "hist_gradient_boosting": Pipeline([
            ("preprocessor", tree_regressor),
            ("model", HistGradientBoostingRegressor(random_state=config["params"]["random_state"])),
        ])
    }

    results = {}

    for name, pipeline in models.items():
        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_test)

        results[name] = regression_metrics(y_test, preds)


    results_df = pd.DataFrame(results).T
    results_df.sort_values("RMSE", inplace=True)

    results_df.to_csv(config["reports"]["baseline_result_path"])

    print(f"Baseline models results saved to {config['reports']['baseline_result_path']}")
    print(f"\n Best model based on statistics: {results_df.iloc[0]}")