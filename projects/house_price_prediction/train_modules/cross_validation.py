from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingRegressor


def process_cross_validation(X, y, tree_preprocessor, config):
    pipeline = Pipeline([
        ("preprocessor", tree_preprocessor),
        ("model", HistGradientBoostingRegressor(random_state=config["params"]["random_state"]))
    ])

    scores = cross_val_score(
        pipeline,
        X,
        y,
        cv=config["params"]["cv"],
        scoring="neg_root_mean_squared_error",
        n_jobs=-1
    )

    rmse_scores = -scores

    # Output
    print("\nCross-validation RMSE scores:")
    print(rmse_scores)

    print(f"\nMean RMSE: {rmse_scores.mean():.2f}")
    print(f"Std RMSE: {rmse_scores.std():.2f}")