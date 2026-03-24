import joblib
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline


def tune_hyperparams(X_train, y_train, tree_preprocessor, config):
    pipeline = Pipeline([
        ("preprocessor", tree_preprocessor),
        ("model", HistGradientBoostingRegressor(random_state=config["params"]["random_state"])),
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
        cv=config["params"]["cv"],
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
        verbose=2
    )

    grid.fit(X_train, y_train)

    print("\nBest Parameters:")
    print(grid.best_params_)

    print(f"\nBest CV RMSE: {-grid.best_score_:.2f}")

    best_model = grid.best_estimator_

    joblib.dump(best_model, config["artifacts"]["model_path"])

    print("\nBest model saved successfully.")