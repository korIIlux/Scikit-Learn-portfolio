import joblib

from common.config import load_config, build_paths
from common.data_loader import load_data
from projects.churn_prediction.model_utils import tune_gradient_boosting
from projects.churn_prediction.preprocessing import split_data

CONFIG_PATH_DATA = "projects/churn_prediction/config.yaml"
config = load_config(CONFIG_PATH_DATA)

df_path, model_path = build_paths(config)

df = load_data(df_path)

X_train, X_test, y_train, y_test = split_data(
    df,
    config["target"]["column"],
    config["split"]["test_size"],
    config["split"]["random_state"]
)

search = tune_gradient_boosting()

search.fit(X_train, y_train)

best_model = search.best_estimator_

joblib.dump(best_model, model_path)

print("Model saved.")
print(f"Best model: {best_model} \n Best score: {search.best_score_}")