import joblib

from common.config import load_config
from common.data_loader import load_data
from projects.churn_prediction.metrics import evaluate_model
from projects.churn_prediction.preprocessing import split_data


CONFIG_PATH_DATA = "projects/churn_prediction/config.yaml"

config = load_config(CONFIG_PATH_DATA)


df = load_data(config["data"]["raw_path"])

X_train, X_test, y_train, y_test = split_data(
    df,
    config["target"]["column"],
    config["split"]["test_size"],
    config["split"]["random_state"]
)

model = joblib.load(config["artifacts"]["model_path"])

evaluate_model(model, X_test, y_test)