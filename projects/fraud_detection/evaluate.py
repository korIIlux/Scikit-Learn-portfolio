import joblib
import pandas as pd

from common.config import load_config, build_paths
from projects.fraud_detection.metrics import calculate_metrics

CONFIG_PATH_DATA = "projects/fraud_detection/config.yaml"

def main():
    config = load_config(CONFIG_PATH_DATA)
    df_path, model_path = build_paths(config)

    pipeline = joblib.load(model_path)
    X_test, y_test = joblib.load(config["artifacts"]["test_data_path"])

    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    scores = calculate_metrics(y_test, y_pred, y_proba)

    print(pd.DataFrame([scores]).T)


if __name__ == "__main__":
    main()