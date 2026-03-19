import joblib
import pandas as pd

from common.config import load_config

CONFIG_PATH_DATA = "projects/fraud_detection/config.yaml"

def predict_batch(data: pd.DataFrame):
    config = load_config(CONFIG_PATH_DATA)
    pipeline = joblib.load(config["artifacts"]["model_path"])

    probabilities = pipeline.predict_proba(data)[:, 1]
    predictions = pipeline.predict(data)

    return pd.DataFrame({
        "fraud_probability": probabilities,
        "prediction": predictions,
    })