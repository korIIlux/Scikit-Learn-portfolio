import joblib

from common.config import load_config
from common.data_loader import load_data


CONFIG_PATH_DATA = "projects/churn_prediction/config.yaml"

config = load_config(CONFIG_PATH_DATA)


df = load_data(config["data"]["raw_path"])

sample = df.drop(columns=["Churn"]).iloc[[0]]

model = joblib.load(config["artifacts"]["model_path"])

prediction = model.predict(sample)

print("Prediction:", prediction)