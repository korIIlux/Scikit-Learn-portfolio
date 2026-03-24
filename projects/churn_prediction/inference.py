import joblib

from common.config import load_config, build_paths
from common.data_loader import load_data


CONFIG_PATH_DATA = "projects/churn_prediction/config.yaml"
config = load_config(CONFIG_PATH_DATA)

df_path, model_path = build_paths(config)

df = load_data(df_path)

sample = df.drop(columns=["Churn"]).iloc[[0]]

model = joblib.load(model_path)

prediction = model.predict(sample)

print("Prediction:", prediction)