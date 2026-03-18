import joblib
import pandas as pd

from common.config import load_config
from projects.customer_segmentation.metrics import evaluate_clustering

CONFIG_PATH_DATA = "projects/customer_segmentation/config.yaml"

config = load_config(CONFIG_PATH_DATA)

X = pd.read_parquet(config["data"]["input_path"])

pipeline = joblib.load(config["artifacts"]["model_path"])
pipeline.fit(X)

labels = pipeline.named_steps["model"].labels_

metrics = evaluate_clustering(pipeline.named_steps['scaler'].transform(X), labels)
print("Clustering metrics:", metrics)

X_clustered = X.copy()
X_clustered['Cluster'] = labels
profile = X_clustered.groupby('Cluster').mean()
print("\nCluster profiling:\n", profile)