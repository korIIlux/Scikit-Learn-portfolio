import joblib
import pandas as pd

from common.config import load_config, build_paths
from projects.customer_segmentation.metrics import evaluate_clustering

CONFIG_PATH_DATA = "projects/customer_segmentation/config.yaml"
config = load_config(CONFIG_PATH_DATA)

df_path, model_path = build_paths(config)

X = pd.read_parquet(df_path, engine=config["engine"])

pipeline = joblib.load(model_path)
pipeline.fit(X)

labels = pipeline.named_steps["model"].labels_

metrics = evaluate_clustering(pipeline.named_steps['scaler'].transform(X), labels)
print("Clustering metrics:", metrics)

X_clustered = X.copy()
X_clustered['Cluster'] = labels
profile = X_clustered.groupby('Cluster').mean()
print("\nCluster profiling:\n", profile)