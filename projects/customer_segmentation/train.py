import joblib
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from common.config import load_config, build_paths

CONFIG_PATH_DATA = "projects/customer_segmentation/config.yaml"
config = load_config(CONFIG_PATH_DATA)

df_path, model_path = build_paths(config)

X = pd.read_parquet(df_path)

pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('model', AgglomerativeClustering(
        n_clusters=config["model"]["n_clusters"],
        linkage=config["model"]["linkage"],
    ))
])

pipeline.fit(X)

labels = pipeline.named_steps["model"].labels_

joblib.dump(pipeline, model_path)

print("Training done, pipeline saved.")