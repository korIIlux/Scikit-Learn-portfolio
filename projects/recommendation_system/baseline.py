from pathlib import Path

import joblib
from sklearn.neighbors import NearestNeighbors


def train_knn(X, n_neighbors=10):
    model = NearestNeighbors(
        n_neighbors=n_neighbors,
        metric='cosine'
    )
    model.fit(X)
    return model


def save_model(model, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def run_baseline(X, config):

    model = train_knn(X, n_neighbors=10)

    save_model(model, config["artifacts"]["baseline_model_path"])

    print("Baseline training completed")

    return model
