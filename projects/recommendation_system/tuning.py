from pathlib import Path

import joblib
import numpy as np
from sklearn.neighbors import NearestNeighbors

from evaluate import sample_data


def fast_genre_consistency(sample_genres, full_genres, indices, k):
    neighbor_indices = indices[:, 1:k + 1]
    neighbor_genres = full_genres[neighbor_indices]
    matches = (neighbor_genres == sample_genres[:, None])

    return np.mean(matches)


def run_tuning(df, X, config):

    df_sample, X_sample = sample_data(df, X, sample_size=5000)
    sample_genres = df_sample["track_genre"].to_numpy()
    full_genres = df["track_genre"].to_numpy()

    grid = {
        "n_neighbors": [5, 10, 15, 20],
        "metric": ["cosine", "euclidean", "manhattan"]
    }

    best_score = -1.0
    best_params = None
    best_model = None
    results = []

    for metric in grid["metric"]:
        print(f"Evaluating metric: {metric}...")

        max_k = max(grid["n_neighbors"])
        model = NearestNeighbors(n_neighbors=max_k, metric=metric, algorithm='auto', n_jobs=-1)
        model.fit(X)

        distances, all_indices = model.kneighbors(X_sample)

        for n in grid["n_neighbors"]:
            score = fast_genre_consistency(sample_genres, full_genres, all_indices, n)

            results.append({
                "score": score,
                "params": {"n_neighbors": n, "metric": metric, "algorithm": "auto"}
            })

            if score > best_score:
                best_score = score
                best_params = results[-1]["params"]
                best_model = NearestNeighbors(**best_params).fit(X)

    save_path = Path(config["artifacts"]["tuned_model_path"])
    save_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, save_path)

    print(f"\nTurning finished. Best Score: {best_score:.4f}")
    print(f"Best Params: {best_params}")

    return best_model, best_params