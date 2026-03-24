from pathlib import Path

import numpy as np
import yaml


def sample_data(df, X, sample_size=5000, random_state=42):
    np.random.seed(random_state)

    n_rows = X.shape[0]
    actual_sample_size = min(sample_size, n_rows)

    sample_idx = np.random.choice(n_rows, actual_sample_size, replace=False)

    X_sample = X[sample_idx]
    df_sample = df.iloc[sample_idx].reset_index(drop=True)

    return df_sample, X_sample


def genre_consistency_score(sample_genres, full_genres, model, X_sample, k=10):
    distances, indices = model.kneighbors(X_sample)

    scores = []
    for i, neighbors in enumerate(indices):
        target_genre = sample_genres[i]
        neighbor_genres = full_genres[neighbors[1: k + 1]]

        score = np.mean(neighbor_genres == target_genre)
        scores.append(score)

    return np.mean(scores)


def diversity_score(model, X, k=10):
    distances, indices = model.kneighbors(X)

    diversity_scores = []

    for i, neighbors in enumerate(indices):
        neighbor_distances = distances[i][1:k+1]

        diversity = np.mean(neighbor_distances)

        diversity_scores.append(diversity)

    return np.mean(diversity_scores)


def evaluate_model(df, X, model):
    df_sample, X_sample = sample_data(df, X)

    sample_genres = df_sample["track_genre"].values
    full_genres = df["track_genre"].to_numpy()

    genre_score = genre_consistency_score(sample_genres, full_genres, model, X_sample)
    diversity = diversity_score(model, X_sample)

    metrics = {
        "genre_consistency": round(float(genre_score), 4),
        "diversity": round(float(diversity), 4),
        "evaluation_sample_size": int(X_sample.shape[0])
    }

    return metrics


def save_metrics(metrics, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w") as f:
        yaml.dump(metrics, f)


def run_evaluation(df, X, model, config):
    metrics = evaluate_model(df, X, model)
    save_metrics(metrics, config["artifacts"]["metrics_path"])

    print("Evaluation completed:")
    print(metrics)

    return metrics