from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from evaluate import sample_data
from tuning import fast_genre_consistency


def load_model(path):
    return joblib.load(path)


def permutation_feature_importance(df, X, model, feature_cols):
    df_sample, X_sample = sample_data(df, X, sample_size=5000)
    if hasattr(X_sample, "toarray"):
        X_sample = X_sample.toarray()

    sample_genres = df_sample["track_genre"].to_numpy()
    full_genres = df["track_genre"].to_numpy()

    distances, indices = model.kneighbors(X_sample)
    baseline_score = fast_genre_consistency(sample_genres, full_genres, indices, model.n_neighbors)

    importance_scores = {}

    for i, feature in enumerate(feature_cols):
        X_permuted = X_sample.copy()

        np.random.shuffle(X_permuted[:, i])

        _, perm_indices = model.kneighbors(X_permuted)
        perm_score = fast_genre_consistency(sample_genres, full_genres, perm_indices, model.n_neighbors)

        importance_scores[feature] = baseline_score - perm_score
        print(f"Feature: {feature} | Importance: {importance_scores[feature]:.4f}")

    return importance_scores


def plot_feature_importance(scores, save_path):
    features = list(scores.keys())
    values = list(scores.values())

    sorted_idx = np.argsort(values)

    plt.figure(figsize=(10, 7))
    plt.barh(np.array(features)[sorted_idx], np.array(values)[sorted_idx])

    plt.xlabel("Importance")
    plt.ylabel("Features")
    plt.title("Permutation Feature Importance")

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def save_scores(scores, save_path):
    pd.DataFrame({
        "feature": list(scores.keys()),
        "importance": list(scores.values())
    }).sort_values("importance", ascending=False).to_csv(save_path, index=False)


def run_feature_importance(df, X, config):
    model = load_model(config["artifacts"]["tuned_model_path"])
    feature_cols = config["columns"]["feature_cols"]

    if hasattr(X, "toarray"):
        X = X.toarray()

    scores = permutation_feature_importance(df, X, model, feature_cols)

    plot_feature_importance(
        scores,
        config["reports"]["feature_importance_path"]
    )

    save_scores(
        scores,
        config["reports"]["feature_importance_csv"]
    )

    print("Feature importance completed")

    return scores