import joblib
import pandas as pd
import yaml


def load_config(path: str):

    with open(path) as f:
        return yaml.safe_load(f)


class MusicRecommender:
    def __init__(self, config):
        self.config = config
        self.df = pd.read_parquet(config["data"]["df_path"])
        self.model = joblib.load(config["artifacts"]["tuned_model_path"])
        self.preprocessor = joblib.load(config["artifacts"]["preprocessor_path"])

        self.feature_cols = config["columns"]["feature_cols"]
        self.X = self._prepare_all_features()

    def _prepare_all_features(self):
        X = self.preprocessor.transform(self.df[self.feature_cols])
        return X.toarray() if hasattr(X, "toarray") else X

    def find_track_indices(self, track_name):
        matches = self.df[self.df["track_name"].str.lower() == track_name.lower()]
        if matches.empty:
            return None
        return matches.index.tolist()

    def recommend(self, track_name, top_k=10, filter_same_artist=True):
        indices = self.find_track_indices(track_name)
        if not indices:
            return f"Track '{track_name}' not found."

        query_idx = indices[0]
        query_vector = self.X[query_idx].reshape(1, -1)
        query_artist = self.df.iloc[query_idx]["artists"]

        search_k = top_k * 3 if filter_same_artist else top_k + 1
        distances, neighbor_indices = self.model.kneighbors(query_vector, n_neighbors=search_k)

        recommendations = []
        seen_artists = {query_artist} if filter_same_artist else set()

        for dist, idx in zip(distances[0], neighbor_indices[0]):
            if idx == query_idx:
                continue

            row = self.df.iloc[idx]
            artist = row["artists"]

            if filter_same_artist and artist in seen_artists:
                continue

            recommendations.append({
                "track_name": row["track_name"],
                "artist": artist,
                "album": row["album_name"],
                "genre": row["track_genre"],
                "score": round(dist, 4)
            })

            seen_artists.add(artist)
            if len(recommendations) == top_k:
                break

        return pd.DataFrame(recommendations)


def run_cli():
    config = load_config("config.yaml")

    recommender = MusicRecommender(config)

    print("\nSpotify Recommendation System")
    print("-" * 40)

    track_name = input("Enter track name: ").strip()

    result = recommender.recommend(track_name)

    print("\nRecommendations:")
    print("-" * 40)

    if isinstance(result, pd.DataFrame):
        if not result.empty:
            print(result.to_string(index=False))
        else:
            print("No recommendations found.")
    else:
        print(result)


if __name__ == "__main__":
    run_cli()