from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_preprocessor(feature_cols):
    numeric_transformer = Pipeline(steps=[
        ("scaler", StandardScaler())
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, feature_cols),
        ]
    )

    return preprocessor


def fit_preprocessor(df: pd.DataFrame, feature_cols):
    preprocessor = build_preprocessor(feature_cols)
    X = preprocessor.fit_transform(df)
    return preprocessor, X


def save_preprocessor(preprocessor, save_path):
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, save_path)


def run_preprocessing(config):
    df = pd.read_parquet(config["data"]["df_path"])

    feature_cols = config["columns"]["feature_cols"]

    preprocessor = build_preprocessor(feature_cols)
    X = preprocessor.fit_transform(df)

    save_preprocessor(preprocessor, config["artifacts"]["preprocessor_path"])

    return df, X

