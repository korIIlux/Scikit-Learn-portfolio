import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from common.config import load_config, build_paths
from projects.fraud_detection.preprocess import build_tree_preprocessor

CONFIG_PATH_DATA = "projects/fraud_detection/config.yaml"

def main():
    config = load_config(CONFIG_PATH_DATA)
    df_path, model_path = build_paths(config)
    df = pd.read_parquet(df_path)

    X = df.drop(columns="isFraud")
    y = df["isFraud"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config["split"]["test_size"],
        stratify=y,
        random_state=config["model"]["random_state"],
    )

    preprocessor = build_tree_preprocessor()

    model = RandomForestClassifier(
        n_estimators=config["model"]["n_estimators"],
        max_depth=config["model"]["max_depth"],
        class_weight="balanced",
        random_state=config["model"]["random_state"],
        n_jobs=-1,
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=config["model"]["random_state"],
    )

    scoring = ["precision", "recall", "f1", "roc_auc"]

    cv_results = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
    )

    for metric in scoring:
        print(metric, cv_results[f"test_{metric}"].mean())

    pipeline.fit(X_train, y_train)

    joblib.dump(pipeline, model_path)
    joblib.dump((X_test, y_test), config["artifacts"]["test_data_path"])

    print("\nPipeline saved")


if __name__ == "__main__":
    main()