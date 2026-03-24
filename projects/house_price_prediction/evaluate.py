import pandas as pd
import joblib

from common.config import load_config, build_paths
from projects.house_price_prediction.utils.metrics import regression_metrics
from projects.house_price_prediction.utils.utils import train_test_split_dataset


CONFIG_PATH_DATA = "projects/house_price_prediction/config.yaml"

def main():
    config = load_config(CONFIG_PATH_DATA)
    df_path, model_path = build_paths(config)

    df = pd.read_csv(df_path)

    X = df.drop(columns=["Price"])
    y = df["Price"]

    _, X_test, _, y_test = train_test_split_dataset(X, y)

    model = joblib.load(model_path)

    preds = model.predict(X_test)

    results = regression_metrics(y_test, preds)

    print("\nFinal Model Evaluation:")
    for metric, value in results.items():
        print(f"{metric}: {value:.3f}")


if __name__ == "__main__":
    main()