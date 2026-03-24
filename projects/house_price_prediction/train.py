import pandas as pd

from common.config import load_config, build_paths
from projects.house_price_prediction.train_modules.baseline import train_baseline_models
from projects.house_price_prediction.train_modules.cross_validation import process_cross_validation
from projects.house_price_prediction.train_modules.preprocessing import get_linear_preprocessor, get_tree_preprocessor
from projects.house_price_prediction.train_modules.tuning import tune_hyperparams
from projects.house_price_prediction.utils.utils import train_test_split_dataset


CONFIG_PATH_DATA = "projects/house_price_prediction/config.yaml"

def main():
    config = load_config(CONFIG_PATH_DATA)
    df_path, model_path = build_paths(config)

    df = pd.read_csv(df_path)

    X = df.drop(columns=["Price"])
    y = df["Price"]

    X_train, X_test, y_train, y_test = train_test_split_dataset(X, y)

    print("Step 1: Preprocessing...")
    linear_preprocessor = get_linear_preprocessor()
    tree_preprocessor = get_tree_preprocessor()
    print("Step 1 done.")

    print("Step 2: Baseline models...")
    train_baseline_models(X_train, X_test, y_train, y_test, linear_preprocessor, tree_preprocessor, config)
    print("Step 2 done.")

    print("Step 3: Cross-validation...")
    process_cross_validation(X, y, tree_preprocessor, config)
    print("Step 3 done.")

    print("Step 4: Hyperparameter tuning...")
    tune_hyperparams(X_train, y_train, tree_preprocessor, config)
    print("Step 4 done.")

    print("Training done")

if __name__ == "__main__":
    main()