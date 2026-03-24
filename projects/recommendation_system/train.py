import yaml

from baseline import run_baseline
from evaluate import run_evaluation
from feature_importance import run_feature_importance
from preprocessing import run_preprocessing
from tuning import run_tuning


def load_config(path: str):

    with open(path) as f:
        return yaml.safe_load(f)

def main():
    config = load_config("config.yaml")

    print("Preprocessing...")
    df, X = run_preprocessing(config)

    print("Baseline...")
    model = run_baseline(X, config)

    print("Evaluation...")
    run_evaluation(df, X, model, config)

    print("Tuning...")
    run_tuning(df, X, config)

    print("Feature importances...")
    _ = run_feature_importance(df, X, config)

    print("Done")


if __name__ == "__main__":
    main()