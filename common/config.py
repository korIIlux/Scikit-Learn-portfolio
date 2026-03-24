import os
import yaml


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def load_config(path: str):
    absolute_path = os.path.join(BASE_DIR, path)

    with open(absolute_path) as f:
        return yaml.safe_load(f)

def build_paths(config):
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, ".."))

    df_path = os.path.join(PROJECT_ROOT, config["data"]["df_path"])
    model_path = os.path.join(PROJECT_ROOT, config["artifacts"]["model_path"])

    return df_path, model_path