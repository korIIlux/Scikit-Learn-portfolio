import os
import yaml


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_config(path: str):
    absolute_path = os.path.join(BASE_DIR, path)

    with open(absolute_path) as f:
        return yaml.safe_load(f)