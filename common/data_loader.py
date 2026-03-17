import shutil
from pathlib import Path

import kagglehub
import pandas as pd


def download_dataset(dataset_name: str, source_path: str, target_path: str):
    path = kagglehub.dataset_download(dataset_name)

    source = Path(path) / source_path
    target = Path(target_path)

    target.parent.mkdir(parents=True, exist_ok=True)

    shutil.copy(source, target)
    print(f"Saved to: {target}")

    return target


def load_data(path: str):
    return pd.read_csv(path)