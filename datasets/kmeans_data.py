import numpy as np
import pandas as pd

def generate_dataset(n_samples=10000, n_features=2,
                     n_clusters=3, seed=42):

    rng = np.random.default_rng(seed)

    centers = rng.uniform(
        low=0, high=100,
        size=(n_clusters, n_features)
    )

    cluster_ids = rng.integers(
        0, n_clusters, size=n_samples
    )

    data = rng.normal(
        loc=centers[cluster_ids],
        scale=2.0
    )

    return data

def load_dataset(file_path):
    df = pd.read_csv(file_path)

    data = df.to_numpy(dtype=float)

    if data.size == 0:
        raise ValueError("Dataset is empty")

    if not np.isfinite(data).all():
        raise ValueError("Dataset contains invalid values")

    return data