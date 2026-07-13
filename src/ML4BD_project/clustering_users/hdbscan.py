"""
Simple HDBSCAN clustering utilities
"""

import numpy as np
import polars as pl
from sklearn.preprocessing import StandardScaler
import hdbscan
from ..config import Config
from .utils import get_data


def preprocess_data(X, scale=True):

    if scale:
        scaler = StandardScaler()
        X = scaler.fit_transform(X)

    return X


def run_hdbscan(
    config: Config,
    min_cluster_size=5,
    min_samples=None,
    metric="euclidean",
    scale=True
):
    X = get_data(config)[0]
    X_proc = preprocess_data(X, scale=scale)

    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric=metric
    )

    labels = clusterer.fit_predict(X_proc)

    return {
        "labels": labels,
        "probabilities": clusterer.probabilities_,
        "model": clusterer
    }




def add_cluster_labels(df, labels, column_name="cluster"):
    """
    Attach cluster labels to a DataFrame.
    """
    df = df.copy()
    df[column_name] = labels
    return df
