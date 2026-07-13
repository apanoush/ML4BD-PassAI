import polars as pl
import numpy as np
from ..config import Config
from ..data.load_and_save import load_user_representations

def create_label2user_df(user_clusters: pl.DataFrame, user_embeddings: pl.DataFrame, config: Config):
    df = user_clusters.join(user_embeddings, how="left", on="user_id")
    df = df.group_by("label").agg(pl.all().implode(), pl.len().alias("cluster_size"))

    df.write_parquet(config.paths.results.cluster2users)

    return df


def summarize_clusters(labels):
    """
    Print basic cluster statistics.
    """
    unique, counts = np.unique(labels, return_counts=True)
    summary = dict(zip(unique, counts))

    print("Cluster distribution:")
    for k, v in summary.items():
        if k == -1:
            print(f"Noise (-1): {v} points")
        else:
            print(f"Cluster {k}: {v} points")

    return summary

def get_data(config: Config):
    df = load_user_representations(config)
    user_ids = df.get_column("user_id").to_list()
    X = df.drop("user_id").to_numpy()
    return X, user_ids
