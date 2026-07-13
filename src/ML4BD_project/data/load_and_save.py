import numpy as np
import polars as pl, os
from ..config import Config


def save_unified_features(df: pl.DataFrame, config: Config):
    savepath = config.paths.results.unified_features
    return df.write_csv(savepath)

def load_unified_features(config: Config):
    savepath = config.paths.results.unified_features
    assert os.path.isfile(savepath), f"Users handcrafted features can't be found at: {savepath}.\nMake sure to compute them beforehand."
    return pl.read_csv(savepath)

def save_user_representations(df: pl.DataFrame, config: Config):

    #dim = arr.shape[1]
    #df = pl.DataFrame({"user_id": user_ids, "embedding": arr.tolist()})\
    #.with_columns(pl.col("embedding").cast(pl.Array(pl.Float64, dim)))
    df.write_parquet(config.paths.results.user_latent_representation)

def load_user_representations(config: Config):
    return pl.read_parquet(config.paths.results.user_latent_representation)

def save_user_clusters(user_ids, labels: dict, config: Config):
    df = pl.DataFrame({"user_id": user_ids, "label": labels})
    df.write_parquet(config.paths.results.user_clusters)
    return df

def load_user_clusters(config: Config):
    return pl.read_parquet(config.paths.results.user_clusters)

def load_cluster2users(config: Config):
    return pl.read_parquet(config.paths.results.cluster2users)


