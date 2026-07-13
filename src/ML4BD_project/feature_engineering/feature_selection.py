import polars as pl
import numpy as np
from .feature_clustering import hierarchical_feature_clustering

def select_most_correlated_feature_per_cluster(
    label2features: dict,
    target_variable: list,
    lf: pl.LazyFrame
) -> list[str]:

    selected_features = []
    for label, features in label2features.items():

        max_correlation = 0
        selected_feature = None
        for feature in features:
            feature_values = lf.select(feature).collect().fill_null(0).get_column(feature).to_list()
            correlation = np.abs(np.corrcoef(feature_values, target_variable))[0, 1]
            if correlation > max_correlation:
                max_correlation = correlation
                selected_feature = feature

        selected_features.append(selected_feature)

    return selected_features

def select_best_features(lf: pl.LazyFrame, n_clusters: int, metric: str, target_variable: list):

    clusters = hierarchical_feature_clustering(lf, n_clusters=n_clusters, metric=metric, show_dendogram=False)
    res =  select_most_correlated_feature_per_cluster(clusters, target_variable=target_variable, lf=lf)
    print("Selected features:")
    print(res)
    return res





