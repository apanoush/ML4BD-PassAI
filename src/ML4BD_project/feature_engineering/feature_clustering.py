import polars as pl
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

def hierarchical_feature_clustering(lf: pl.LazyFrame, n_clusters: int, metric: str = "euclidean", show_dendogram: bool = False):

    df = lf.collect()
    X = df.to_numpy()

    # transpose -> now cols are "samples"
    X_cols = StandardScaler().fit_transform(X.T)

    Z = linkage(X_cols, method="ward", metric=metric)

    if show_dendogram:
        dendrogram(Z, labels=df.columns)
        plt.show()

    labels = fcluster(Z, t=n_clusters, criterion="maxclust")

    from collections import defaultdict

    d = dict(zip(df.columns, labels))
    reversed_d = defaultdict(list)
    for k, v in d.items():
        reversed_d[v].append(k)

    return reversed_d
