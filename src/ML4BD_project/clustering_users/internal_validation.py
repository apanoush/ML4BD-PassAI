# Internal validation functions
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.utils import resample
from ..config import Config
from ..data.load_and_save import load_user_clusters, load_user_representations
import numpy as np

def _get_data(config: Config):

    clusters = load_user_clusters(config).select(["user_id", "label"])
    repr = load_user_representations(config)
    df = clusters.join(repr, on="user_id", how="inner")

    labels = df.get_column("label").to_numpy()
    X = df.drop(["user_id", "label"]).to_numpy()

    return X, labels

# Davies-Bouldin index (lower = better)
def compute_davies_bouldin(config: Config):

    X, labels = _get_data(config)

    return davies_bouldin_score(X, labels)

# Silhouette score ( >0.3 = decent, >0.5 = good)
def compute_silhouette(config: Config):

    X, labels = _get_data(config)

    return silhouette_score(X, labels)

# Cluster stability via bootstrap
def cluster_stability(X, cluster_func, n_bootstrap=100):
    """
    cluster_func: function that takes X and returns labels
    Returns: mean Adjusted Rand Index across bootstrap samples
    """
    from sklearn.metrics import adjusted_rand_score
    
    n_samples = len(X)
    stability_scores = []
    original_labels = cluster_func(X)
    
    for _ in range(n_bootstrap):
        idx = resample(range(n_samples), n_samples=n_samples, replace=True)
        bootstrap_labels = cluster_func(X[idx])
        stability_scores.append(adjusted_rand_score(original_labels[idx], bootstrap_labels))
    
    return np.mean(stability_scores)
