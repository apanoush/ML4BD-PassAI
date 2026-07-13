from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from ..config import Config
from .utils import get_data

def run_kmeans(min_nb_cluster, max_nb_cluster, config: Config):

    X, user_ids = get_data(config)

    scaler = StandardScaler()
    feat_scaled = scaler.fit_transform(X)

    # Sweep k
    sil_rows = []
    best_k, best_sil, best_labels = 2, -1.0, None
    for k in range(min_nb_cluster, min(max_nb_cluster, len(user_ids))):
        km = KMeans(n_clusters=k, random_state=42, n_init=20)
        labs = km.fit_predict(feat_scaled)
        sil = float(silhouette_score(feat_scaled, labs))
        sil_rows.append({"k": k, "silhouette": round(sil, 4)})
        if sil > best_sil:
            best_k, best_sil, best_labels = k, sil, labs.copy()

    print(f"Number of clusters: {best_k}")
    print(f"Silhouette score: {best_sil}")

    return best_labels
