import polars as pl, numpy as np, sys
from ML4BD_project.clustering_users.hdbscan import run_hdbscan
from ML4BD_project.clustering_users.utils import create_label2user_df, summarize_clusters, get_data
from ML4BD_project.data.load_and_save import save_user_clusters
from ML4BD_project.config import Config
from ML4BD_project.clustering_users.kmeans import run_kmeans

ALGORITHM = ["HDBSCAN" ,"KMeans"][1]

def main(ALGORITHM, config) -> None:

    #df.select("embedding").to_numpy() 
    _, user_ids = get_data(config)

    if ALGORITHM == "HDBSCAN":
        result = run_hdbscan(config, min_cluster_size=15, scale=True) #10
        labels = result["labels"]

    elif ALGORITHM == "KMeans":
        labels = run_kmeans(3, 8, config)

    else:
        print("Method not recognized, exiting")
        sys.exit(1)

    summarize_clusters(labels)
    clusters = save_user_clusters(user_ids, labels, config)

    #create_label2user_df(clusters, df, config)

if __name__ == "__main__":
    main(ALGORITHM, Config())
