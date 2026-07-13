import preprocess_datasets, create_unified_features, create_user_representations, cluster_user_representations, validate_clusters, visualize_clusters
from ML4BD_project.config import Config

def main() -> None:

    config = Config()
    
    print(f"Preprocessing datasets...")
    preprocess_datasets.main(config)

    print(f"Creating the unified feature dataset...")
    create_unified_features.main(config)

    METHOD = config.parameters.UserRepresentationsMethod
    CLUSTER_NUMBER = config.parameters.UserRepresentationsClusterNumber
    UMAP_OUT_DIM = config.parameters.UserRepresentationsUmapOutDim

    print(f"Computing the user numerical representations...")
    print(f"Parameters: {METHOD}, {CLUSTER_NUMBER}, {UMAP_OUT_DIM}")
    create_user_representations.main(METHOD, CLUSTER_NUMBER, UMAP_OUT_DIM, config)

    ALGORITHM = config.parameters.ClusterUserRepresentationsAlgorithm

    print(f"Clustering these representations...")
    print(f"Parameters: {ALGORITHM}")
    cluster_user_representations.main(ALGORITHM, config)

    print(f"Validating these clusters...")
    validate_clusters.main(config)

    print(f"Visualizing the clusters...")
    visualize_clusters.main(config)

if __name__ == "__main__":
    main()
