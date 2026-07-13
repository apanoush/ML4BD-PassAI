from ML4BD_project.config import Config
from ML4BD_project.clustering_users.interpretation import plot_feature_distribution_per_cluster, plot_feature_distribution_per_cluster_grid, get_latex_table

SAVEPATH = "results/user_clusters/feature_distribution_per_cluster.pdf"
LATEX_TABLE = "results/user_clusters/feature_distribution_per_cluster.tex"
NB_FEATURES = 10

def main(config: Config, output_latex: bool = True) -> None:

    plot_feature_distribution_per_cluster_grid(SAVEPATH, NB_FEATURES, config)
    if output_latex:
        get_latex_table(LATEX_TABLE, 10, config)


if __name__ == "__main__":
    main(Config())
