from ML4BD_project.config import Config
from ML4BD_project.clustering_users.cluster_evaluation import plot_target_variable_distribution_per_cluster, scatter_plot_per_cluster
from ML4BD_project.target_variables import get_average_relative_math_points, get_average_relation_structure_coherance

def main(config) -> None:

    scatter_plot_per_cluster("results/user_clusters/scatter_plot_per_cluster.pdf", config)
    target1 = get_average_relative_math_points(config)
    target2 = get_average_relation_structure_coherance(config)

    plot_target_variable_distribution_per_cluster(savepath="results/user_clusters/target_distribution_per_cluster.pdf", target_variable1=target1, target_variable2=target2, config=config)


if __name__ == "__main__":
    main(Config())
