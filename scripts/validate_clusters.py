
from ML4BD_project.config import Config
from ML4BD_project.clustering_users import (
    internal_validation, external_validation
)
#from ML4BD_project.target_variables import get_average_relative_math_points, get_average_relation_structure_coherance

def main(config) -> None:

    #target1 = get_average_relative_math_points(config)
    #target2 = get_average_relation_structure_coherance(config)

    res1 = internal_validation.compute_davies_bouldin(config)
    print(f"Davies bouldin: {res1}")

    res2 = internal_validation.compute_silhouette(config)
    print(f"Silhouette score: {res2}")

    res3 = external_validation.compute_anova("math", config)
    print(f"Math ANOVA p-value: {res3[1]}")
    res4 = external_validation.compute_anova("essay", config)
    print(f"Essay ANOVA p-value: {res4[1]}")

if __name__ == "__main__":
    main(Config())
