from ML4BD_project.config import Config
from ML4BD_project.predictions.modeling_per_cluster import train_test_models as func_per_cluster
from ML4BD_project.predictions.modeling_with_cluster_as_feature import train_test_models as func_cluster_feature

MODE = ["per_cluster", "cluster_as_feature"][1]

def main(config: Config, MODE) -> None:

    print(f"Using mode: {MODE}")

    match MODE:
        case "per_cluster":
            func = func_per_cluster
        case "cluster_as_feature":
            func = func_cluster_feature

    print("Linear:")
    func(config, model="linear")
    print("Mean:")
    func(config, model="mean")
    print("rf:")
    func(config, model="rf")
    print("xgb:")
    func(config, model="xgb")
    

if __name__ == "__main__":
    main(Config(), MODE)
