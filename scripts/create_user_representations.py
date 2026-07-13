
import polars as pl, sys
from ML4BD_project.config import Config
from ML4BD_project.dimentionality_reduction import UMAP
from ML4BD_project.target_variables import get_average_relative_math_points
from ML4BD_project.feature_engineering import select_best_features
from ML4BD_project.data.load_and_save import save_user_representations, load_unified_features

METHOD = ["UMAP", "clustering", "full"][0]
CLUSTER_NUMBER = 10#4
UMAP_OUT_DIM = 10#4

def main(METHOD, CLUSTER_NUM_DIM, UMAP_OUT_DIM, config) -> None:

    df = load_unified_features(config)
    
    # expects unfied features to be computed

    math_points = get_average_relative_math_points(config).collect()

    df = df.join(math_points, on="user_id", how="inner")

    target_var_col_name = math_points.columns[-1]

    math_points = df.select(target_var_col_name).to_series()

    user_ids = df.select("user_id").to_series()

    if METHOD == "clustering":

        features = select_best_features(df.drop(["user_id", target_var_col_name]).lazy(), CLUSTER_NUM_DIM, "euclidean", math_points.to_list())
        res = df.select(["user_id"] + features)

    elif METHOD == "UMAP":

        data = df.drop("user_id").to_numpy()
        res = UMAP.perform_umap(data, UMAP_OUT_DIM)
        UMAP.plot(res, f"results/{METHOD}_test.pdf", math_points)

        res = pl.DataFrame(res, schema=[f"embed_{i}" for i in range(res.shape[1])]).with_columns(user_ids.alias("user_id"))

    elif METHOD == "full":
        res = df

    else:
        print(f"Method not recognized, exiting")
        sys.exit(1)

    #np.save(conf.paths.results.user_latent_representation, umap_embed)

    save_user_representations(res, config)

if __name__ == "__main__":
    main(METHOD, CLUSTER_NUMBER, UMAP_OUT_DIM, Config())
