from ..config import Config
from ..data.load_and_save import load_unified_features, load_user_clusters
from ..target_variables import get_average_relative_math_points

def get_data(config: Config):

    df = load_unified_features(config)
    clusters_df = load_user_clusters(config).select(["user_id", "label"])
    df = df.join(clusters_df, on="user_id", how="left")

    df = df.sort("user_id")

    math_points = get_average_relative_math_points(config).collect()

    df = df.join(math_points, on="user_id", how="inner")

    target_var_col_name = math_points.columns[-1]

    y_all = df.get_column(target_var_col_name).to_numpy() #math_points
    all_clusters = df.get_column("label").to_numpy()
    X_all = df.drop(["user_id", target_var_col_name, "label"]).to_numpy()

    return X_all, all_clusters, y_all
