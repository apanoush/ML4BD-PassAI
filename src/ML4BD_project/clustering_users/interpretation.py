"""
plots distributions of user representation features per cluster
"""
import polars as pl
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from ..config import Config
from ..data.load_and_save import load_user_clusters, load_unified_features
from ..feature_engineering import select_best_features
from ..target_variables import get_average_relative_math_points, get_average_relation_structure_coherance

def _keep_n_features_using_clustering(df: pl.DataFrame, nb_features: int, config: Config, reduce_dimension = True) -> tuple[pl.DataFrame, list]:

    math_points = get_average_relative_math_points(config).collect()
    essay_coherance = get_average_relation_structure_coherance(config).collect()

    df = df.join(math_points, on="user_id", how="inner")

    target_var_col_name = math_points.columns[-1]

    math_points2 = df.select(target_var_col_name).to_series()

    df = df.drop(target_var_col_name)

    if reduce_dimension:
        features = select_best_features(df.drop("user_id").lazy(), nb_features, "euclidean", math_points2.to_list())

        df = df.select(["user_id"] + features)

    else:
        features = [col for col in df.columns if col not in ["user_id"]]

    df = df.join(math_points, how="inner", on="user_id")
    df = df.join(essay_coherance, how="inner", on="user_id")

    return df, features


def get_latex_table(savepath: str, nb_features: int, config: Config):

    df = load_unified_features(config)
    df, features = _keep_n_features_using_clustering(df, nb_features, config, reduce_dimension=True)
    clusters_df = load_user_clusters(config).select(["user_id", "label"])
    df = df.join(clusters_df, on="user_id", how="left")

    clusters = clusters_df["label"].unique().to_list()

    df = df.rename({"label": "Cluster", "average_essay_structure_coherence_relative": "avg_essay_point", "average_math_point": "avg_math_point"})

    df = df.with_columns(session_span_days=pl.col("session_duration") / 86400)
    df = df.drop(["session_duration", "user_id"])

    table = _cluster_summary_table(df, "Cluster", "Summary Statistics for each Student Cluster")

    with open(savepath, "w") as f:
        f.write(table)


def _cluster_summary_table(
    df: pl.DataFrame,
    label_col: str = "label",
    caption: str = ""
) -> str:


    # reparse numbers
    df = df.with_columns([
        pl.when(pl.col(col) % 1 == 0)
          .then(pl.col(col).cast(pl.Int64))
          .otherwise(pl.col(col))
          .alias(col)
        for col in df.columns
    ])

    long_df = df.unpivot(
        index=label_col,
        variable_name="Variable",
        value_name="Value",
    )

    summary = (
        long_df
        .group_by(["Variable", label_col])
        .agg([
            #pl.mean("Value").alias("Mean"),
            pl.median("Value").alias("Median"),
            (
                pl.col("Value").quantile(0.75)
                - pl.col("Value").quantile(0.25)
            ).alias("IQR"),
            #pl.std("Value").alias("S.D"),
        ])
    )

    variable_name = "Feature"
    summary = summary.rename({"Variable": variable_name})


    pdf = (
        summary
        .to_pandas()
        .set_index([variable_name, label_col])
    )


    pdf = pdf.unstack(label_col)

    pdf = pdf.swaplevel(0, 1, axis=1)#.sort_index(axis=1)
    pdf = pdf.sort_index(axis=1, level=[0, 1], ascending=[True, False])

    return pdf.to_latex(
        #float_format="%.2f",
        float_format=lambda x: f"{int(x)}" if x.is_integer() else f"{x:.2f}",
        multicolumn=True,
        multirow=True,
        escape=True,
        caption=caption,
        label="tab:cluster_results",
        position="ht"
    )

def plot_feature_distribution_per_cluster(savepath: str, nb_features: int, config: Config):

    df = load_unified_features(config)
    df, features = _keep_n_features_using_clustering(df, nb_features, config)
    clusters_df = load_user_clusters(config).select(["user_id", "label"])
    df = df.join(clusters_df, on="user_id", how="left")

    clusters = clusters_df["label"].unique().to_list()
    plt.figure(figsize=(12, 8), layout="constrained")
    n_clusters = len(clusters)

    legend_handles = []

    # Plot violin plots for each feature
    for i, feature in enumerate(features):
        data_points = []
        for c in clusters:
            # Filter data for this cluster and get the feature values
            cluster_data = df.filter(pl.col("label") == c)[feature].drop_nulls().to_list()
            data_points.append(cluster_data)
        
        # Calculate positions with offset
        positions = np.arange(1, n_clusters + 1) - 0.1 * i
        
        # Create violin plot
        violin_parts = plt.violinplot(data_points, positions=positions, widths=0.3, 
                                      showextrema=True, showmedians=True)
        
        # Color the violin plots differently for each feature
        color = f'C{i}'  # Use matplotlib color cycle
        for pc in violin_parts['bodies']:
            pc.set_facecolor(color)
            pc.set_alpha(0.7)
        
        legend_handles.append(Patch(facecolor=color, label=feature))
    
    # Customize plot
    plt.xticks(range(1, n_clusters + 1), clusters)
    plt.xlabel("Cluster")
    plt.ylabel("Feature Values")
    plt.title("Feature Distributions per Cluster")
    plt.legend(handles=legend_handles, loc='best')
    plt.grid(True, alpha=0.3)

    plt.savefig(savepath)
    plt.show()


def plot_feature_distribution_per_cluster_grid(savepath: str, nb_features: int, config: Config,
                                                        n_cols: int = 2):
    """Alternative version with grid layout (2-columns by default)"""
    
    # Load and prepare data
    df = load_unified_features(config)
    df, features = _keep_n_features_using_clustering(df, nb_features, config)
    clusters_df = load_user_clusters(config).select(["user_id", "label"])

    df = df.join(clusters_df, on="user_id", how="left")
    
    # Get unique clusters
    clusters = sorted(df["label"].unique().to_list())
    n_clusters = len(clusters)
    n_features = len(features)
    
    # Calculate grid dimensions
    n_rows = (n_features + n_cols - 1) // n_cols
    
    # Create subplots in a grid
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 5 * n_rows), 
                              layout="constrained")
    
    # Flatten axes for easy iteration
    axes_flat = axes.flatten() if n_features > 1 else [axes]
    
    # Plot each feature in its own subplot
    for i, (ax, feature) in enumerate(zip(axes_flat, features)):
        data_points = []
        for c in clusters:
            # Filter data for this cluster and get the feature values
            cluster_data = df.filter(pl.col("label") == c)[feature].drop_nulls().to_list()
            data_points.append(cluster_data)
        
        # Create violin plot in the subplot
        violin_parts = ax.violinplot(data_points, positions=range(1, n_clusters + 1), 
                                      widths=0.6, showextrema=True, showmedians=True)
        
        # Color the violin plots
        color = f'C{i}'
        for pc in violin_parts['bodies']:
            pc.set_facecolor(color)
            pc.set_alpha(0.7)
        
        # Add mean as a point
        #means = [np.mean(d) if len(d) > 0 else np.nan for d in data_points]
        #ax.scatter(range(1, n_clusters + 1), means, color='red', zorder=3, 
        #           label='Mean', s=50, marker='D')
        
        # Customize subplot
        ax.set_xticks(range(1, n_clusters + 1))
        ax.set_xticklabels(clusters, rotation=0, ha='center')
        ax.set_xlabel("Cluster")
        ax.set_ylabel(feature)
        ax.set_title(f"{feature}")
        ax.grid(True, alpha=0.3)
        #ax.legend(loc='best')
    
    # Hide any unused subplots
    for i in range(len(features), len(axes_flat)):
        axes_flat[i].axis('off')
    
    # Add overall title
    fig.suptitle("Feature Distributions Across Clusters", fontsize=16, y=1.02)
    
    # Save and show
    plt.savefig(savepath, bbox_inches='tight', dpi=150)
    plt.show()
