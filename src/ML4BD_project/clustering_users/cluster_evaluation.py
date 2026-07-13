from ..config import Config
from ..data.load_and_save import load_user_representations, load_user_clusters
from ..dimentionality_reduction.UMAP import perform_umap
import numpy as np
import matplotlib.pyplot as plt
import polars as pl

def plot_target_variable_distribution_per_cluster(savepath: str, target_variable1: pl.LazyFrame, target_variable2: pl.LazyFrame, config: Config):

    df = load_user_clusters(config)

    tvar1_name = target_variable1.collect_schema().names()[1] #columns[1]
    tvar2_name = target_variable2.collect_schema().names()[1] #columns[1]

    df = df.join(target_variable1.collect(), on="user_id", how="inner")
    df = df.join(target_variable2.collect(), on="user_id", how="inner")

    clusters = df["label"].unique().to_list()

    data1 = [
        df.filter(pl.col("label") == c)[tvar1_name].to_list()
        for c in clusters
    ]
    data2 = [
        df.filter(pl.col("label") == c)[tvar2_name].to_list()
        for c in clusters
    ]

    n_clusters = len(clusters)
    positions_A = np.arange(1, n_clusters+1) - 0.2
    positions_B = np.arange(1, n_clusters+1) + 0.2

    q = [(0.25, 0.5, 0.75)] * len(data1)

    plt.figure(figsize=(12, 8), layout="constrained")
    plt.violinplot(data1, positions=positions_A, widths=0.3, showextrema=True, showmedians=True) #quantiles=q)
    plt.violinplot(data2, positions=positions_B, widths=0.3, showextrema=True, showmedians=True) #quantiles=q)
    #plt.boxplot(data1, positions=positions_A, widths=0.3)
    #plt.boxplot(data2, positions=positions_B, widths=0.3)
    plt.xticks(range(1, len(clusters)+1), clusters)
    plt.xlabel("Cluster")
    plt.ylabel("Target")
    plt.title("Target distribution per cluster")

    from matplotlib.patches import Patch

    legend_handles = [
        Patch(facecolor="tab:blue", label=tvar1_name),
        Patch(facecolor="tab:orange", label=tvar2_name)
    ]

    plt.legend(handles=legend_handles)

    plt.savefig(savepath)
    plt.show()

def prepare_data_for_2d_plot(config: Config):

    repr = load_user_representations(config)
    #dim = repr.schema["embedding"].width
    dim = repr.shape[1] - 1
     
    # if embeddings not 2d, we have to reduce them to 2d using UMAP
    if dim != 2:
        data = repr.drop("user_id").to_numpy()
        X_2d = perform_umap(data, 2)

        repr = repr.with_columns(
            pl.Series("embedding", X_2d.tolist())
            .cast(pl.Array(pl.Float64, 2)))

    clusters = load_user_clusters(config)

    res = clusters.join(repr, on="user_id", how="right")

    return res

def scatter_plot_per_cluster(savepath: str, config: Config):

    df = prepare_data_for_2d_plot(config)

    df = df.with_columns(
        x=pl.col("embedding").arr.get(0),
        y=pl.col("embedding").arr.get(1)
    )

    plt.figure(figsize=(6, 3), layout="constrained")

    for label, subdf in df.group_by("label"):
        plt.scatter(
            subdf.get_column("x"), 
            subdf.get_column("y"), 
            s=10, 
            alpha=0.6, 
            label=label[0]
        )

    plt.axis('equal')

    #plt.title('UMAP Projection of User Behavior Features', fontsize=15)
    plt.xlabel('UMAP 1')
    plt.ylabel('UMAP 2')

    plt.grid(True, linestyle='--', alpha=0.5)

    plt.legend(title="Cluster")

    plt.savefig(savepath)
    plt.show()

