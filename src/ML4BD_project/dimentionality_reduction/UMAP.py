import polars as pl
import umap
import matplotlib.pyplot as plt
#import seaborn as sns
from sklearn.preprocessing import StandardScaler
import numpy as np

def perform_umap(X: np.ndarray, out_dim:int = 2) -> np.ndarray:

    # 2. Scale the data (CRITICAL for UMAP)
    # UMAP is distance-based; features with larger scales will dominate otherwise.
    scaled_data = StandardScaler().fit_transform(X)

    # 3. Perform UMAP
    # n_neighbors: controls local vs global structure (5-50)
    # min_dist: controls how tightly points are packed (0.001-0.5)
    reducer = umap.UMAP(
        n_neighbors=15,
        min_dist=0.1,
        n_components=out_dim,
        random_state=42
    )
    embedding = reducer.fit_transform(scaled_data)
    return np.array(embedding)

def plot(embedding, savepath: str, target_variables):
    # 4. Plotting
    plt.figure(figsize=(12, 8), layout="constrained")

    # If you have a specific column to color by (e.g., 'total_clicks'), use it here
    # Otherwise, we just plot all points in one color
    plt.scatter(
        embedding[:, 0], 
        embedding[:, 1], 
        s=10, 
        alpha=0.6, 
        cmap='viridis',
        c = target_variables
    )

    plt.title('UMAP Projection of User Behavior Features', fontsize=15)
    plt.xlabel('UMAP 1')
    plt.ylabel('UMAP 2')
    plt.grid(True, linestyle='--', alpha=0.5)

    plt.colorbar()

    # Save the plot
    plt.savefig(savepath)
    plt.show()

    print("UMAP reduction complete. Plot saved as 'umap_projection.png'.")
