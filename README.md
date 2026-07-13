# ML4BD Project: From Pre-test Responses to Quiz Performance

Built for the EPFL *Machine Learning for Behavioral Data* course.

## Project structure

```
.
├── config.toml              # Pipeline parameters (method, dims, algorithm)
├── pyproject.toml           # Dependencies and build config (uv/pip)
├── data/                    # Raw datasets (CSV files)
├── src/ML4BD_project/       # Library code
│   ├── config.py                # Dataclass-based config (paths + params)
│   ├── preprocessing.py         # Chatbot data preprocessing
│   ├── target_variables.py      # Target variable computation (math, essay)
│   ├── data/load_and_save.py    # I/O utility functions
│   ├── dimentionality_reduction/UMAP.py
│   ├── feature_engineering/     # Handcrafted features, feature selection
│   └── clustering_users/        # Clustering + validation + visualization
│       ├── hdbscan.py / kmeans.py
│       ├── internal_validation.py / external_validation.py
│       └── cluster_evaluation.py
├── scripts/                 # Executable pipeline steps
│   ├── main.py                  # Full pipeline entry point
│   ├── preprocess_datasets.py   # Step 1: preprocess raw data
│   ├── create_unified_features.py # Step 2: engineer feature matrix
│   ├── create_user_representations.py # Step 3: dim reduction (UMAP/clustering/full)
│   ├── cluster_user_representations.py # Step 4: cluster users
│   ├── validate_clusters.py     # Step 5: internal + external validation
│   └── visualize_clusters.py    # Step 6: scatter plots + target distributions
├── tests/                   # Test files (currently minimal)
├── results/                 # Output artifacts
```

## Setup

```bash
uv sync                          # or: pip install -e .
```

## Configuration

Edit `config.toml` to control the pipeline:

| Parameter | Options | Description |
|---|---|---|
| `UserRepresentationsMethod` | `"UMAP"`, `"clustering"`, `"full"` | How to build numerical user vectors |
| `UserRepresentationsClusterNumber` | int | Cluster count when method is `"clustering"` |
| `UserRepresentationsUmapOutDim` | int | UMAP output dimensionality |
| `ClusterUserRepresentationsAlgorithm` | `"HDBSCAN"`, `"KMeans"` | Clustering algorithm |

## Usage

Run the full pipeline:

```bash
uv run python scripts/main.py
```

Or run individual steps:

```bash
uv run python scripts/preprocess_datasets.py
uv run python scripts/create_unified_features.py
uv run python scripts/create_user_representations.py
uv run python scripts/cluster_user_representations.py
uv run python scripts/validate_clusters.py
uv run python scripts/visualize_clusters.py
```

### Pipeline steps

1. **Preprocessing** - Parses chatbot JSON logs (`gymitrainer.csv`) into tabular format.
2. **Feature engineering** - Creates handcrafted features from events and chatbot interactions.
3. **User representations** - Reduces the feature matrix via UMAP (default), selects top features by clustering, or keeps the full feature set.
4. **Clustering** - Groups users with HDBSCAN or KMeans.
5. **Validation** - Internal metrics (Davies-Bouldin, Silhouette) and external ANOVA tests against target variables (math performance, essay coherence).
6. **Visualization** - Scatter plots and target-variable distributions per cluster.

