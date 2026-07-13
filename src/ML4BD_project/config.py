from dataclasses import dataclass
from typing import Literal
import tomllib

@dataclass
class DataPaths:
    gogymi_data_dir = "data/gogymi-dataset-wo-questions-25-02-2026"
    gogymi_quiz_csv = "data/gogymi-dataset-wo-questions-25-02-2026/quiz_results.csv"
    gogymi_essay_csv = "data/gogymi-dataset-wo-questions-25-02-2026/essay_results.csv"
    gogymi_trainer_csv = "data/gogymi-dataset-wo-questions-25-02-2026/gymitrainer.csv"
    gogymi_trainer_preprocessed_csv = "data/gogymi-dataset-wo-questions-25-02-2026/gymitrainer_preprocessed.csv"
    gogymi_events_dir = "data/gogymi-dataset-wo-questions-25-02-2026/events"

@dataclass
class ResultsPaths:
    events_handcrafted_features = "results/events_handcrafted_features.csv"
    chatbot_interactions_handcrafted_features = "results/chatbot_interactions_handcrafted_features.csv"
    chatbot_interactions_tfidf_features = "results/chatbot_interactions_tfidf_features.csv"
    unified_features = "results/user_representations/unified_features.csv"
    chatbot_schema_annotations = "results/chatbot_schema/annotated_turns.csv"
    user_latent_representation = "results/user_representations/user_embeddings.parquet"
    user_clusters = "results/user_clusters/user_clusters.parquet"
    cluster2users = "results/user_clusters/clusters2users.parquet"

@dataclass
class Parameters:
    # Method to make numerical representation of users
    UserRepresentationsMethod: Literal["UMAP", "clustering", "full"]
    # if UserRepresentationsMethod is 'clustering', its number of clusters
    UserRepresentationsClusterNumber: int
    # if UserRepresentationsMethod is 'UMAP', its output dimension
    UserRepresentationsUmapOutDim: int
    # Algorithm to cluster these user representations
    ClusterUserRepresentationsAlgorithm: Literal["HDBSCAN" ,"KMeans"]

@dataclass
class Paths:
    data = DataPaths()
    results = ResultsPaths()

class Config:
    def __init__(self) -> None:
        self.paths = Paths()
        self.parameters = self.load_parameters_from_toml("config.toml")

    @staticmethod
    def load_parameters_from_toml(toml_path: str) -> Parameters:

        with open(toml_path, "rb") as f:
            data = tomllib.load(f)
        
        params_data = data.get("parameters", {})
        return Parameters(**params_data)
