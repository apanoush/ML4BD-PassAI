"""
creates the df containing combined features
"""

from ML4BD_project.feature_engineering.handcrafted_features import create_unified_features
from ML4BD_project.config import Config

def main(config) -> None:
    create_unified_features(config, write_csv=True)

if __name__ == "__main__":
    main(Config())
