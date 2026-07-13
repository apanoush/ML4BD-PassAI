# cluster_feature_models.py
from sklearn.model_selection import train_test_split

from typing import Literal

import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
)
from xgboost import XGBRegressor

from ..config import Config
from .helpers import get_data


ModelType = Literal["linear", "rf", "xgb", "mean"]


def build_global_cluster_feature_model(
    n_features: int,
    model: ModelType = "linear",
):
    """
    Build ONE global model using cluster labels as features.

    Parameters
    ----------
    n_features : int
        Number of original features (without cluster column)

    model : str
        "linear", "rf", "xgb", or "mean"
    """

    cluster_col = n_features

    if model == "linear":

        preprocessor = ColumnTransformer(
            transformers=[
                (
                    "num",
                    StandardScaler(),
                    list(range(cluster_col)),
                ),
                (
                    "cluster",
                    OneHotEncoder(handle_unknown="ignore"),
                    [cluster_col],
                ),
            ]
        )

        regressor = Ridge(alpha=1.0)

        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("model", regressor),
        ])

        return pipeline

    elif model == "rf":

        regressor = RandomForestRegressor(
            n_estimators=300,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=1,
        )

        return regressor

    elif model == "xgb":

        regressor = XGBRegressor(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            random_state=42,
            verbosity=0,
            n_jobs=1,
        )

        return regressor

    elif model == "mean":

        return None

    else:
        raise ValueError(f"Unknown model: {model}")


def augment_features_with_clusters(
    X: np.ndarray,
    clusters: np.ndarray,
) -> np.ndarray:
    """
    Append cluster labels as final feature column.
    """

    return np.column_stack([X, clusters])


def train_global_cluster_feature_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    clusters_train: np.ndarray,
    model: ModelType = "linear",
):
    """
    Train a global model using cluster labels as features.
    """

    if model == "mean":
        return y_train.mean()

    X_train_aug = augment_features_with_clusters(
        X_train,
        clusters_train,
    )

    fitted_model = build_global_cluster_feature_model(
        n_features=X_train.shape[1],
        model=model,
    )

    fitted_model.fit(X_train_aug, y_train)

    return fitted_model


def predict_global_cluster_feature_model(
    fitted_model,
    X_test: np.ndarray,
    clusters_test: np.ndarray,
) -> np.ndarray:
    """
    Predict using trained global model with cluster labels.
    """

    X_test_aug = augment_features_with_clusters(
        X_test,
        clusters_test,
    )

    if hasattr(fitted_model, "predict"):
        return fitted_model.predict(X_test_aug)

    # mean baseline
    return np.full(len(X_test), fitted_model)


def global_cluster_feature_predict(
    X_train: np.ndarray,
    y_train: np.ndarray,
    clusters_train: np.ndarray,
    X_test: np.ndarray,
    clusters_test: np.ndarray,
    model: ModelType,
) -> np.ndarray:
    """
    Full train + predict pipeline.
    """

    fitted_model = train_global_cluster_feature_model(
        X_train,
        y_train,
        clusters_train,
        model=model,
    )

    predictions = predict_global_cluster_feature_model(
        fitted_model,
        X_test,
        clusters_test,
    )

    return predictions


def compare_predictions(
    y_test,
    y_pred,
    model_name: str = "Model",
):
    """
    Evaluate predictions.
    """

    y_test = np.array(y_test)
    y_pred = np.array(y_pred)

    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print(f"\n{'=' * 40}")
    print(f"{model_name} Results")
    print(f"{'=' * 40}")
    print(f"RMSE: {rmse:.3f}")
    print(f"MAE:  {mae:.3f}")
    print(f"R²:   {r2:.3f}")
    print(f"{'=' * 40}\n")

    return {
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "mse": mse,
    }

def train_test_models(config: Config, model: ModelType):

    X_all, all_clusters, y_all = get_data(config)

    # split
    X_train, X_test, y_train, y_test, clusters_train, clusters_test = (
        train_test_split(
            X_all,
            y_all,
            all_clusters,
            test_size=0.2,
            random_state=42,
        )
    )

    # predict
    predictions = global_cluster_feature_predict(
        X_train,
        y_train,
        clusters_train,
        X_test,
        clusters_test,
        model=model,
    )

    # evaluate
    compare_predictions(
        y_test,
        predictions,
        model_name="cluster_feature_linear",
    )
