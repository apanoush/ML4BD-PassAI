from typing import Literal
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
import numpy as np
from sklearn.model_selection import train_test_split

from ..config import Config
from ..data.load_and_save import load_user_clusters, load_unified_features
from ..target_variables import get_average_relative_math_points
from .helpers import get_data


def fit_cluster_models(X, y, cluster_labels, model):
    """Train one model per cluster. Returns dict of models."""
    models = {}
    for c in set(cluster_labels):
        mask = cluster_labels == c
        c = int(c)
        if mask.sum() >= 5:
            if model == 'linear':
                models[c] = Ridge(alpha=1.0).fit(X[mask], y[mask])
            elif model == 'rf':
                models[c] = RandomForestRegressor(n_estimators=50, random_state=42).fit(X[mask], y[mask])
            elif model == 'xgb':
                models[c] = XGBRegressor(n_estimators=50, random_state=42, verbosity=0).fit(X[mask], y[mask])
            elif model == "mean":
                models[c] = y[mask].mean()  # fallback to mean
        else:
            models[c] = y[mask].mean()  # fallback to mean
    return models

def predict_cluster_models(X, cluster_labels, models):
    """Predict using per-cluster models."""
    preds = np.zeros(len(X))
    for i, (x, c) in enumerate(zip(X, cluster_labels)):
        m = models[int(c)]
        preds[i] = m.predict([x])[0] if hasattr(m, 'predict') else m
    return preds

def cluster_predict(X_train, y_train, clusters_train, X_test, clusters_test, model):
    models = fit_cluster_models(X_train, y_train, clusters_train, model)
    return predict_cluster_models(X_test, clusters_test, models)

from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

def compare_predictions(y_test, y_pred, model_name="Model"):
    """
    Simple comparison between true values and predictions.
    
    Parameters:
    -----------
    y_test : array-like
        True values
    y_pred : array-like
        Predicted values
    model_name : str
        Name of the model (for printing)
    
    Returns:
    --------
    dict : Dictionary of metrics
    """
    
    # Convert to numpy arrays if needed
    y_test = np.array(y_test)
    y_pred = np.array(y_pred)
    
    # Calculate metrics
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    # Print results
    print(f"\n{'='*40}")
    print(f"{model_name} Results")
    print(f"{'='*40}")
    print(f"RMSE: {rmse:.3f}")
    print(f"MAE:  {mae:.3f}")
    print(f"R²:   {r2:.3f}")
    print(f"{'='*40}\n")
    
    # Return as dictionary
    return {
        'rmse': rmse,
        'mae': mae,
        'r2': r2,
        'mse': mse
    }



def train_test_models(config: Config, model: Literal["linear", "rf", "xgb", "mean"]="linear"):

    X_all, all_clusters, y_all = get_data(config)

    X_train, X_test, y_train, y_test, clusters_train, clusters_test = train_test_split(
        X_all, y_all, all_clusters, test_size=0.2, random_state=42
    )

    if model == "linear":
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

    predictions = cluster_predict(X_train, y_train, clusters_train, X_test, clusters_test, model)

    return compare_predictions(y_test, predictions, model)
