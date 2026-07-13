# External validation functions
from scipy.stats import f_oneway, kruskal
import polars as pl
import numpy as np
from ..data.load_and_save import load_user_clusters
from ..target_variables import get_average_relative_math_points, get_average_relation_structure_coherance
from ..config import Config
from typing import Literal

def _get_data(target_var: Literal["math", "essay"], config: Config):

    clusters = load_user_clusters(config).select(["user_id", "label"])
    if target_var == "math":
        tv = get_average_relative_math_points(config).collect()
    elif target_var == "essay":
        tv = get_average_relation_structure_coherance(config).collect()

    df = clusters.join(tv, on="user_id", how="inner")

    labels = df.get_column("label").to_numpy()
    target_variable = df.get_column(tv.columns[1]).to_numpy()

    return labels, target_variable

def compute_anova(target_var: Literal["math", "essay"], config: Config):
    """
    labels: array of cluster assignments
    target_variable: array of math scores, essay scores, etc.
    Returns: F-statistic, p-value
    """

    labels, target_variable = _get_data(target_var, config)

    clusters = np.unique(labels)
    groups = [target_variable[labels == c] for c in clusters if np.sum(labels == c) > 0]
    return f_oneway(*groups)

# Kruskal-Wallis (non-parametric, recommended for education data)
def compute_kruskal_wallis(labels, target_variable):
    """
    Returns: H-statistic, p-value
    """
    clusters = np.unique(labels)
    groups = [target_variable[labels == c] for c in clusters if np.sum(labels == c) > 0]
    return kruskal(*groups)

# Post-hoc Dunn test (to see which specific clusters differ)
def dunn_test(labels, target_variable):

    from scipy.stats import rankdata
    from itertools import combinations
    
    clusters = np.unique(labels)
    n = len(target_variable)
    ranked = rankdata(target_variable)
    
    results = []
    for c1, c2 in combinations(clusters, 2):
        idx1 = labels == c1
        idx2 = labels == c2
        n1, n2 = np.sum(idx1), np.sum(idx2)
        R1, R2 = np.mean(ranked[idx1]), np.mean(ranked[idx2])
        
        # dunn test statistic
        z = (R1 - R2) / np.sqrt((n * (n + 1) / 12) * (1/n1 + 1/n2))
        
        # approximate p-value
        from scipy.stats import norm
        p = 2 * (1 - norm.cdf(abs(z)))
        
        results.append({'cluster1': c1, 'cluster2': c2, 'z': z, 'p_value': p})
    
    return pl.DataFrame(results)

# complete external validation function
def external_validation(labels, math_scores, essay_scores=None):

    results = {}
    
    # Math scores
    stat, p = compute_kruskal_wallis(labels, math_scores)
    results['math_kruskal'] = {'H': stat, 'p': p}
    results['math_dunn'] = dunn_test(labels, math_scores)
    
    # Essay scores (if provided)
    if essay_scores is not None:
        stat, p = compute_kruskal_wallis(labels, essay_scores)
        results['essay_kruskal'] = {'H': stat, 'p': p}
        results['essay_dunn'] = dunn_test(labels, essay_scores)
    
    return results
