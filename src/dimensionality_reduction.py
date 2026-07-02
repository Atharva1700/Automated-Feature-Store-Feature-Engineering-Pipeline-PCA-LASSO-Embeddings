"""
Dimensionality reduction: PCA for compressing correlated numeric feature
blocks, and Recursive Feature Elimination (RFE) for supervised pruning
against a downstream target.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_selection import RFE
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


def apply_pca(
    df: pd.DataFrame,
    columns: list[str],
    n_components: int = 5,
    random_state: int = 42,
) -> tuple[pd.DataFrame, PCA, StandardScaler]:
    """Standardize + PCA-transform a numeric feature block."""
    scaler = StandardScaler()
    scaled = scaler.fit_transform(df[columns])

    n_components = min(n_components, scaled.shape[1])
    pca = PCA(n_components=n_components, random_state=random_state)
    components = pca.fit_transform(scaled)

    comp_cols = [f"pca_{i + 1}" for i in range(n_components)]
    comp_df = pd.DataFrame(components, columns=comp_cols, index=df.index)

    out = pd.concat([df.reset_index(drop=True), comp_df.reset_index(drop=True)], axis=1)
    return out, pca, scaler


def apply_rfe(
    df: pd.DataFrame,
    columns: list[str],
    target: pd.Series,
    n_features_to_select: int = 8,
) -> tuple[list[str], RFE]:
    """Rank and select the top-k features via recursive elimination with a
    Ridge estimator as the scoring model."""
    X = df[columns].fillna(0.0)
    estimator = Ridge(alpha=1.0)
    selector = RFE(estimator, n_features_to_select=n_features_to_select, step=1)
    selector.fit(X, target)

    selected = [c for c, keep in zip(columns, selector.support_) if keep]
    return selected, selector


def explained_variance_summary(pca: PCA) -> pd.DataFrame:
    """Return a small table of per-component explained variance for reporting."""
    return pd.DataFrame(
        {
            "component": [f"pca_{i + 1}" for i in range(pca.n_components_)],
            "explained_variance_ratio": pca.explained_variance_ratio_,
            "cumulative_variance": np.cumsum(pca.explained_variance_ratio_),
        }
    )
