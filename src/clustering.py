"""
K-Means clustering to derive a behavioral segment_id feature from
engineered numeric features (e.g. spend level, frequency, volatility).
"""

from __future__ import annotations

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


def assign_behavioral_segments(
    df: pd.DataFrame,
    columns: list[str],
    n_clusters: int = 5,
    random_state: int = 42,
) -> tuple[pd.DataFrame, KMeans]:
    """Fit KMeans on standardized numeric features and attach segment_id."""
    scaler = StandardScaler()
    X = scaler.fit_transform(df[columns].fillna(0.0))

    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    labels = kmeans.fit_predict(X)

    out = df.copy()
    out["segment_id"] = labels
    return out, kmeans


def cluster_profile(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Mean feature values per segment — useful for labeling segments
    ('high spend / low frequency', etc.) in a downstream dashboard."""
    return df.groupby("segment_id")[columns].mean().round(2)
