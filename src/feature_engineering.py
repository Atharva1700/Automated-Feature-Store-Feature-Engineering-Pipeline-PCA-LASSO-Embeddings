"""
Automated feature generation: polynomial feature expansion and rolling-window
time-series aggregates, computed per-entity with strict chronological
ordering to prevent leakage.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import PolynomialFeatures


def build_user_level_aggregates(events: pd.DataFrame) -> pd.DataFrame:
    """Collapse raw events into one row per user with base numeric features."""
    agg = (
        events.groupby("user_id")
        .agg(
            total_spend=("amount", "sum"),
            avg_txn=("amount", "mean"),
            txn_count=("amount", "count"),
            std_txn=("amount", "std"),
            max_txn=("amount", "max"),
            n_unique_merchants=("merchant_id", "nunique"),
            last_event_ts=("event_timestamp", "max"),
        )
        .fillna(0.0)
        .reset_index()
    )
    return agg


def add_rolling_features(
    events: pd.DataFrame,
    windows: tuple[int, ...] = (7, 14, 30),
) -> pd.DataFrame:
    """
    Compute rolling-average / rolling-sum transaction features per user over
    calendar-day windows, then take the latest snapshot per user (the value
    as of the most recent event) — this is what gets pushed to the feature
    store as of the entity's timestamp.
    """
    events = events.sort_values(["user_id", "event_timestamp"]).copy()
    events = events.set_index("event_timestamp")

    frames = []
    for user_id, grp in events.groupby("user_id"):
        grp = grp.sort_index()
        out = pd.DataFrame(index=grp.index)
        out["user_id"] = user_id
        for w in windows:
            roll = grp["amount"].rolling(f"{w}D", min_periods=1)
            out[f"rolling_avg_{w}d"] = roll.mean()
            out[f"rolling_sum_{w}d"] = roll.sum()
            out[f"rolling_txn_count_{w}d"] = roll.count()
        frames.append(out.iloc[[-1]])  # latest snapshot per user

    rolled = pd.concat(frames).reset_index().rename(
        columns={"event_timestamp": "feature_timestamp"}
    )
    return rolled


def add_polynomial_features(
    df: pd.DataFrame,
    columns: list[str],
    degree: int = 2,
) -> pd.DataFrame:
    """Expand a set of numeric columns into polynomial + interaction terms."""
    poly = PolynomialFeatures(degree=degree, include_bias=False)
    expanded = poly.fit_transform(df[columns])
    names = poly.get_feature_names_out(columns)
    # keep only the *new* interaction/degree>1 terms to avoid duplicating
    # the raw columns already present in df
    new_cols = [n for n in names if n not in columns]
    poly_df = pd.DataFrame(expanded, columns=names, index=df.index)[new_cols]
    poly_df.columns = [c.replace(" ", "_x_").replace("^", "_pow") for c in poly_df.columns]
    return pd.concat([df.reset_index(drop=True), poly_df.reset_index(drop=True)], axis=1)


def engineer_features(events: pd.DataFrame) -> pd.DataFrame:
    """Full feature-generation stage: aggregates + rolling + polynomial."""
    base = build_user_level_aggregates(events)
    rolling = add_rolling_features(events)

    merged = base.merge(rolling, on="user_id", how="left")

    numeric_cols = ["avg_txn", "std_txn", "rolling_avg_7d", "rolling_avg_30d"]
    merged = add_polynomial_features(merged, numeric_cols, degree=2)

    return merged
