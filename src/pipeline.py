"""
End-to-end orchestration of the automated feature engineering pipeline:

  raw events
    -> aggregate + rolling + polynomial features   (feature_engineering.py)
    -> PCA + RFE                                    (dimensionality_reduction.py)
    -> LASSO selection + regularization path plot   (feature_selection.py)
    -> k-means behavioral segmentation               (clustering.py)
    -> categorical (merchant) embeddings             (embeddings.py)
    -> merged feature table written to parquet, ready for `feast apply` /
       `feast materialize-incremental`
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from src.clustering import assign_behavioral_segments, cluster_profile
from src.data_generation import generate_raw_events
from src.dimensionality_reduction import apply_pca, apply_rfe, explained_variance_summary
from src.embeddings import train_merchant_embeddings
from src.feature_engineering import engineer_features
from src.feature_selection import plot_lasso_path, select_features_lasso

OUTPUT_DIR = "feature_repo/data"
ARTIFACT_DIR = "artifacts"


def run_pipeline(random_state: int = 42) -> pd.DataFrame:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(ARTIFACT_DIR, exist_ok=True)

    print("[1/6] Generating raw event data...")
    events = generate_raw_events(random_state=random_state)

    print("[2/6] Engineering polynomial + rolling features...")
    features = engineer_features(events)

    # Proxy supervised target for RFE / LASSO: forward-looking spend signal,
    # deliberately excluded (along with its direct source column) from the
    # candidate feature set below to avoid trivial leakage.
    rng = np.random.default_rng(random_state)
    features["target_total_spend"] = features["total_spend"] * (
        1 + rng.normal(0, 0.15, size=len(features))
    )

    numeric_candidates = [
        c
        for c in features.columns
        if c
        not in (
            "user_id",
            "feature_timestamp",
            "last_event_ts",
            "target_total_spend",
            "total_spend",
        )
        and pd.api.types.is_numeric_dtype(features[c])
    ]

    print("[3/6] Applying PCA + RFE for dimensionality reduction...")
    features, pca_model, scaler = apply_pca(features, numeric_candidates, n_components=5)
    print(explained_variance_summary(pca_model).to_string(index=False))

    rfe_selected, _ = apply_rfe(
        features, numeric_candidates, features["target_total_spend"], n_features_to_select=8
    )
    print(f"RFE-selected features: {rfe_selected}")

    print("[4/6] LASSO feature selection + regularization path...")
    lasso_selected, coefs = select_features_lasso(
        features, numeric_candidates, features["target_total_spend"], alpha=0.05
    )
    path_file = plot_lasso_path(
        features, numeric_candidates, features["target_total_spend"],
        output_path=f"{ARTIFACT_DIR}/lasso_path.png",
    )
    print(f"LASSO-selected features: {lasso_selected}")
    print(f"Regularization path saved to {path_file}")

    print("[5/6] K-means behavioral segmentation...")
    features, kmeans_model = assign_behavioral_segments(
        features, ["total_spend", "avg_txn", "txn_count", "std_txn"], n_clusters=5
    )
    print(cluster_profile(features, ["total_spend", "avg_txn", "txn_count"]).to_string())

    print("[6/6] Training merchant categorical embeddings...")
    user_embeddings, _ = train_merchant_embeddings(events, embedding_dim=8)
    features = features.merge(user_embeddings, on="user_id", how="left")

    # Final feature set for the store: keep engineered signal + PCA + LASSO winners
    keep_cols = (
        ["user_id", "feature_timestamp"]
        + [c for c in features.columns if c.startswith("pca_")]
        + lasso_selected
        + ["segment_id"]
        + [c for c in features.columns if c.startswith("merchant_emb_")]
    )
    keep_cols = list(dict.fromkeys(keep_cols))  # de-dupe, preserve order
    final_df = features[keep_cols].copy()
    final_df["feature_timestamp"] = pd.to_datetime(final_df["feature_timestamp"])
    final_df["created"] = pd.Timestamp.now("UTC").tz_localize(None)

    out_path = f"{OUTPUT_DIR}/user_features.parquet"
    final_df.to_parquet(out_path, index=False)
    print(f"\nWrote {len(final_df)} rows x {len(final_df.columns)} cols -> {out_path}")
    print("Run `feast apply` inside feature_repo/ to register these features.")

    return final_df


if __name__ == "__main__":
    run_pipeline()
