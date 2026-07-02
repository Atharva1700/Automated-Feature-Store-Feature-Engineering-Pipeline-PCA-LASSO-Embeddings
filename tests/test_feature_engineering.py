import pandas as pd
import pytest

from src.clustering import assign_behavioral_segments
from src.data_generation import generate_raw_events
from src.dimensionality_reduction import apply_pca, apply_rfe
from src.feature_engineering import add_polynomial_features, build_user_level_aggregates, engineer_features
from src.feature_selection import select_features_lasso


@pytest.fixture(scope="module")
def events():
    return generate_raw_events(n_users=100, n_events_per_user=10, random_state=1)


def test_build_user_level_aggregates(events):
    agg = build_user_level_aggregates(events)
    assert "total_spend" in agg.columns
    assert agg["user_id"].nunique() == agg.shape[0]


def test_engineer_features_has_rolling_and_poly_cols(events):
    feats = engineer_features(events)
    assert any(c.startswith("rolling_avg_") for c in feats.columns)
    assert any("_x_" in c or "_pow" in c for c in feats.columns)
    assert feats["user_id"].nunique() == feats.shape[0]


def test_polynomial_features_no_nans():
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]})
    out = add_polynomial_features(df, ["a", "b"], degree=2)
    assert not out.isna().any().any()
    assert out.shape[1] > df.shape[1]


def test_pca_reduces_dimensions(events):
    feats = engineer_features(events)
    numeric_cols = [c for c in feats.columns if pd.api.types.is_numeric_dtype(feats[c]) and c != "user_id"]
    out, pca_model, _ = apply_pca(feats, numeric_cols, n_components=3)
    assert pca_model.n_components_ == 3
    assert all(f"pca_{i+1}" in out.columns for i in range(3))


def test_rfe_selects_subset(events):
    feats = engineer_features(events)
    feats["target"] = feats["total_spend"]
    numeric_cols = [
        c for c in feats.columns
        if pd.api.types.is_numeric_dtype(feats[c]) and c not in ("user_id", "target")
    ]
    selected, _ = apply_rfe(feats, numeric_cols, feats["target"], n_features_to_select=5)
    assert len(selected) == 5
    assert set(selected).issubset(set(numeric_cols))


def test_lasso_selects_nonzero_subset(events):
    feats = engineer_features(events)
    feats["target"] = feats["total_spend"]
    numeric_cols = [
        c for c in feats.columns
        if pd.api.types.is_numeric_dtype(feats[c]) and c not in ("user_id", "target")
    ]
    selected, coefs = select_features_lasso(feats, numeric_cols, feats["target"], alpha=0.1)
    assert len(selected) <= len(numeric_cols)
    assert len(coefs) == len(numeric_cols)


def test_kmeans_assigns_segment_id(events):
    feats = engineer_features(events)
    out, model = assign_behavioral_segments(
        feats, ["total_spend", "avg_txn", "txn_count", "std_txn"], n_clusters=4
    )
    assert "segment_id" in out.columns
    assert out["segment_id"].nunique() <= 4
