# Automated Feature Store + Feature Engineering Pipeline

Production-style MLOps pipeline that turns raw tabular/time-series data into
versioned, point-in-time-correct features served through a **Feast** feature
store — for both offline model training and low-latency online inference.

## Stack
Python · scikit-learn · Feast · PostgreSQL · Docker

## What it does

| Stage | Module | Technique |
|---|---|---|
| Feature generation | `src/feature_engineering.py` | Polynomial features, rolling-window time-series aggregates |
| Dimensionality reduction | `src/dimensionality_reduction.py` | PCA, Recursive Feature Elimination (RFE) |
| Feature selection | `src/feature_selection.py` | LASSO (L1) with regularization-path visualization |
| Segmentation | `src/clustering.py` | K-Means behavioral clustering |
| High-cardinality encoding | `src/embeddings.py` | Learned categorical embedding layer (PyTorch) |
| Orchestration | `src/pipeline.py` | Ties every stage together, writes Feast-ready parquet |
| Serving | `feature_repo/` | Feast feature store definitions (offline + online) |

## Architecture

```
raw data (CSV/DB)
      │
      ▼
feature_engineering.py  ──► polynomial + rolling features
      │
      ▼
dimensionality_reduction.py ──► PCA / RFE
      │
      ▼
feature_selection.py ──► LASSO path, top-k features
      │
      ▼
clustering.py ──► k-means segment_id feature
      │
      ▼
embeddings.py ──► dense vectors for high-cardinality categoricals
      │
      ▼
Feast Feature Store (feature_repo/)
      ├── offline store: Postgres / Parquet  → training sets (point-in-time joins)
      └── online store:  Postgres / Redis    → real-time inference lookups
```

## Quickstart

```bash
docker compose up -d postgres          # start Postgres for offline+online store
pip install -r requirements.txt

python -m src.pipeline                 # generate data, engineer + select features,
                                        # write entity_df.parquet + features.parquet

cd feature_repo
feast apply                            # register entities/feature views
feast materialize-incremental $(date -u +"%Y-%m-%dT%H:%M:%S")   # push to online store
```

Fetch features for training (point-in-time correct):

```python
from feast import FeatureStore
store = FeatureStore(repo_path="feature_repo")

training_df = store.get_historical_features(
    entity_df=entity_df,
    features=[
        "user_features:pca_1",
        "user_features:pca_2",
        "user_features:lasso_selected_avg_txn_7d",
        "user_features:segment_id",
        "user_features:merchant_embedding",
    ],
).to_df()
```

Fetch features for real-time inference:

```python
online_features = store.get_online_features(
    features=[...],
    entity_rows=[{"user_id": 1042}],
).to_dict()
```

## Repo layout

```
feature-pipeline/
├── src/                      # feature engineering library
├── feature_repo/             # Feast repo (feature_store.yaml, feature views)
├── scripts/                  # materialization + pipeline runner scripts
├── tests/                    # unit tests
├── docker-compose.yml        # Postgres (offline+online store)
├── Dockerfile
└── requirements.txt
```

## Notes

- Rolling/time-series and polynomial features are computed with strict
  timestamp ordering to avoid leakage before entering Feast.
- LASSO regularization path is plotted via `plot_lasso_path()` and saved to
  `artifacts/lasso_path.png` for feature-selection auditability.
- Categorical embeddings are trained once offline and frozen; embedding
  vectors are materialized as a Feast feature (`merchant_embedding`) rather
  than recomputed at inference time, keeping online lookups O(1).
- All stages are deterministic given a fixed `random_state` for reproducible
  training sets.
