"""
Feast feature definitions: entity + feature view registered against the
parquet output of src/pipeline.py. `feast apply` reads this file to build
the registry; `feast materialize-incremental` pushes rows into the online
(Postgres) store for low-latency inference lookups.
"""

from datetime import timedelta

from feast import Entity, FeatureView, Field, FileSource
from feast.types import Float32, Int64

user = Entity(name="user_id", join_keys=["user_id"], description="End user")

user_features_source = FileSource(
    name="user_features_source",
    path="data/user_features.parquet",
    timestamp_field="feature_timestamp",
    created_timestamp_column="created",
)

user_features_view = FeatureView(
    name="user_features",
    entities=[user],
    ttl=timedelta(days=90),
    schema=[
        Field(name="pca_1", dtype=Float32),
        Field(name="pca_2", dtype=Float32),
        Field(name="pca_3", dtype=Float32),
        Field(name="pca_4", dtype=Float32),
        Field(name="pca_5", dtype=Float32),
        Field(name="segment_id", dtype=Int64),
        Field(name="merchant_emb_0", dtype=Float32),
        Field(name="merchant_emb_1", dtype=Float32),
        Field(name="merchant_emb_2", dtype=Float32),
        Field(name="merchant_emb_3", dtype=Float32),
        Field(name="merchant_emb_4", dtype=Float32),
        Field(name="merchant_emb_5", dtype=Float32),
        Field(name="merchant_emb_6", dtype=Float32),
        Field(name="merchant_emb_7", dtype=Float32),
    ],
    online=True,
    source=user_features_source,
    tags={"team": "mlops", "pipeline": "automated-feature-engineering"},
)
