"""
Materializes engineered features from the offline parquet source into the
online (Postgres) store so they're available for low-latency inference
lookups via store.get_online_features().

Usage:
    python scripts/materialize_features.py
"""

from datetime import datetime, timezone

from feast import FeatureStore


def main():
    store = FeatureStore(repo_path="feature_repo")
    now = datetime.now(timezone.utc)
    print(f"Materializing features up to {now.isoformat()}...")
    store.materialize_incremental(end_date=now)
    print("Done. Online store is up to date.")


if __name__ == "__main__":
    main()
