#!/usr/bin/env bash
set -euo pipefail

echo "==> Running feature engineering pipeline"
python -m src.pipeline

echo "==> Applying Feast feature definitions"
cd feature_repo
feast apply

echo "==> Materializing features into online store"
cd ..
python scripts/materialize_features.py

echo "==> Done. Feature store is ready for training + inference."
