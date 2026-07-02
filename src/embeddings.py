"""
Learned categorical embeddings for high-cardinality fields (e.g. merchant_id
with hundreds/thousands of distinct values) that are too sparse for one-hot
encoding. A small supervised embedding model is trained once offline; the
resulting per-entity vectors are frozen and materialized into the feature
store so online inference is a pure lookup (no model call at serving time).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim


class CategoricalEmbedder(nn.Module):
    def __init__(self, n_categories: int, embedding_dim: int = 8):
        super().__init__()
        self.embedding = nn.Embedding(n_categories, embedding_dim)
        self.fc = nn.Linear(embedding_dim, 1)

    def forward(self, category_idx: torch.Tensor) -> torch.Tensor:
        vec = self.embedding(category_idx)
        return self.fc(vec).squeeze(-1), vec


def train_merchant_embeddings(
    events: pd.DataFrame,
    embedding_dim: int = 8,
    epochs: int = 10,
    lr: float = 0.01,
    random_state: int = 42,
) -> tuple[pd.DataFrame, CategoricalEmbedder]:
    """
    Train embeddings for `merchant_id` against a proxy supervised target
    (log-transaction amount) so the embedding space captures spend behavior
    associated with each merchant, then return the most-frequent-merchant
    embedding per user as a dense user-level feature.
    """
    torch.manual_seed(random_state)

    merchants = events["merchant_id"].astype("category")
    n_categories = merchants.cat.categories.size
    idx = torch.tensor(merchants.cat.codes.values, dtype=torch.long)
    target = torch.tensor(np.log1p(events["amount"].values), dtype=torch.float32)

    model = CategoricalEmbedder(n_categories, embedding_dim)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        preds, _ = model(idx)
        loss = loss_fn(preds, target)
        loss.backward()
        optimizer.step()

    # Frozen embedding table for lookup
    model.eval()
    with torch.no_grad():
        full_idx = torch.arange(n_categories, dtype=torch.long)
        _, all_vecs = model(full_idx)
    embedding_table = pd.DataFrame(
        all_vecs.numpy(),
        columns=[f"merchant_emb_{i}" for i in range(embedding_dim)],
    )
    embedding_table["merchant_id"] = merchants.cat.categories

    # Most-frequent merchant per user -> their embedding, as the user-level feature
    top_merchant = (
        events.groupby(["user_id", "merchant_id"])
        .size()
        .reset_index(name="n")
        .sort_values(["user_id", "n"], ascending=[True, False])
        .drop_duplicates("user_id")[["user_id", "merchant_id"]]
    )
    user_embeddings = top_merchant.merge(embedding_table, on="merchant_id", how="left")
    user_embeddings = user_embeddings.drop(columns=["merchant_id"])

    return user_embeddings, model
