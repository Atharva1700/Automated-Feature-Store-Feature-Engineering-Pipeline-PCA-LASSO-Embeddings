"""
LASSO-based feature selection. Fits an L1-regularized linear model, extracts
the surviving (non-zero-coefficient) features, and renders the full
regularization path (coefficient value vs. alpha) for auditability.
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, lasso_path
from sklearn.preprocessing import StandardScaler


def select_features_lasso(
    df: pd.DataFrame,
    columns: list[str],
    target: pd.Series,
    alpha: float = 0.05,
    random_state: int = 42,
) -> tuple[list[str], pd.Series]:
    """Fit LASSO and return the columns with non-zero coefficients."""
    X = df[columns].fillna(0.0)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = Lasso(alpha=alpha, random_state=random_state, max_iter=10000)
    model.fit(X_scaled, target)

    coefs = pd.Series(model.coef_, index=columns).sort_values(
        key=np.abs, ascending=False
    )
    selected = coefs[coefs.abs() > 1e-6].index.tolist()
    return selected, coefs


def plot_lasso_path(
    df: pd.DataFrame,
    columns: list[str],
    target: pd.Series,
    output_path: str = "artifacts/lasso_path.png",
) -> str:
    """Compute and plot the LASSO regularization path across a range of alphas."""
    X = df[columns].fillna(0.0)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    alphas, coefs_path, _ = lasso_path(X_scaled, target, n_alphas=50)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.figure(figsize=(9, 6))
    for i, col in enumerate(columns):
        plt.plot(np.log10(alphas), coefs_path[i], label=col)
    plt.xlabel("log10(alpha)")
    plt.ylabel("coefficient")
    plt.title("LASSO Regularization Path")
    plt.legend(loc="upper right", fontsize=7, ncol=2)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()

    return output_path
