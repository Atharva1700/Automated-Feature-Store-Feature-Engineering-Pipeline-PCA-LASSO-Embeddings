"""
Generates synthetic user-transaction event data to stand in for a raw
production event stream (e.g. Kafka topic dumped to a data lake). Used to
demonstrate the pipeline end-to-end without requiring a real data source.
"""

import numpy as np
import pandas as pd


def generate_raw_events(
    n_users: int = 2000,
    n_events_per_user: int = 30,
    n_merchants: int = 500,
    random_state: int = 42,
) -> pd.DataFrame:
    """Simulate raw transaction-level events for a set of users."""
    rng = np.random.default_rng(random_state)

    rows = []
    start = pd.Timestamp("2025-01-01")

    for user_id in range(1, n_users + 1):
        base_spend = rng.gamma(shape=2.0, scale=40.0)
        user_volatility = rng.uniform(0.1, 0.6)
        n_events = rng.poisson(n_events_per_user)

        event_days = np.sort(rng.integers(0, 180, size=max(n_events, 1)))
        for day_offset in event_days:
            amount = max(
                1.0, rng.normal(base_spend, base_spend * user_volatility)
            )
            merchant_id = int(rng.integers(0, n_merchants))
            category = rng.choice(
                ["grocery", "travel", "electronics", "dining", "utilities", "retail"],
                p=[0.25, 0.1, 0.1, 0.25, 0.15, 0.15],
            )
            rows.append(
                {
                    "user_id": user_id,
                    "event_timestamp": start + pd.Timedelta(days=int(day_offset)),
                    "amount": round(amount, 2),
                    "merchant_id": merchant_id,
                    "category": category,
                }
            )

    df = pd.DataFrame(rows).sort_values(["user_id", "event_timestamp"])
    return df.reset_index(drop=True)


if __name__ == "__main__":
    df = generate_raw_events()
    print(df.head())
    print(f"Generated {len(df)} events for {df['user_id'].nunique()} users")
