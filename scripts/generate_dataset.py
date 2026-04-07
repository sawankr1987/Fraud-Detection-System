"""
Generate a realistic synthetic fraud detection dataset.
Produces ~100K transactions with ~1.5% fraud rate.
"""

import numpy as np
import pandas as pd
from pathlib import Path
import argparse
from loguru import logger

MERCHANT_CATEGORIES = [
    "grocery", "gas_station", "restaurant", "online_retail",
    "electronics", "travel", "pharmacy", "entertainment",
    "atm_withdrawal", "wire_transfer"
]

CARD_TYPES = ["credit", "debit", "prepaid"]
HIGH_RISK_CATEGORIES = {"wire_transfer", "atm_withdrawal", "electronics"}


# ---------- Utility ----------
def normalize_probs(p):
    p = np.array(p, dtype=float)
    return p / p.sum()


# ---------- Generators ----------
def generate_legitimate_transactions(n: int, rng: np.random.Generator) -> pd.DataFrame:
    hours = rng.choice(
        np.arange(24), n,
        p=normalize_probs([
            0.01,0.01,0.01,0.01,0.01,0.02,0.03,0.05,0.07,0.07,0.07,0.07,
            0.07,0.07,0.07,0.06,0.06,0.06,0.05,0.05,0.04,0.03,0.02,0.01
        ])
    )

    amounts = rng.lognormal(mean=3.8, sigma=1.2, size=n)
    amounts = np.clip(amounts, 1, 5000)

    merchant_cats = rng.choice(
        MERCHANT_CATEGORIES, n,
        p=normalize_probs([
            0.22,0.12,0.18,0.15,0.05,0.08,0.08,0.06,0.04,0.02
        ])
    )

    return pd.DataFrame({
        "amount": amounts.round(2),
        "hour": hours,
        "day_of_week": rng.integers(0, 7, n),
        "card_type": rng.choice(CARD_TYPES, n, p=[0.55, 0.40, 0.05]),
        "merchant_category": merchant_cats,
        "txn_count_1h": rng.integers(0, 4, n),
        "txn_count_24h": rng.integers(0, 12, n),
        "unique_merchants_24h": rng.integers(1, 6, n),
        "avg_txn_amount_30d": np.clip(
            rng.lognormal(3.6, 0.9, n), 5, 3000
        ).round(2),
        "days_since_first_txn": rng.integers(30, 3000, n),
        "is_new_device": rng.choice([0, 1], n, p=[0.97, 0.03]),
        "ip_country_mismatch": rng.choice([0, 1], n, p=[0.98, 0.02]),
        "label": 0,
    })


def generate_fraud_transactions(n: int, rng: np.random.Generator) -> pd.DataFrame:
    hours = rng.choice(
        np.arange(24), n,
        p=normalize_probs([
            0.07,0.08,0.09,0.08,0.07,0.06,0.04,0.03,0.03,0.03,0.03,0.03,
            0.03,0.03,0.03,0.03,0.03,0.03,0.03,0.03,0.03,0.04,0.05,0.06
        ])
    )

    amounts = rng.lognormal(mean=5.2, sigma=1.4, size=n)
    amounts = np.clip(amounts, 50, 15000)

    merchant_cats = rng.choice(
        MERCHANT_CATEGORIES, n,
        p=normalize_probs([
            0.04,0.05,0.04,0.18,0.20,0.08,0.04,0.05,0.16,0.16
        ])
    )

    return pd.DataFrame({
        "amount": amounts.round(2),
        "hour": hours,
        "day_of_week": rng.integers(0, 7, n),
        "card_type": rng.choice(CARD_TYPES, n, p=[0.35, 0.30, 0.35]),
        "merchant_category": merchant_cats,
        "txn_count_1h": rng.integers(3, 15, n),
        "txn_count_24h": rng.integers(8, 40, n),
        "unique_merchants_24h": rng.integers(3, 12, n),
        "avg_txn_amount_30d": np.clip(
            rng.lognormal(3.4, 0.8, n), 5, 2000
        ).round(2),
        "days_since_first_txn": rng.integers(0, 400, n),
        "is_new_device": rng.choice([0, 1], n, p=[0.55, 0.45]),
        "ip_country_mismatch": rng.choice([0, 1], n, p=[0.60, 0.40]),
        "label": 1,
    })


# ---------- Feature Engineering ----------
def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    df["amount_log"] = np.log1p(df["amount"])

    df["amount_vs_avg_ratio"] = (
        df["amount"] / df["avg_txn_amount_30d"].replace(0, 1)
    ).round(4)

    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["is_night_txn"] = ((df["hour"] >= 22) | (df["hour"] <= 5)).astype(int)

    df["is_high_risk_merchant"] = df["merchant_category"].isin(
        HIGH_RISK_CATEGORIES
    ).astype(int)

    df = pd.get_dummies(
        df,
        columns=["card_type", "merchant_category"],
        dtype=int
    )

    return df


# ---------- Main ----------
def main():
    parser = argparse.ArgumentParser(description="Generate fraud detection dataset")
    parser.add_argument("--output-dir", default="data/raw")
    parser.add_argument("--n-samples", type=int, default=100_000)
    parser.add_argument("--fraud-rate", type=float, default=0.015)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)

    n_fraud = int(args.n_samples * args.fraud_rate)
    n_legit = args.n_samples - n_fraud

    logger.info(f"Generating {args.n_samples:,} transactions — fraud: {n_fraud:,}")

    legit = generate_legitimate_transactions(n_legit, rng)
    fraud = generate_fraud_transactions(n_fraud, rng)

    df = pd.concat([legit, fraud], ignore_index=True)
    df = df.sample(frac=1, random_state=args.seed).reset_index(drop=True)

    df["transaction_id"] = [f"txn_{i:07d}" for i in range(len(df))]

    df = add_derived_features(df)

    # Ensure consistent column order
    cols = ["transaction_id"] + [c for c in df.columns if c != "transaction_id"]
    df = df[cols]

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    out_path = Path(args.output_dir) / "transactions.parquet"

    try:
        df.to_parquet(out_path, index=False)
    except Exception:
        fallback = out_path.with_suffix(".csv")
        df.to_csv(fallback, index=False)
        logger.warning(f"Parquet failed. Saved CSV instead -> {fallback}")
        return

    logger.success(
        f"Dataset saved -> {out_path}  shape={df.shape}  fraud={df['label'].mean():.2%}"
    )


if __name__ == "__main__":
    main()