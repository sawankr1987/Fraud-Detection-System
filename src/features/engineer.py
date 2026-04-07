"""
Feature engineering pipeline — works for both batch (training) and
real-time (single transaction) inference.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from typing import List


NUMERIC_FEATURES = [
    "amount", "hour", "day_of_week", "txn_count_1h", "txn_count_24h",
    "unique_merchants_24h", "avg_txn_amount_30d", "amount_vs_avg_ratio",
    "days_since_first_txn", "amount_log",
]
BINARY_FEATURES = [
    "is_new_device", "ip_country_mismatch",
    "is_weekend", "is_night_txn", "is_high_risk_merchant",
]
HIGH_RISK_MERCHANTS = {"wire_transfer", "atm_withdrawal", "electronics"}
CARD_TYPES = ["credit", "debit", "prepaid"]
MERCHANT_CATEGORIES = [
    "grocery", "gas_station", "restaurant", "online_retail",
    "electronics", "travel", "pharmacy", "entertainment",
    "atm_withdrawal", "wire_transfer"
]


class FraudFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Transforms raw transaction data into the ML feature matrix.
    Handles both batch DataFrames and single-transaction dicts.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if isinstance(X, dict):
            X = pd.DataFrame([X])
        df = X.copy()

        # Derived numeric features
        df["amount_log"] = np.log1p(df["amount"])
        df["amount_vs_avg_ratio"] = (
            df["amount"] / df.get("avg_txn_amount_30d", pd.Series([50.0] * len(df))).clip(lower=1)
        ).round(4)
        df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
        df["is_night_txn"] = ((df["hour"] >= 22) | (df["hour"] <= 5)).astype(int)

        # High-risk merchant flag
        if "merchant_category" in df.columns:
            df["is_high_risk_merchant"] = df["merchant_category"].isin(HIGH_RISK_MERCHANTS).astype(int)
        else:
            df["is_high_risk_merchant"] = 0

        # One-hot encoding for card_type
        for ct in CARD_TYPES:
            col = f"card_type_{ct}"
            if "card_type" in df.columns:
                df[col] = (df["card_type"] == ct).astype(int)
            else:
                df[col] = 0

        # One-hot encoding for merchant_category
        for mc in MERCHANT_CATEGORIES:
            col = f"merchant_category_{mc}"
            if "merchant_category" in df.columns:
                df[col] = (df["merchant_category"] == mc).astype(int)
            else:
                df[col] = 0

        return df[self.get_feature_names()]

    def get_feature_names(self) -> List[str]:
        card_cols = [f"card_type_{ct}" for ct in CARD_TYPES]
        merchant_cols = [f"merchant_category_{mc}" for mc in MERCHANT_CATEGORIES]
        return NUMERIC_FEATURES + BINARY_FEATURES + card_cols + merchant_cols
