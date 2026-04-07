"""Unit tests for feature engineering."""
import pytest
import numpy as np
import pandas as pd
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.features.engineer import FraudFeatureEngineer


def sample_transaction():
    return {
        "amount": 500.0,
        "hour": 14,
        "day_of_week": 2,
        "card_type": "credit",
        "merchant_category": "grocery",
        "txn_count_1h": 1,
        "txn_count_24h": 3,
        "unique_merchants_24h": 2,
        "avg_txn_amount_30d": 80.0,
        "days_since_first_txn": 365,
        "is_new_device": 0,
        "ip_country_mismatch": 0,
    }


def test_transform_single_dict():
    eng = FraudFeatureEngineer()
    result = eng.transform(sample_transaction())
    assert isinstance(result, pd.DataFrame)
    assert len(result) == 1
    assert "amount_log" in result.columns
    assert "is_weekend" in result.columns
    assert "amount_vs_avg_ratio" in result.columns


def test_amount_log_is_correct():
    eng = FraudFeatureEngineer()
    txn = sample_transaction()
    result = eng.transform(txn)
    expected = np.log1p(500.0)
    assert abs(result["amount_log"].iloc[0] - expected) < 1e-6


def test_night_transaction_flag():
    eng = FraudFeatureEngineer()
    txn_night = {**sample_transaction(), "hour": 3}
    txn_day = {**sample_transaction(), "hour": 12}
    r_night = eng.transform(txn_night)
    r_day = eng.transform(txn_day)
    assert r_night["is_night_txn"].iloc[0] == 1
    assert r_day["is_night_txn"].iloc[0] == 0


def test_high_risk_merchant_flag():
    eng = FraudFeatureEngineer()
    risky = {**sample_transaction(), "merchant_category": "wire_transfer"}
    normal = {**sample_transaction(), "merchant_category": "grocery"}
    assert eng.transform(risky)["is_high_risk_merchant"].iloc[0] == 1
    assert eng.transform(normal)["is_high_risk_merchant"].iloc[0] == 0


def test_batch_transform():
    eng = FraudFeatureEngineer()
    df = pd.DataFrame([sample_transaction()] * 100)
    result = eng.transform(df)
    assert result.shape[0] == 100
    assert result.isnull().sum().sum() == 0
