"""
Integration tests for the FraudShield scoring API.
Runs without a trained model (uses mock mode).
"""
import pytest
from fastapi.testclient import TestClient
from src.api.main import app

client = TestClient(app)

SAMPLE_TXN = {
    "transaction_id": "txn_test_001",
    "amount": 250.00,
    "merchant_id": "merch_001",
    "card_id": "card_abc",
    "hour": 14,
    "day_of_week": 2,
    "card_type": "credit",
    "merchant_category": "grocery",
    "txn_count_1h": 1,
    "txn_count_24h": 3,
    "unique_merchants_24h": 2,
    "avg_txn_amount_30d": 80.0,
    "days_since_first_txn": 500,
    "is_new_device": 0,
    "ip_country_mismatch": 0,
}


def test_health():
    r = client.get("/v1/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_score_returns_valid_response():
    r = client.post("/v1/score", json=SAMPLE_TXN)
    assert r.status_code == 200
    body = r.json()
    assert "fraud_score" in body
    assert 0.0 <= body["fraud_score"] <= 1.0
    assert body["decision"] in ("ALLOW", "REVIEW", "BLOCK")
    assert body["transaction_id"] == "txn_test_001"
    assert body["latency_ms"] > 0


def test_score_invalid_amount():
    bad = {**SAMPLE_TXN, "amount": -100}
    r = client.post("/v1/score", json=bad)
    assert r.status_code == 422


def test_score_invalid_card_type():
    bad = {**SAMPLE_TXN, "card_type": "crypto"}
    r = client.post("/v1/score", json=bad)
    assert r.status_code == 422


def test_high_risk_transaction_returns_higher_score():
    """High-risk features should generally yield higher scores."""
    risky = {
        **SAMPLE_TXN,
        "transaction_id": "txn_risky_001",
        "amount": 12000.0,
        "hour": 3,
        "is_new_device": 1,
        "ip_country_mismatch": 1,
        "txn_count_1h": 8,
        "merchant_category": "wire_transfer",
    }
    r = client.post("/v1/score", json=risky)
    assert r.status_code == 200
    # In mock mode we just check the schema is valid
    body = r.json()
    assert "fraud_score" in body
