"""
FraudShield FastAPI Scoring Service
Endpoints: POST /v1/score, GET /v1/health, GET /v1/metrics
"""
import time
import os
from pathlib import Path
from typing import Optional, List
from loguru import logger

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from starlette.responses import Response

# ---- Pydantic Schemas -------------------------------------------------------

class TransactionRequest(BaseModel):
    transaction_id: str
    amount: float = Field(..., gt=0)
    merchant_id: str
    card_id: str
    hour: int = Field(..., ge=0, le=23)
    day_of_week: int = Field(..., ge=0, le=6)
    card_type: str = Field(..., pattern="^(credit|debit|prepaid)$")
    merchant_category: Optional[str] = "online_retail"
    txn_count_1h: int = Field(default=0, ge=0)
    txn_count_24h: int = Field(default=0, ge=0)
    unique_merchants_24h: int = Field(default=1, ge=0)
    avg_txn_amount_30d: float = Field(default=50.0, gt=0)
    days_since_first_txn: int = Field(default=365, ge=0)
    is_new_device: int = Field(default=0, ge=0, le=1)
    ip_country_mismatch: int = Field(default=0, ge=0, le=1)

    model_config = {"json_schema_extra": {"example": {
        "transaction_id": "txn_0012345",
        "amount": 1500.00, "merchant_id": "merch_abc",
        "card_id": "card_001", "hour": 2, "day_of_week": 6,
        "card_type": "credit", "merchant_category": "electronics",
        "txn_count_1h": 5, "txn_count_24h": 15,
        "unique_merchants_24h": 4, "avg_txn_amount_30d": 85.0,
        "days_since_first_txn": 45, "is_new_device": 1,
        "ip_country_mismatch": 1,
    }}}


class FeatureImpact(BaseModel):
    feature: str
    impact: float


class ScoreResponse(BaseModel):
    transaction_id: str
    fraud_score: float
    decision: str
    top_features: List[FeatureImpact]
    model_version: str
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    version: str


# ---- Prometheus Metrics -----------------------------------------------------
REQUEST_COUNT = Counter("fraudshield_requests_total", "Total scoring requests", ["decision"])
REQUEST_LATENCY = Histogram("fraudshield_latency_seconds", "Scoring latency")
FRAUD_SCORE_HIST = Histogram("fraudshield_fraud_score", "Fraud score distribution",
                              buckets=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])

# ---- App Initialization -----------------------------------------------------
app = FastAPI(
    title="FraudShield API",
    description="Production-grade real-time fraud detection scoring service",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_DIR = os.getenv("MODEL_DIR", "models/")
_model = None
_engineer = None
MODEL_VERSION = "1.0.0"


def load_model():
    global _model, _engineer
    model_path = Path(MODEL_DIR)
    if not (model_path / "ensemble.pkl").exists():
        logger.warning("Model not found — running in MOCK mode")
        return False
    try:
        _model = joblib.load(model_path / "ensemble.pkl")
        _engineer = joblib.load(model_path / "feature_engineer.pkl")
        logger.info(f"Model loaded from {MODEL_DIR}")
        return True
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        return False


@app.on_event("startup")
async def startup_event():
    load_model()


# ---- Endpoints --------------------------------------------------------------

@app.get("/v1/health", response_model=HealthResponse, tags=["System"])
async def health():
    return HealthResponse(
        status="ok",
        model_loaded=_model is not None,
        version=MODEL_VERSION,
    )


@app.get("/v1/metrics", tags=["System"])
async def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/v1/score", response_model=ScoreResponse, tags=["Scoring"])
async def score_transaction(request: TransactionRequest):
    t0 = time.perf_counter()

    txn_dict = request.model_dump()
    txn_id = txn_dict.pop("transaction_id")
    # Remove non-feature fields
    for key in ("merchant_id", "card_id"):
        txn_dict.pop(key, None)

    if _model is None or _engineer is None:
        # Mock mode for demo/testing
        fraud_score = float(np.random.beta(2, 10))
        decision = "ALLOW"
        top_features = [{"feature": "amount", "impact": 0.3},
                        {"feature": "hour", "impact": 0.2}]
    else:
        X = _engineer.transform(txn_dict)
        fraud_score = float(_model.predict_proba(X)[0])
        decision = _model.decision(fraud_score)
        top_features = _model.explain(X)

    latency_ms = (time.perf_counter() - t0) * 1000

    REQUEST_COUNT.labels(decision=decision).inc()
    REQUEST_LATENCY.observe(latency_ms / 1000)
    FRAUD_SCORE_HIST.observe(fraud_score)

    logger.info(f"txn={txn_id} score={fraud_score:.4f} decision={decision} latency={latency_ms:.1f}ms")

    return ScoreResponse(
        transaction_id=txn_id,
        fraud_score=round(fraud_score, 4),
        decision=decision,
        top_features=[FeatureImpact(**f) for f in top_features],
        model_version=MODEL_VERSION,
        latency_ms=round(latency_ms, 2),
    )
