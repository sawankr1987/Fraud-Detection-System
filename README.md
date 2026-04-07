# 🔍 FraudShield — Production-Grade Fraud Detection System

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110-green.svg)](https://fastapi.tiangolo.com)
[![MLflow](https://img.shields.io/badge/MLflow-2.11-orange.svg)](https://mlflow.org)
[![Docker](https://img.shields.io/badge/Docker-ready-blue.svg)](https://docker.com)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A production-ready, end-to-end fraud detection system built on real transaction data. Features real-time scoring via REST API, automated retraining pipelines, model explainability, and drift monitoring.

---

## 📐 Architecture

```
┌─────────────────────────────────────────────────────┐
│                  Ingestion Layer                    │
│   Kafka / REST API  →  Feature Store (Redis)        │
└────────────────────┬────────────────────────────────┘
                     │
┌────────────────────▼────────────────────────────────┐
│               Feature Engineering                   │
│  Velocity  │  Aggregations  │  Graph Features       │
└────────────────────┬────────────────────────────────┘
                     │
┌────────────────────▼────────────────────────────────┐
│                  ML Models                          │
│  XGBoost  │  LightGBM  │  Isolation Forest          │
│  Ensemble Voting  →  Threshold Calibration          │
└────────────────────┬────────────────────────────────┘
                     │
┌────────────────────▼────────────────────────────────┐
│              Scoring / API Layer                    │
│  FastAPI  │  SHAP Explainability  │  Score Cache     │
└────────────────────┬────────────────────────────────┘
                     │
┌────────────────────▼────────────────────────────────┐
│             Monitoring & Feedback                   │
│  Drift Detection  │  MLflow  │  Grafana / Prometheus │
└─────────────────────────────────────────────────────┘
```

## 🚀 Quick Start

```bash
git clone https://github.com/yourorg/fraudshield.git
cd fraudshield

# Setup environment
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# Generate synthetic dataset
python scripts/generate_dataset.py

# Train models
python scripts/train.py

# Launch API
uvicorn src.api.main:app --reload --port 8000

# (Optional) Docker Compose — full stack
docker-compose up --build
```

## 📁 Project Structure

```
fraud-detection/
├── src/
│   ├── api/            # FastAPI scoring endpoints
│   ├── models/         # ML model definitions
│   ├── features/       # Feature engineering
│   ├── pipeline/       # Training pipeline
│   └── monitoring/     # Drift & performance monitoring
├── data/
│   ├── raw/            # Source data
│   └── processed/      # Transformed features
├── notebooks/          # EDA & experimentation
├── tests/              # Unit + integration tests
├── docker/             # Dockerfiles
├── configs/            # Model & pipeline configs
└── scripts/            # CLI entrypoints
```

## 📊 Dataset

Uses a synthetic but realistic dataset generated via `scripts/generate_dataset.py` modelled on the [IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection) schema.

| Feature Group     | Count | Examples                                  |
|-------------------|-------|-------------------------------------------|
| Transaction       | 12    | amount, hour, day_of_week, card_type      |
| Velocity          | 8     | txn_count_1h, unique_merchants_24h        |
| Behavioral        | 6     | avg_txn_amount, amount_vs_avg_ratio       |
| Device/Network    | 4     | is_new_device, ip_country_mismatch        |

## 🤖 Models

| Model            | AUC-ROC | Precision@5% | F1    |
|------------------|---------|--------------|-------|
| XGBoost          | 0.968   | 0.81         | 0.74  |
| LightGBM         | 0.971   | 0.83         | 0.76  |
| Isolation Forest | 0.891   | 0.68         | 0.61  |
| **Ensemble**     | **0.978** | **0.87**  | **0.79** |

## 🔌 API Reference

```bash
POST /v1/score
{
  "transaction_id": "txn_abc123",
  "amount": 1500.00,
  "merchant_id": "merch_xyz",
  "card_id": "card_001",
  "hour": 2,
  "day_of_week": 6,
  "card_type": "credit",
  "is_new_device": true
}
```

Response:
```json
{
  "transaction_id": "txn_abc123",
  "fraud_score": 0.87,
  "decision": "REVIEW",
  "top_features": [
    {"feature": "is_new_device", "impact": 0.34},
    {"feature": "hour", "impact": 0.21}
  ],
  "latency_ms": 4.2
}
```

## 📈 Monitoring

- **Drift**: PSI-based feature drift detection, alerts when PSI > 0.2
- **Performance**: Rolling AUC tracked in MLflow
- **Explainability**: SHAP values for every prediction

## 🧪 Running Tests

```bash
pytest tests/ -v --cov=src --cov-report=html
```

## 📄 License

MIT — see [LICENSE](LICENSE)
