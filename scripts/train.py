"""
Training pipeline: load data, split, engineer features, train ensemble, evaluate, log to MLflow.
"""
import argparse
import yaml
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from pathlib import Path
from loguru import logger
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    classification_report, confusion_matrix
)

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.features.engineer import FraudFeatureEngineer
from src.models.ensemble import FraudEnsemble


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_parquet(path)
    logger.info(f"Loaded {len(df):,} rows | fraud={df['label'].mean():.2%}")
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/model_config.yaml")
    parser.add_argument("--data", default="data/raw/transactions.parquet")
    parser.add_argument("--model-dir", default="models/")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    df = load_data(args.data)

    # Feature engineering
    engineer = FraudFeatureEngineer()
    X = engineer.fit_transform(df)
    y = df["label"].values

    # Temporal-aware split (last 20% as validation)
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.10, stratify=y, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.15, stratify=y_temp, random_state=42
    )
    logger.info(f"Split — train:{len(X_train):,} val:{len(X_val):,} test:{len(X_test):,}")

    mlflow.set_experiment("fraudshield")
    with mlflow.start_run(run_name="ensemble_v1"):
        mlflow.log_params({
            "n_train": len(X_train),
            "fraud_rate": float(y_train.mean()),
            "xgb_n_estimators": config["models"]["xgboost"]["n_estimators"],
            "lgb_n_estimators": config["models"]["lightgbm"]["n_estimators"],
        })

        # Train
        model = FraudEnsemble(config)
        model.fit(X_train, y_train, X_val, y_val)

        # Evaluate on test set
        scores = model.predict_proba(X_test)
        auc = roc_auc_score(y_test, scores)
        ap = average_precision_score(y_test, scores)
        preds = (scores >= config["ensemble"]["threshold"]).astype(int)

        logger.info(f"Test AUC-ROC:  {auc:.4f}")
        logger.info(f"Test Avg Prec: {ap:.4f}")
        logger.info("\n" + classification_report(y_test, preds, target_names=["legit", "fraud"]))

        mlflow.log_metrics({"auc_roc": auc, "avg_precision": ap})

        # Save
        model.save(args.model_dir)
        import joblib
        joblib.dump(engineer, Path(args.model_dir) / "feature_engineer.pkl")
        mlflow.log_artifacts(args.model_dir, artifact_path="model")

    logger.success("Training complete!")


if __name__ == "__main__":
    main()
