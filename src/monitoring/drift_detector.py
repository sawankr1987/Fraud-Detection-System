"""
Feature drift detection using Population Stability Index (PSI).
Alerts when feature distributions shift significantly from training.
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
from loguru import logger
from dataclasses import dataclass


@dataclass
class DriftReport:
    feature: str
    psi_score: float
    status: str  # "stable" | "warning" | "alert"
    n_buckets: int


PSI_WARNING = 0.10
PSI_ALERT = 0.20


def compute_psi(expected: np.ndarray, actual: np.ndarray, buckets: int = 10) -> float:
    """
    Population Stability Index.
    PSI < 0.10 → stable
    0.10–0.20  → slight shift (monitor)
    > 0.20     → significant drift (retrain)
    """
    eps = 1e-6
    breakpoints = np.percentile(expected, np.linspace(0, 100, buckets + 1))
    breakpoints[0] = -np.inf
    breakpoints[-1] = np.inf

    expected_counts = np.histogram(expected, bins=breakpoints)[0]
    actual_counts = np.histogram(actual, bins=breakpoints)[0]

    expected_pct = expected_counts / len(expected) + eps
    actual_pct = actual_counts / len(actual) + eps

    psi = np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct))
    return float(psi)


class DriftDetector:
    def __init__(self, threshold_warning: float = PSI_WARNING, threshold_alert: float = PSI_ALERT):
        self.threshold_warning = threshold_warning
        self.threshold_alert = threshold_alert
        self.reference_stats: Dict[str, np.ndarray] = {}

    def fit_reference(self, X: pd.DataFrame):
        """Store reference distributions from training data."""
        for col in X.select_dtypes(include=[np.number]).columns:
            self.reference_stats[col] = X[col].dropna().values
        logger.info(f"Reference distributions stored for {len(self.reference_stats)} features")

    def detect(self, X: pd.DataFrame) -> List[DriftReport]:
        reports = []
        for col, ref_vals in self.reference_stats.items():
            if col not in X.columns:
                continue
            curr_vals = X[col].dropna().values
            if len(curr_vals) < 50:
                continue
            psi = compute_psi(ref_vals, curr_vals)
            if psi >= self.threshold_alert:
                status = "alert"
            elif psi >= self.threshold_warning:
                status = "warning"
            else:
                status = "stable"
            reports.append(DriftReport(feature=col, psi_score=round(psi, 4), status=status, n_buckets=10))
        return reports

    def summary(self, reports: List[DriftReport]) -> pd.DataFrame:
        return pd.DataFrame([
            {"feature": r.feature, "psi": r.psi_score, "status": r.status}
            for r in sorted(reports, key=lambda x: -x.psi_score)
        ])
