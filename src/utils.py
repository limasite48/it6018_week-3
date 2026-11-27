"""Shared utilities for IT6018 Labwork Week 03 (Assignment B: Fraud Detection)."""

from __future__ import annotations

import json
import platform
import random
import sys
from pathlib import Path
from typing import Any

import lightgbm
import matplotlib
import networkx as nx
import numpy as np
import pandas as pd
import scipy
from scipy import stats
import seaborn
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

RANDOM_SEED = 42


def set_global_seed(seed: int = RANDOM_SEED) -> None:
    """Set deterministic seeds for Python and NumPy."""
    random.seed(seed)
    np.random.seed(seed)


def get_environment_versions() -> dict[str, str]:
    """Return Python and core ML library versions for reproducibility logging."""
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "scikit-learn": sklearn.__version__,
        "lightgbm": lightgbm.__version__,
        "networkx": nx.__version__,
        "matplotlib": matplotlib.__version__,
        "seaborn": seaborn.__version__,
        "random_seed": str(RANDOM_SEED),
    }


def save_json(data: dict[str, Any], path: Path) -> None:
    """Write dictionary to JSON with parent directory creation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def recall_at_budget(y_true: np.ndarray, y_score: np.ndarray, top_pct: float = 0.10) -> float:
    """Compute recall when investigating only the top `top_pct` highest-scored transactions."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    n_total = len(y_true)
    total_pos = int(y_true.sum())
    if n_total == 0 or total_pos == 0:
        return 0.0
    k = max(1, int(np.ceil(n_total * top_pct)))
    top_idx = np.argsort(y_score)[::-1][:k]
    return float(y_true[top_idx].sum() / total_pos)


def evaluate_predictions(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float = 0.50,
    top_pct: float = 0.10,
) -> dict[str, Any]:
    """Compute ranking metrics, thresholded metrics, and confusion matrix counts."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    y_pred = (y_score >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    pr_auc = float(average_precision_score(y_true, y_score)) if y_true.sum() > 0 else 0.0
    roc_auc = (
        float(roc_auc_score(y_true, y_score))
        if len(np.unique(y_true)) > 1
        else 0.0
    )

    return {
        "pr_auc": round(pr_auc, 4),
        "roc_auc": round(roc_auc, 4),
        "recall_at_top_10pct": round(recall_at_budget(y_true, y_score, top_pct=top_pct), 4),
        "threshold": round(float(threshold), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "alerts": int(fp + tp),
    }


def compute_expected_cost_vnd(
    fp: int,
    fn: int,
    cost_fp_vnd: float = 150_000.0,
    cost_fn_vnd: float = 15_000_000.0,
) -> float:
    """Compute total operational + fraud loss in VND under assumed unit costs."""
    return float(fp * cost_fp_vnd + fn * cost_fn_vnd)


def add_transaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add row-level transaction features with zero look-ahead bias."""
    out = df.copy()
    out["log_amount"] = np.log1p(out["amount_vnd"])
    out["amount_per_tx_1h"] = out["amount_vnd"] / np.maximum(out["tx_count_1h"], 1)
    out["night_x_new_payee"] = out["night_tx"] * out["new_payee"]
    return out


NETWORK_FEATURE_COLS = [
    "src_out_degree",
    "dst_in_degree",
    "src_unique_counterparties",
    "dst_unique_counterparties",
    "dst_hist_fraud_rate",
    "high_risk_flow_count",
]


class TrainingGraphFeatureTransformer(BaseEstimator, TransformerMixin):
    """Leakage-free directed graph feature extractor fit strictly on training folds.

    Note: High centrality/degree in a payment graph does NOT inherently imply
    illicit activity (legitimate merchants, payrolls, and hubs also have high degree).
    """

    def __init__(self, feature_cols: list[str] | None = None, smoothing: float = 5.0) -> None:
        self.feature_cols = feature_cols
        self.smoothing = smoothing

    def fit(self, X: pd.DataFrame, y: np.ndarray | pd.Series | None = None) -> TrainingGraphFeatureTransformer:
        if y is None:
            raise ValueError("TrainingGraphFeatureTransformer requires training labels y during fit.")

        y_arr = np.asarray(y, dtype=float)
        self.prior_fraud_rate_ = float(y_arr.mean()) if len(y_arr) > 0 else 0.0

        graph = nx.DiGraph()
        dst_total: dict[str, int] = {}
        dst_fraud: dict[str, float] = {}

        for (_, row), label in zip(X.iterrows(), y_arr):
            src = str(row["src_account"])
            dst = str(row["dst_account"])
            if graph.has_edge(src, dst):
                graph[src][dst]["tx_count"] += 1
                graph[src][dst]["fraud_count"] += float(label)
            else:
                graph.add_edge(src, dst, tx_count=1, fraud_count=float(label))

            dst_total[dst] = dst_total.get(dst, 0) + 1
            dst_fraud[dst] = dst_fraud.get(dst, 0.0) + float(label)

        self.src_out_degree_ = {
            node: sum(data["tx_count"] for _, _, data in graph.out_edges(node, data=True))
            for node in graph.nodes
        }
        self.dst_in_degree_ = {
            node: sum(data["tx_count"] for _, _, data in graph.in_edges(node, data=True))
            for node in graph.nodes
        }
        self.src_unique_counterparties_ = {node: int(graph.out_degree(node)) for node in graph.nodes}
        self.dst_unique_counterparties_ = {node: int(graph.in_degree(node)) for node in graph.nodes}
        self.dst_hist_fraud_rate_ = {
            dst: (dst_fraud[dst] + self.smoothing * self.prior_fraud_rate_) / (dst_total[dst] + self.smoothing)
            for dst in dst_total
        }
        self.high_risk_flow_count_ = {dst: int(dst_fraud[dst]) for dst in dst_total}
        self.output_cols_ = list(self.feature_cols) if self.feature_cols is not None else list(X.columns)
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        df = X.copy()
        src_series = df["src_account"].astype(str)
        dst_series = df["dst_account"].astype(str)

        df["src_out_degree"] = src_series.map(self.src_out_degree_).fillna(0.0)
        df["dst_in_degree"] = dst_series.map(self.dst_in_degree_).fillna(0.0)
        df["src_unique_counterparties"] = src_series.map(self.src_unique_counterparties_).fillna(0.0)
        df["dst_unique_counterparties"] = dst_series.map(self.dst_unique_counterparties_).fillna(0.0)
        df["dst_hist_fraud_rate"] = dst_series.map(self.dst_hist_fraud_rate_).fillna(self.prior_fraud_rate_)
        df["high_risk_flow_count"] = dst_series.map(self.high_risk_flow_count_).fillna(0.0)

        return df[self.output_cols_].to_numpy(dtype=float)


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 5) -> float:
    """Compute Population Stability Index (PSI) using quantile bins from expected."""
    exp = np.asarray(expected, dtype=float)
    act = np.asarray(actual, dtype=float)
    if len(exp) == 0 or len(act) == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(exp, quantiles))
    if len(edges) < 2:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(exp, bins=edges)
    act_counts, _ = np.histogram(act, bins=edges)

    eps = 1e-4
    exp_pct = np.clip(exp_counts / max(len(exp), 1), eps, None)
    act_pct = np.clip(act_counts / max(len(act), 1), eps, None)
    exp_pct = exp_pct / exp_pct.sum()
    act_pct = act_pct / act_pct.sum()

    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def compute_ks_drift(expected: np.ndarray, actual: np.ndarray) -> tuple[float, float]:
    """Compute two-sample Kolmogorov-Smirnov statistic and p-value."""
    res = stats.ks_2samp(np.asarray(expected, dtype=float), np.asarray(actual, dtype=float))
    return float(res.statistic), float(res.pvalue)
