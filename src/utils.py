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
import networkx
import numpy as np
import pandas as pd
import scipy
import seaborn
import sklearn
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
        "networkx": networkx.__version__,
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
