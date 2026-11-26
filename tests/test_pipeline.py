"""Automated tests for Phase 1 (Pre-class) pipeline, leakage prevention, and reproducibility."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from utils import RANDOM_SEED, evaluate_predictions, recall_at_budget  # noqa: E402


def test_preclass_dataset_integrity() -> None:
    df = pd.read_csv(ROOT_DIR / "B_transactions_Pre_class.csv")
    assert df.shape == (60, 9)
    expected_cols = {
        "tx_id",
        "src_account",
        "dst_account",
        "amount_vnd",
        "night_tx",
        "new_payee",
        "tx_count_1h",
        "risk_score",
        "fraud_label",
    }
    assert set(df.columns) == expected_cols
    assert df.isna().sum().sum() == 0
    assert df["tx_id"].is_unique
    assert df["fraud_label"].sum() == 6
    assert np.isclose(df["fraud_label"].mean(), 0.10)


def test_split_preserves_prevalence_and_no_overlap() -> None:
    df = pd.read_csv(ROOT_DIR / "B_transactions_Pre_class.csv")
    y = df["fraud_label"].to_numpy()
    idx = np.arange(len(df))
    train_idx, val_idx = train_test_split(idx, test_size=20, stratify=y, random_state=RANDOM_SEED)

    assert len(set(train_idx) & set(val_idx)) == 0
    assert len(train_idx) == 40
    assert len(val_idx) == 20
    assert np.isclose(y[train_idx].mean(), 0.10)
    assert np.isclose(y[val_idx].mean(), 0.10)


def test_reproducibility_and_metrics() -> None:
    df = pd.read_csv(ROOT_DIR / "B_transactions_Pre_class.csv")
    cols = ["amount_vnd", "night_tx", "new_payee", "tx_count_1h"]
    X = df[cols].to_numpy()
    y = df["fraud_label"].to_numpy()

    def fit_predict() -> np.ndarray:
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(class_weight="balanced", random_state=RANDOM_SEED, max_iter=1000)),
            ]
        )
        pipe.fit(X[:40], y[:40])
        return pipe.predict_proba(X[40:])[:, 1]

    p1 = fit_predict()
    p2 = fit_predict()
    assert np.allclose(p1, p2)

    # Check metric helper on deterministic toy input
    y_true = np.array([1, 0, 0, 0, 1, 0, 0, 0, 0, 0])
    y_score = np.array([0.9, 0.8, 0.2, 0.1, 0.7, 0.1, 0.1, 0.1, 0.1, 0.1])
    assert recall_at_budget(y_true, y_score, top_pct=0.10) == 0.5
    metrics = evaluate_predictions(y_true, y_score, threshold=0.50, top_pct=0.10)
    assert metrics["tp"] == 2
    assert metrics["fp"] == 1
    assert metrics["fn"] == 0
    assert metrics["tn"] == 7


def test_generated_outputs_exist() -> None:
    expected_files = [
        ROOT_DIR / "outputs" / "tables" / "01_eda_summary.csv",
        ROOT_DIR / "outputs" / "tables" / "01_eda_by_fraud_label.csv",
        ROOT_DIR / "outputs" / "tables" / "01_feature_leakage_and_corr.csv",
        ROOT_DIR / "outputs" / "tables" / "01_baseline_model_comparison.csv",
        ROOT_DIR / "outputs" / "tables" / "01_vif_multicollinearity.csv",
        ROOT_DIR / "outputs" / "tables" / "01_binary_fisher_tests.csv",
        ROOT_DIR / "outputs" / "tables" / "01_amount_ablation.csv",
        ROOT_DIR / "outputs" / "tables" / "01_logistic_bootstrap_ci.csv",
        ROOT_DIR / "outputs" / "tables" / "01_eda_diagnostics.json",
        ROOT_DIR / "outputs" / "figures" / "01_eda_distributions.png",
        ROOT_DIR / "outputs" / "figures" / "02_correlation_heatmap.png",
        ROOT_DIR / "outputs" / "figures" / "03_baseline_pr_curve.png",
        ROOT_DIR / "outputs" / "models" / "01_preclass_metadata.json",
    ]
    for path in expected_files:
        assert path.exists() and path.stat().st_size > 0, f"Missing or empty output: {path}"
