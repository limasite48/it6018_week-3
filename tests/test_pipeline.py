"""Automated tests for Phase 1 (Pre-class) pipeline, leakage prevention, and reproducibility."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from utils import (  # noqa: E402
    RANDOM_SEED,
    TrainingGraphFeatureTransformer,
    add_transaction_features,
    compute_psi,
    evaluate_predictions,
    recall_at_budget,
)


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
        ROOT_DIR / "outputs" / "models" / "fraud_model_v1.joblib",
        ROOT_DIR / "outputs" / "models" / "model_config.json",
        ROOT_DIR / "outputs" / "tables" / "02_inclass_ablation.csv",
        ROOT_DIR / "outputs" / "tables" / "02_inclass_model_comparison.csv",
        ROOT_DIR / "outputs" / "tables" / "02_inclass_threshold_sensitivity.csv",
        ROOT_DIR / "outputs" / "tables" / "02_inclass_network_summary.csv",
        ROOT_DIR / "outputs" / "tables" / "02_inclass_val_metrics.json",
        ROOT_DIR / "outputs" / "tables" / "02_operational_slas.json",
        ROOT_DIR / "outputs" / "figures" / "04_inclass_ablation_pr.png",
        ROOT_DIR / "outputs" / "figures" / "05_inclass_network_graph.png",
        ROOT_DIR / "outputs" / "figures" / "06_inclass_threshold_tradeoff.png",
        ROOT_DIR / "outputs" / "tables" / "03_postclass_metrics.json",
        ROOT_DIR / "outputs" / "tables" / "03_postclass_segments.csv",
        ROOT_DIR / "outputs" / "tables" / "03_drift_psi_ks.csv",
        ROOT_DIR / "outputs" / "tables" / "03_appeals_sop.json",
        ROOT_DIR / "outputs" / "figures" / "07_postclass_eval_and_segments.png",
        ROOT_DIR / "outputs" / "figures" / "08_drift_psi_ks.png",
    ]
    for path in expected_files:
        assert path.exists() and path.stat().st_size > 0, f"Missing or empty output: {path}"


def test_inclass_combined_dataset_integrity() -> None:
    df_pre = pd.read_csv(ROOT_DIR / "B_transactions_Pre_class.csv")
    df_in = pd.read_csv(ROOT_DIR / "B_transactions_In_class.csv")
    combined = pd.concat([df_pre, df_in], ignore_index=True)
    assert combined.shape == (120, 9)
    assert combined["tx_id"].is_unique
    assert combined.isna().sum().sum() == 0


def test_graph_transformer_zero_leakage() -> None:
    df_train = add_transaction_features(pd.read_csv(ROOT_DIR / "B_transactions_Pre_class.csv"))
    df_val = pd.DataFrame(
        [
            {
                "tx_id": "TX_UNSEEN_1",
                "src_account": "UNSEEN_SRC",
                "dst_account": "UNSEEN_DST",
                "amount_vnd": 1_000_000.0,
                "night_tx": 0,
                "new_payee": 0,
                "tx_count_1h": 1,
                "risk_score": 10.0,
                "fraud_label": 1,
            }
        ]
    )
    df_val = add_transaction_features(df_val)
    cols = ["log_amount", "src_out_degree", "dst_in_degree", "dst_hist_fraud_rate", "high_risk_flow_count"]
    transformer = TrainingGraphFeatureTransformer(feature_cols=cols, smoothing=5.0)
    transformer.fit(df_train, df_train["fraud_label"].to_numpy())
    out = transformer.transform(df_val)
    assert out.shape == (1, len(cols))
    # Unseen accounts must get 0 degree/flow and training prior fraud rate (0.10)
    assert np.isclose(out[0, 1], 0.0)
    assert np.isclose(out[0, 2], 0.0)
    assert np.isclose(out[0, 3], df_train["fraud_label"].mean())
    assert np.isclose(out[0, 4], 0.0)


def test_locked_model_and_postclass_consistency() -> None:
    model_path = ROOT_DIR / "outputs" / "models" / "fraud_model_v1.joblib"
    config_path = ROOT_DIR / "outputs" / "models" / "model_config.json"
    locked_pipe = joblib.load(model_path)
    with config_path.open("r", encoding="utf-8") as f:
        cfg = json.load(f)

    assert cfg["risk_score_excluded"] is True
    assert "risk_score" not in cfg["features"]
    assert 0.0 < cfg["locked_threshold_tau"] < 1.0

    df_post = add_transaction_features(pd.read_csv(ROOT_DIR / "B_transactions_Post_class.csv"))
    scores_1 = locked_pipe.predict_proba(df_post)[:, 1]
    scores_2 = locked_pipe.predict_proba(df_post)[:, 1]
    assert np.allclose(scores_1, scores_2)
    assert compute_psi(scores_1, scores_1) == 0.0
