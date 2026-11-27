"""Phase 3 (Post-class): Locked Holdout Evaluation, Segment Analysis, Drift & Appeals SOP.

Strictly loads the locked In-class model (fraud_model_v1.joblib) and locked threshold tau*
(model_config.json) without refitting or re-tuning tau* on B_transactions_Post_class.csv.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from utils import (  # noqa: E402
    RANDOM_SEED,
    add_transaction_features,
    compute_expected_cost_vnd,
    compute_ks_drift,
    compute_psi,
    evaluate_predictions,
    save_json,
    set_global_seed,
)

PRE_PATH = ROOT_DIR / "B_transactions_Pre_class.csv"
IN_PATH = ROOT_DIR / "B_transactions_In_class.csv"
POST_PATH = ROOT_DIR / "B_transactions_Post_class.csv"
TABLES_DIR = ROOT_DIR / "outputs" / "tables"
FIGURES_DIR = ROOT_DIR / "outputs" / "figures"
MODELS_DIR = ROOT_DIR / "outputs" / "models"


def compute_segment_analysis(df_post: pd.DataFrame, y_score: np.ndarray, tau_star: float) -> pd.DataFrame:
    """Evaluate locked model across observational transaction segments (non-causal)."""
    work = df_post.copy()
    work["y_score"] = y_score
    work["y_pred"] = (y_score >= tau_star).astype(int)
    work["amount_bucket"] = pd.cut(
        work["amount_vnd"],
        bins=[-np.inf, 5_000_000, 15_000_000, np.inf],
        labels=["<=5M VND", "5M-15M VND", ">15M VND"],
    ).astype(str)

    segments = [
        ("night_tx", "0 (Day)", work["night_tx"] == 0),
        ("night_tx", "1 (Night)", work["night_tx"] == 1),
        ("new_payee", "0 (Existing)", work["new_payee"] == 0),
        ("new_payee", "1 (New Payee)", work["new_payee"] == 1),
        ("amount_bucket", "<=5M VND", work["amount_bucket"] == "<=5M VND"),
        ("amount_bucket", "5M-15M VND", work["amount_bucket"] == "5M-15M VND"),
        ("amount_bucket", ">15M VND", work["amount_bucket"] == ">15M VND"),
    ]

    rows = []
    for seg_col, seg_val, mask in segments:
        sub = work[mask]
        if len(sub) == 0:
            continue
        m = evaluate_predictions(
            sub["fraud_label"].to_numpy(),
            sub["y_score"].to_numpy(),
            threshold=tau_star,
            top_pct=0.10,
        )
        rows.append(
            {
                "segment_type": seg_col,
                "segment_value": seg_val,
                "n_tx": len(sub),
                "fraud_count": int(sub["fraud_label"].sum()),
                "fraud_rate": round(float(sub["fraud_label"].mean()), 4),
                "alerts": m["alerts"],
                "tp": m["tp"],
                "fp": m["fp"],
                "fn": m["fn"],
                "tn": m["tn"],
                "precision": m["precision"],
                "recall": m["recall"],
                "pr_auc": m["pr_auc"],
            }
        )
    return pd.DataFrame(rows)


def compute_temporal_drift(
    df_pre: pd.DataFrame,
    df_in: pd.DataFrame,
    df_post: pd.DataFrame,
    locked_pipe: object,
) -> pd.DataFrame:
    """Measure feature and predicted-score drift across Pre-class, In-class, and Post-class."""
    df_pre_f = add_transaction_features(df_pre)
    df_in_f = add_transaction_features(df_in)
    df_post_f = add_transaction_features(df_post)
    df_dev_f = pd.concat([df_pre_f, df_in_f], ignore_index=True)

    df_pre_f["pred_score"] = locked_pipe.predict_proba(df_pre_f)[:, 1]
    df_in_f["pred_score"] = locked_pipe.predict_proba(df_in_f)[:, 1]
    df_post_f["pred_score"] = locked_pipe.predict_proba(df_post_f)[:, 1]
    df_dev_f["pred_score"] = locked_pipe.predict_proba(df_dev_f)[:, 1]

    drift_cols = ["log_amount", "tx_count_1h", "night_tx", "new_payee", "risk_score", "pred_score"]
    comparisons = [
        ("Pre_class -> In_class", df_pre_f, df_in_f),
        ("Dev (Pre+In) -> Post_class", df_dev_f, df_post_f),
    ]

    rows = []
    for comp_name, ref_df, cur_df in comparisons:
        for col in drift_cols:
            psi = compute_psi(ref_df[col].to_numpy(), cur_df[col].to_numpy(), bins=5)
            ks_stat, ks_p = compute_ks_drift(ref_df[col].to_numpy(), cur_df[col].to_numpy())
            if psi >= 0.25 or ks_p < 0.01:
                status = "RETRAIN_TRIGGER"
            elif psi >= 0.10 or ks_p < 0.05:
                status = "INVESTIGATE"
            else:
                status = "STABLE"
            rows.append(
                {
                    "comparison": comp_name,
                    "feature": col,
                    "ref_mean": round(float(ref_df[col].mean()), 4),
                    "cur_mean": round(float(cur_df[col].mean()), 4),
                    "psi": round(psi, 4),
                    "ks_stat": round(ks_stat, 4),
                    "ks_p_value": round(ks_p, 6),
                    "status": status,
                }
            )
    return pd.DataFrame(rows)


def generate_postclass_figures(
    seg_df: pd.DataFrame,
    drift_df: pd.DataFrame,
    val_metrics: dict,
    post_metrics: dict,
) -> None:
    """Generate Post-class segment performance and temporal drift charts."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Validation vs Post-class comparison + Segment Recall/Precision
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))

    metric_names = ["pr_auc", "recall_at_top_10pct", "precision", "recall"]
    labels = ["PR-AUC", "Recall@10%", "Precision", "Recall"]
    val_vals = [val_metrics[m] for m in metric_names]
    post_vals = [post_metrics[m] for m in metric_names]
    x = np.arange(len(metric_names))
    w = 0.34
    axes[0].bar(x - w / 2, val_vals, w, label="In-class Val (n=40)", color="#2563eb")
    axes[0].bar(x + w / 2, post_vals, w, label="Post-class Holdout", color="#d97706")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylim(0, 1.12)
    axes[0].set_ylabel("Score")
    axes[0].set_title("Locked Model: In-class Val vs. Post-class Holdout")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(axis="y", alpha=0.25)

    seg_labels = seg_df["segment_type"] + ": " + seg_df["segment_value"]
    y_pos = np.arange(len(seg_df))
    axes[1].barh(y_pos - 0.18, seg_df["recall"], height=0.34, label="Recall", color="#059669")
    axes[1].barh(y_pos + 0.18, seg_df["precision"], height=0.34, label="Precision", color="#7c3aed")
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(seg_labels, fontsize=8.5)
    axes[1].set_xlim(0, 1.12)
    axes[1].set_xlabel("Score")
    axes[1].set_title("Post-class Segment Performance (Non-Causal)")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(axis="x", alpha=0.25)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "07_postclass_eval_and_segments.png", dpi=180)
    plt.close(fig)

    # 2. PSI Drift chart (Dev -> Post_class)
    dev_post = drift_df[drift_df["comparison"] == "Dev (Pre+In) -> Post_class"].copy()
    fig, ax = plt.subplots(figsize=(8.6, 4.5))
    colors = [
        "#dc2626" if s == "RETRAIN_TRIGGER" else ("#d97706" if s == "INVESTIGATE" else "#2563eb")
        for s in dev_post["status"]
    ]
    ax.bar(dev_post["feature"], dev_post["psi"], color=colors, alpha=0.88)
    ax.axhline(0.10, color="#d97706", linestyle="--", linewidth=1.2, label="Investigate (PSI=0.10)")
    ax.axhline(0.25, color="#dc2626", linestyle="--", linewidth=1.2, label="Retrain Trigger (PSI=0.25)")
    ax.set_ylabel("Population Stability Index (PSI)")
    ax.set_title("Feature & Score Drift: Development (Pre+In) vs. Post-class Holdout")
    ax.legend(fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "08_drift_psi_ks.png", dpi=180)
    plt.close(fig)


def main() -> None:
    set_global_seed(RANDOM_SEED)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    model_path = MODELS_DIR / "fraud_model_v1.joblib"
    config_path = MODELS_DIR / "model_config.json"
    if not model_path.exists() or not config_path.exists():
        raise FileNotFoundError("Locked In-class model/config not found. Run 02_inclass_modeling.py first.")

    locked_pipe = joblib.load(model_path)
    with config_path.open("r", encoding="utf-8") as f:
        model_config = json.load(f)

    tau_star = float(model_config["locked_threshold_tau"])
    val_metrics = model_config["validation_metrics"]

    df_pre = pd.read_csv(PRE_PATH)
    df_in = pd.read_csv(IN_PATH)
    df_post = pd.read_csv(POST_PATH)
    df_post_f = add_transaction_features(df_post)

    y_post = df_post_f["fraud_label"].to_numpy()
    post_scores = locked_pipe.predict_proba(df_post_f)[:, 1]

    post_metrics = evaluate_predictions(y_post, post_scores, threshold=tau_star, top_pct=0.10)
    post_metrics["expected_cost_vnd"] = compute_expected_cost_vnd(post_metrics["fp"], post_metrics["fn"])
    post_metrics["n_post"] = len(df_post_f)
    post_metrics["post_fraud_rate"] = round(float(df_post_f["fraud_label"].mean()), 4)
    post_metrics["delta_vs_val"] = {
        "pr_auc": round(post_metrics["pr_auc"] - val_metrics["pr_auc"], 4),
        "recall_at_top_10pct": round(
            post_metrics["recall_at_top_10pct"] - val_metrics["recall_at_top_10pct"], 4
        ),
        "precision": round(post_metrics["precision"] - val_metrics["precision"], 4),
        "recall": round(post_metrics["recall"] - val_metrics["recall"], 4),
    }
    save_json(post_metrics, TABLES_DIR / "03_postclass_metrics.json")

    seg_df = compute_segment_analysis(df_post_f, post_scores, tau_star)
    seg_df.to_csv(TABLES_DIR / "03_postclass_segments.csv", index=False)

    drift_df = compute_temporal_drift(df_pre, df_in, df_post, locked_pipe)
    drift_df.to_csv(TABLES_DIR / "03_drift_psi_ks.csv", index=False)

    appeals_sop = {
        "policy_id": "POL-FRAUD-APPEAL-v1.0",
        "model_version": model_config["model_version"],
        "locked_threshold_tau": tau_star,
        "intake_channels": ["In-app Dispute Button", "24/7 Hotline", "Branch Support"],
        "sla_targets": {
            "acknowledgement_minutes": 5,
            "tier1_human_review_minutes": 15,
            "tier2_escalation_hours": 4,
            "provisional_release_or_final_resolution_hours": 24,
        },
        "workflow_steps": [
            "1. Log customer appeal with tx_id, timestamp, model_version, tau*, risk_probability, and policy_id.",
            "2. Tier-1 analyst verifies out-of-band customer identity (OTP/biometric) and recent payee history.",
            "3. If confirmed legitimate (False Positive), release hold immediately and record FP_CONFIRMED label.",
            "4. Escalate ambiguous/high-value (>15M VND) disputes to Tier-2 Fraud Ops within 4 hours.",
            "5. Feed verified FP/FN labels back into offline retraining queue (never auto-whitelist without review).",
        ],
        "drift_governance": {
            "investigate_trigger": "PSI >= 0.10 or KS p-value < 0.05",
            "retrain_trigger": "PSI >= 0.25 or KS p-value < 0.01 or Validation/Holdout Recall drop > 0.10",
            "update_controls": "Shadow deployment >= 7 days, champion-challenger PR-AUC gate, instant rollback to fraud_model_v1.joblib.",
        },
    }
    save_json(appeals_sop, TABLES_DIR / "03_appeals_sop.json")

    generate_postclass_figures(seg_df, drift_df, val_metrics, post_metrics)
    print(f"Post-class metrics: {post_metrics}")


if __name__ == "__main__":
    main()
