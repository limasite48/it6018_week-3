"""Phase 2 (In-class): Feature Engineering, Network Signals, Ablation, and Threshold Locking.

Strictly combines ONLY B_transactions_Pre_class.csv + B_transactions_In_class.csv (120 rows).
Never accesses B_transactions_Post_class.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from utils import (  # noqa: E402
    NETWORK_FEATURE_COLS,
    RANDOM_SEED,
    TrainingGraphFeatureTransformer,
    add_transaction_features,
    compute_expected_cost_vnd,
    evaluate_predictions,
    get_environment_versions,
    recall_at_budget,
    save_json,
    set_global_seed,
)

PRE_PATH = ROOT_DIR / "B_transactions_Pre_class.csv"
IN_PATH = ROOT_DIR / "B_transactions_In_class.csv"
TABLES_DIR = ROOT_DIR / "outputs" / "tables"
FIGURES_DIR = ROOT_DIR / "outputs" / "figures"
MODELS_DIR = ROOT_DIR / "outputs" / "models"

BASE_FEATURES = ["log_amount", "night_tx", "new_payee", "tx_count_1h"]
TX_FEATURES = BASE_FEATURES + ["amount_per_tx_1h", "night_x_new_payee"]
NETWORK_FEATURES = TX_FEATURES + NETWORK_FEATURE_COLS
LEAKAGE_REF_FEATURES = NETWORK_FEATURES + ["risk_score"]

FEATURE_TIERS = [
    ("Base", BASE_FEATURES),
    ("+TxFeatures", TX_FEATURES),
    ("+Network", NETWORK_FEATURES),
    ("+RiskScore (Leakage Ref)", LEAKAGE_REF_FEATURES),
]


def load_inclass_dev_data() -> pd.DataFrame:
    """Load and combine Pre-class and In-class datasets (120 rows total)."""
    df_pre = pd.read_csv(PRE_PATH)
    df_in = pd.read_csv(IN_PATH)
    df_pre["period"] = "pre_class"
    df_in["period"] = "in_class"
    combined = pd.concat([df_pre, df_in], ignore_index=True)
    assert combined["tx_id"].is_unique, "Duplicate tx_id found when combining Pre-class and In-class."
    return add_transaction_features(combined)


def build_pipeline(model_name: str, feature_cols: list[str]) -> Pipeline:
    """Construct a leakage-free sklearn Pipeline with per-fold graph transformer."""
    if model_name == "DummyPrior":
        clf = DummyClassifier(strategy="prior")
    elif model_name == "LogisticRegression":
        clf = LogisticRegression(class_weight="balanced", random_state=RANDOM_SEED, max_iter=1000)
    elif model_name == "RandomForest":
        clf = RandomForestClassifier(
            n_estimators=200, max_depth=4, class_weight="balanced", random_state=RANDOM_SEED
        )
    elif model_name == "LightGBM":
        clf = LGBMClassifier(
            n_estimators=100,
            max_depth=3,
            num_leaves=7,
            min_child_samples=5,
            class_weight="balanced",
            random_state=RANDOM_SEED,
            verbose=-1,
        )
    else:
        raise ValueError(f"Unknown model_name: {model_name}")

    return Pipeline(
        [
            ("graph", TrainingGraphFeatureTransformer(feature_cols=feature_cols, smoothing=5.0)),
            ("scaler", StandardScaler()),
            ("clf", clf),
        ]
    )


def run_cv_ablation(df_train: pd.DataFrame) -> tuple[pd.DataFrame, dict[tuple[str, str], np.ndarray]]:
    """Run Repeated Stratified 5-fold x 10 CV across feature tiers and models."""
    y_train = df_train["fraud_label"].to_numpy()
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=RANDOM_SEED)

    rows = []
    oof_scores: dict[tuple[str, str], np.ndarray] = {}
    model_names = ["DummyPrior", "LogisticRegression", "RandomForest", "LightGBM"]

    for tier_name, feat_cols in FEATURE_TIERS:
        for model_name in model_names:
            if model_name == "DummyPrior" and tier_name != "Base":
                continue

            fold_pr_aucs = []
            fold_recalls = []
            oof_sum = np.zeros(len(df_train), dtype=float)
            oof_cnt = np.zeros(len(df_train), dtype=int)

            for tr_idx, va_idx in rskf.split(df_train, y_train):
                pipe = build_pipeline(model_name, feat_cols)
                pipe.fit(df_train.iloc[tr_idx], y_train[tr_idx])
                probs = pipe.predict_proba(df_train.iloc[va_idx])[:, 1]
                fold_pr_aucs.append(float(average_precision_score(y_train[va_idx], probs)))
                fold_recalls.append(recall_at_budget(y_train[va_idx], probs, top_pct=0.10))
                oof_sum[va_idx] += probs
                oof_cnt[va_idx] += 1

            oof_avg = oof_sum / np.maximum(oof_cnt, 1)
            oof_scores[(tier_name, model_name)] = oof_avg
            rows.append(
                {
                    "tier": tier_name,
                    "model": model_name,
                    "n_features": len(feat_cols),
                    "cv_pr_auc_mean": round(float(np.mean(fold_pr_aucs)), 4),
                    "cv_pr_auc_std": round(float(np.std(fold_pr_aucs)), 4),
                    "cv_recall_top10_mean": round(float(np.mean(fold_recalls)), 4),
                    "cv_recall_top10_std": round(float(np.std(fold_recalls)), 4),
                    "oof_pr_auc": round(float(average_precision_score(y_train, oof_avg)), 4),
                    "oof_recall_top10": round(recall_at_budget(y_train, oof_avg, top_pct=0.10), 4),
                }
            )

    ablation_df = pd.DataFrame(rows)
    return ablation_df, oof_scores


def build_training_network_summary(df_train: pd.DataFrame) -> pd.DataFrame:
    """Summarize account-level directed graph centrality & fraud flow strictly on training fold."""
    graph = nx.DiGraph()
    for _, row in df_train.iterrows():
        src, dst = str(row["src_account"]), str(row["dst_account"])
        lbl = int(row["fraud_label"])
        if graph.has_edge(src, dst):
            graph[src][dst]["tx_count"] += 1
            graph[src][dst]["fraud_count"] += lbl
        else:
            graph.add_edge(src, dst, tx_count=1, fraud_count=lbl)

    records = []
    for node in sorted(graph.nodes):
        out_tx = sum(d["tx_count"] for _, _, d in graph.out_edges(node, data=True))
        in_tx = sum(d["tx_count"] for _, _, d in graph.in_edges(node, data=True))
        out_fraud = sum(d["fraud_count"] for _, _, d in graph.out_edges(node, data=True))
        in_fraud = sum(d["fraud_count"] for _, _, d in graph.in_edges(node, data=True))
        records.append(
            {
                "account": node,
                "out_tx_count": int(out_tx),
                "in_tx_count": int(in_tx),
                "total_tx_count": int(out_tx + in_tx),
                "unique_out_counterparties": int(graph.out_degree(node)),
                "unique_in_counterparties": int(graph.in_degree(node)),
                "out_fraud_flows": int(out_fraud),
                "in_fraud_flows": int(in_fraud),
            }
        )
    return pd.DataFrame(records).sort_values("total_tx_count", ascending=False)


def generate_figures(
    ablation_df: pd.DataFrame,
    df_train: pd.DataFrame,
    sensitivity_df: pd.DataFrame,
) -> None:
    """Create In-class ablation, network graph, and threshold trade-off figures."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Ablation PR-AUC bar chart
    plot_df = ablation_df[ablation_df["model"] != "DummyPrior"].copy()
    fig, ax = plt.subplots(figsize=(9, 4.8))
    tiers = [t for t, _ in FEATURE_TIERS]
    models = ["LogisticRegression", "RandomForest", "LightGBM"]
    x = np.arange(len(tiers))
    width = 0.25
    for idx, m in enumerate(models):
        sub = plot_df[plot_df["model"] == m].set_index("tier").reindex(tiers)
        ax.bar(x + (idx - 1) * width, sub["cv_pr_auc_mean"], width, label=m, alpha=0.9)
    ax.axhline(
        y=float(df_train["fraud_label"].mean()),
        color="gray",
        linestyle="--",
        linewidth=1.2,
        label="Prior Baseline",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(tiers)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Mean CV PR-AUC (5x10 Stratified)")
    ax.set_title("In-class Feature Ablation & Model Comparison (80-row Training Set)")
    ax.legend(frameon=True, fontsize=9)
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "04_inclass_ablation_pr.png", dpi=180)
    plt.close(fig)

    # 2. Training-fold directed network graph
    graph = nx.DiGraph()
    for _, row in df_train.iterrows():
        src, dst = str(row["src_account"]), str(row["dst_account"])
        lbl = int(row["fraud_label"])
        if graph.has_edge(src, dst):
            graph[src][dst]["tx_count"] += 1
            graph[src][dst]["fraud_count"] += lbl
        else:
            graph.add_edge(src, dst, tx_count=1, fraud_count=lbl)

    fig, ax = plt.subplots(figsize=(9.5, 6.0))
    pos = nx.spring_layout(graph, seed=RANDOM_SEED, k=0.65)
    node_sizes = [180 + 70 * (graph.in_degree(n) + graph.out_degree(n)) for n in graph.nodes]
    fraud_nodes = {
        dst
        for _, dst, d in graph.edges(data=True)
        if d["fraud_count"] > 0
    }
    node_colors = ["#dc2626" if n in fraud_nodes else "#2563eb" for n in graph.nodes]
    edge_colors = ["#dc2626" if d["fraud_count"] > 0 else "#94a3b8" for _, _, d in graph.edges(data=True)]
    edge_widths = [2.2 if d["fraud_count"] > 0 else 0.9 for _, _, d in graph.edges(data=True)]

    nx.draw_networkx_nodes(graph, pos, node_size=node_sizes, node_color=node_colors, alpha=0.85, ax=ax)
    nx.draw_networkx_edges(
        graph, pos, edge_color=edge_colors, width=edge_widths, arrows=True, arrowsize=10, alpha=0.75, ax=ax
    )
    nx.draw_networkx_labels(graph, pos, font_size=7, font_color="#111827", ax=ax)
    ax.set_title(
        "Training-Fold Payment Network (Red = Fraud-Linked Flow; High Centrality != Illicit Activity)",
        fontsize=10.5,
    )
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "05_inclass_network_graph.png", dpi=180)
    plt.close(fig)

    # 3. Threshold / Alert Budget trade-off
    fig, ax1 = plt.subplots(figsize=(8.2, 4.6))
    budgets = sensitivity_df["alert_budget_pct"].astype(str) + "%"
    ax1.plot(budgets, sensitivity_df["recall"], marker="o", color="#1d4ed8", linewidth=2, label="Recall")
    ax1.plot(budgets, sensitivity_df["precision"], marker="s", color="#059669", linewidth=2, label="Precision")
    ax1.set_xlabel("Daily Alert Capacity Budget (% of Transactions)")
    ax1.set_ylabel("Precision / Recall")
    ax1.set_ylim(-0.05, 1.08)
    ax1.grid(alpha=0.25)

    ax2 = ax1.twinx()
    ax2.bar(
        budgets,
        sensitivity_df["expected_cost_vnd"] / 1e6,
        alpha=0.22,
        color="#dc2626",
        width=0.4,
        label="Expected Cost (M VND)",
    )
    ax2.set_ylabel("Expected Cost (Million VND)")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8.5)
    ax1.set_title("Validation Trade-off: Alert Budget vs. Recall, Precision & Expected Cost")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "06_inclass_threshold_tradeoff.png", dpi=180)
    plt.close(fig)


def main() -> None:
    set_global_seed(RANDOM_SEED)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_inclass_dev_data()
    idx = np.arange(len(df))
    y = df["fraud_label"].to_numpy()

    train_idx, val_idx = train_test_split(idx, test_size=40, stratify=y, random_state=RANDOM_SEED)
    df_train = df.iloc[train_idx].reset_index(drop=True)
    df_val = df.iloc[val_idx].reset_index(drop=True)

    # 1. Run CV ablation on 80-row training set
    ablation_df, oof_scores = run_cv_ablation(df_train)
    ablation_df.to_csv(TABLES_DIR / "02_inclass_ablation.csv", index=False)

    # 2. Select best non-risk_score model (prefer +Network tier if tied or higher)
    candidates = ablation_df[
        (ablation_df["model"] != "DummyPrior") & (~ablation_df["tier"].str.contains("Leakage"))
    ].copy()
    # Tie-breaker: prefer +Network, then higher cv_pr_auc_mean, then higher cv_recall_top10_mean
    tier_priority = {"+Network": 3, "+TxFeatures": 2, "Base": 1}
    model_priority = {"LogisticRegression": 3, "RandomForest": 2, "LightGBM": 1}
    candidates["tier_rank"] = candidates["tier"].map(tier_priority)
    candidates["model_rank"] = candidates["model"].map(model_priority)
    best_row = candidates.sort_values(
        by=["cv_pr_auc_mean", "cv_recall_top10_mean", "tier_rank", "model_rank"],
        ascending=[False, False, False, False],
    ).iloc[0]

    best_tier = str(best_row["tier"])
    best_model_name = str(best_row["model"])
    best_features = dict(FEATURE_TIERS)[best_tier]

    # 3. Calibrate operating threshold tau* from training CV OOF scores at Top 10% (90th percentile)
    best_oof = oof_scores[(best_tier, best_model_name)]
    tau_star = float(np.quantile(best_oof, 0.90))

    # 4. Fit locked model on full 80-row training set and evaluate on 40-row validation set
    locked_pipe = build_pipeline(best_model_name, best_features)
    locked_pipe.fit(df_train, df_train["fraud_label"].to_numpy())

    val_scores = locked_pipe.predict_proba(df_val)[:, 1]
    y_val = df_val["fraud_label"].to_numpy()

    # Evaluate all models on validation set in +Network tier for comparison table
    val_comp_rows = []
    for m_name in ["DummyPrior", "LogisticRegression", "RandomForest", "LightGBM"]:
        pipe_m = build_pipeline(m_name, NETWORK_FEATURES)
        pipe_m.fit(df_train, df_train["fraud_label"].to_numpy())
        scores_m = pipe_m.predict_proba(df_val)[:, 1]
        oof_m = oof_scores[("Base" if m_name == "DummyPrior" else "+Network", m_name)]
        tau_m = float(np.quantile(oof_m, 0.90))
        metrics_m = evaluate_predictions(y_val, scores_m, threshold=tau_m, top_pct=0.10)
        metrics_m["model"] = m_name
        metrics_m["tier"] = "Base" if m_name == "DummyPrior" else "+Network"
        metrics_m["expected_cost_vnd"] = compute_expected_cost_vnd(metrics_m["fp"], metrics_m["fn"])
        val_comp_rows.append(metrics_m)
    val_comp_df = pd.DataFrame(val_comp_rows)
    val_comp_df.to_csv(TABLES_DIR / "02_inclass_model_comparison.csv", index=False)

    # 5. Threshold sensitivity across alert budgets (5%, 10%, 15%, 20%)
    sensitivity_rows = []
    for pct in [5, 10, 15, 20]:
        tau_b = float(np.quantile(best_oof, 1.0 - pct / 100.0))
        m_b = evaluate_predictions(y_val, val_scores, threshold=tau_b, top_pct=pct / 100.0)
        m_b["alert_budget_pct"] = pct
        m_b["fp_review_load_pct"] = round(100.0 * m_b["fp"] / len(df_val), 2)
        m_b["expected_cost_vnd"] = compute_expected_cost_vnd(m_b["fp"], m_b["fn"])
        sensitivity_rows.append(m_b)
    sensitivity_df = pd.DataFrame(sensitivity_rows)
    sensitivity_df.to_csv(TABLES_DIR / "02_inclass_threshold_sensitivity.csv", index=False)

    # 6. Network summary strictly on training fold
    net_summary_df = build_training_network_summary(df_train)
    net_summary_df.to_csv(TABLES_DIR / "02_inclass_network_summary.csv", index=False)

    # 7. Save locked model, config, validation metrics, and operational SLAs
    locked_val_metrics = evaluate_predictions(y_val, val_scores, threshold=tau_star, top_pct=0.10)
    locked_val_metrics["expected_cost_vnd"] = compute_expected_cost_vnd(
        locked_val_metrics["fp"], locked_val_metrics["fn"]
    )
    locked_val_metrics["n_train"] = len(df_train)
    locked_val_metrics["n_val"] = len(df_val)
    locked_val_metrics["train_fraud_rate"] = round(float(df_train["fraud_label"].mean()), 4)
    locked_val_metrics["val_fraud_rate"] = round(float(df_val["fraud_label"].mean()), 4)
    save_json(locked_val_metrics, TABLES_DIR / "02_inclass_val_metrics.json")

    operational_slas = {
        "scoring_latency_p99_ms": 150,
        "scoring_latency_p95_ms": 80,
        "held_transaction_auto_release_minutes": 15,
        "tier1_investigator_response_sla_minutes": 10,
        "tier2_escalation_sla_hours": 4,
        "daily_alert_capacity_pct": 10.0,
        "audit_log_retention_years": 7,
        "audit_log_required_fields": [
            "tx_id",
            "timestamp_utc",
            "model_version",
            "locked_threshold_tau",
            "risk_probability",
            "decision_tier",
            "policy_id",
            "analyst_id",
        ],
    }
    save_json(operational_slas, TABLES_DIR / "02_operational_slas.json")

    model_path = MODELS_DIR / "fraud_model_v1.joblib"
    joblib.dump(locked_pipe, model_path)

    model_config = {
        "model_version": "fraud_model_v1",
        "selected_model": best_model_name,
        "selected_tier": best_tier,
        "features": best_features,
        "risk_score_excluded": True,
        "risk_score_exclusion_reason": "Pre-class VIF=43.68 (R^2=0.9771) and upstream leakage risk.",
        "locked_threshold_tau": round(tau_star, 6),
        "threshold_calibration_rule": "90th percentile (Top 10% daily alert budget) of training 5x10 CV OOF scores",
        "train_rows": len(df_train),
        "val_rows": len(df_val),
        "validation_metrics": locked_val_metrics,
        "operational_slas": operational_slas,
        "environment_versions": get_environment_versions(),
    }
    save_json(model_config, MODELS_DIR / "model_config.json")

    generate_figures(ablation_df, df_train, sensitivity_df)
    print(f"Locked model: {best_model_name} ({best_tier}), tau*={tau_star:.4f}")
    print(f"Validation metrics: {locked_val_metrics}")


if __name__ == "__main__":
    main()
