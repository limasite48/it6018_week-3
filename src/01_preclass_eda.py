"""Phase 1 (Pre-class): EDA, Leakage Audit, Statistical Tests, and Baseline Modeling."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lightgbm import LGBMClassifier
from scipy import stats
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, precision_recall_curve, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils import resample

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from utils import (  # noqa: E402
    RANDOM_SEED,
    compute_expected_cost_vnd,
    evaluate_predictions,
    get_environment_versions,
    recall_at_budget,
    save_json,
    set_global_seed,
)

DATA_PATH = ROOT_DIR / "B_transactions_Pre_class.csv"
TABLES_DIR = ROOT_DIR / "outputs" / "tables"
FIGURES_DIR = ROOT_DIR / "outputs" / "figures"
MODELS_DIR = ROOT_DIR / "outputs" / "models"

RAW_NUMERIC_FEATURES = ["amount_vnd", "night_tx", "new_payee", "tx_count_1h", "risk_score"]
LOG_FEATURES_WITH_RISK = ["log_amount", "night_tx", "new_payee", "tx_count_1h", "risk_score"]
LOG_FEATURES_NO_RISK = ["log_amount", "night_tx", "new_payee", "tx_count_1h"]


def add_log_amount(df: pd.DataFrame) -> pd.DataFrame:
    """Return copy with log1p(amount_vnd) feature (row-level, zero leakage)."""
    out = df.copy()
    out["log_amount"] = np.log1p(out["amount_vnd"])
    return out


def run_eda_and_stats(df: pd.DataFrame) -> dict:
    """Compute summary stats, leakage diagnostics, VIF, and hypothesis tests."""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    n_rows, n_cols = df.shape
    fraud_count = int(df["fraud_label"].sum())
    fraud_rate = float(df["fraud_label"].mean())

    # Summary statistics overall and by fraud_label
    overall_stats = df[RAW_NUMERIC_FEATURES + ["log_amount", "fraud_label"]].describe().T
    overall_stats["skew"] = df[RAW_NUMERIC_FEATURES + ["log_amount", "fraud_label"]].skew()
    overall_stats.to_csv(TABLES_DIR / "01_eda_summary.csv")

    grouped_stats = df.groupby("fraud_label")[RAW_NUMERIC_FEATURES].agg(["mean", "median", "min", "max", "std"])
    grouped_stats.to_csv(TABLES_DIR / "01_eda_by_fraud_label.csv")

    # Correlations, Mann-Whitney U, and single-feature PR-AUC
    corr_rows = []
    for col in RAW_NUMERIC_FEATURES + ["log_amount"]:
        r, p_val = stats.pointbiserialr(df["fraud_label"], df[col])
        sp_r, sp_p = stats.spearmanr(df["fraud_label"], df[col])
        pos_vals = df.loc[df["fraud_label"] == 1, col]
        neg_vals = df.loc[df["fraud_label"] == 0, col]
        _, mw_p = stats.mannwhitneyu(pos_vals, neg_vals, alternative="two-sided")
        single_pr_auc = average_precision_score(df["fraud_label"], df[col])
        corr_rows.append(
            {
                "feature": col,
                "point_biserial_r": round(float(r), 4),
                "spearman_r": round(float(sp_r), 4),
                "mann_whitney_p": round(float(mw_p), 6),
                "single_feature_pr_auc": round(float(single_pr_auc), 4),
            }
        )
    corr_df = pd.DataFrame(corr_rows).sort_values("single_feature_pr_auc", ascending=False)
    corr_df.to_csv(TABLES_DIR / "01_feature_leakage_and_corr.csv", index=False)

    # VIF & R^2 multicollinearity check + Fisher exact tests for binary features
    vif_rows = []
    X_vif = df[LOG_FEATURES_WITH_RISK]
    for col in LOG_FEATURES_WITH_RISK:
        others = [c for c in LOG_FEATURES_WITH_RISK if c != col]
        reg = LinearRegression().fit(X_vif[others], X_vif[col])
        r2 = float(reg.score(X_vif[others], X_vif[col]))
        vif = float(1.0 / max(1e-9, 1.0 - r2))
        vif_rows.append({"feature": col, "r_squared": round(r2, 4), "vif": round(vif, 2)})
    pd.DataFrame(vif_rows).to_csv(TABLES_DIR / "01_vif_multicollinearity.csv", index=False)

    fisher_rows = []
    for col in ["night_tx", "new_payee"]:
        ct = pd.crosstab(df[col], df["fraud_label"]).reindex(index=[0, 1], columns=[0, 1], fill_value=0)
        a, b = int(ct.loc[0, 0]), int(ct.loc[0, 1])
        c, d = int(ct.loc[1, 0]), int(ct.loc[1, 1])
        _, p_fisher = stats.fisher_exact([[a, b], [c, d]])
        # Haldane-Anscombe corrected odds ratio
        or_haldane = ((d + 0.5) * (a + 0.5)) / ((c + 0.5) * (b + 0.5))
        fisher_rows.append(
            {
                "feature": col,
                "legit_0": a,
                "fraud_0": b,
                "legit_1": c,
                "fraud_1": d,
                "fraud_rate_when_1": round(d / max(1, c + d), 4),
                "fisher_p": round(float(p_fisher), 6),
                "haldane_or": round(float(or_haldane), 2),
            }
        )
    pd.DataFrame(fisher_rows).to_csv(TABLES_DIR / "01_binary_fisher_tests.csv", index=False)

    src_accounts = set(df["src_account"])
    dst_accounts = set(df["dst_account"])
    fraud_risk_min = float(df.loc[df["fraud_label"] == 1, "risk_score"].min())
    legit_risk_max = float(df.loc[df["fraud_label"] == 0, "risk_score"].max())

    return {
        "n_rows": n_rows,
        "n_cols": n_cols - 1,  # original CSV columns
        "fraud_count": fraud_count,
        "legit_count": n_rows - fraud_count,
        "fraud_rate": round(fraud_rate, 4),
        "missing_counts": {k: int(v) for k, v in df.drop(columns=["log_amount"]).isna().sum().items()},
        "duplicate_tx_ids": int(df["tx_id"].duplicated().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "unique_src_accounts": len(src_accounts),
        "unique_dst_accounts": len(dst_accounts),
        "unique_total_accounts": len(src_accounts | dst_accounts),
        "fraud_src_accounts": sorted(set(df.loc[df["fraud_label"] == 1, "src_account"])),
        "fraud_dst_accounts": sorted(set(df.loc[df["fraud_label"] == 1, "dst_account"])),
        "fraud_risk_score_min": fraud_risk_min,
        "legit_risk_score_max": legit_risk_max,
        "risk_score_perfectly_separates_preclass": fraud_risk_min > legit_risk_max,
    }


def generate_eda_plots(df: pd.DataFrame) -> None:
    """Create clean EDA plots without overlapping labels."""
    sns.set_theme(style="whitegrid", context="notebook")

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.5))
    palette = {0: "#4C72B0", 1: "#D95F02"}

    df_plot = df.copy()
    df_plot["amount_m_vnd"] = df_plot["amount_vnd"] / 1e6

    sns.histplot(
        data=df_plot,
        x="amount_m_vnd",
        hue="fraud_label",
        bins=15,
        kde=False,
        palette=palette,
        multiple="stack",
        ax=axes[0, 0],
    )
    axes[0, 0].set_title("Transaction Amount Distribution (Million VND)")
    axes[0, 0].set_xlabel("Amount (Million VND)")

    sns.boxplot(
        data=df_plot,
        x="fraud_label",
        y="risk_score",
        hue="fraud_label",
        palette=palette,
        legend=False,
        ax=axes[0, 1],
    )
    sns.stripplot(
        data=df_plot,
        x="fraud_label",
        y="risk_score",
        color="black",
        alpha=0.65,
        size=5,
        ax=axes[0, 1],
    )
    axes[0, 1].set_title("Risk Score by Fraud Label (Leakage Diagnostic)")
    axes[0, 1].set_xlabel("Fraud Label (0 = Legit, 1 = Fraud)")
    axes[0, 1].set_ylabel("Risk Score")

    sns.histplot(
        data=df_plot,
        x="tx_count_1h",
        hue="fraud_label",
        discrete=True,
        palette=palette,
        multiple="stack",
        ax=axes[1, 0],
    )
    axes[1, 0].set_title("1-Hour Transaction Velocity (tx_count_1h)")
    axes[1, 0].set_xlabel("Transactions in Last 1 Hour")

    seg = (
        df_plot.groupby(["night_tx", "new_payee"])["fraud_label"]
        .agg(["mean", "count"])
        .reset_index()
    )
    seg["segment"] = seg.apply(
        lambda r: f"Night={int(r['night_tx'])}\nNewPayee={int(r['new_payee'])}\n(n={int(r['count'])})",
        axis=1,
    )
    sns.barplot(data=seg, x="segment", y="mean", color="#D95F02", ax=axes[1, 1])
    axes[1, 1].set_title("Fraud Rate by Nighttime & New Payee Segments")
    axes[1, 1].set_xlabel("")
    axes[1, 1].set_ylabel("Fraud Rate")
    axes[1, 1].set_ylim(0, max(0.75, seg["mean"].max() + 0.12))
    axes[1, 1].tick_params(axis="x", labelsize=9)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "01_eda_distributions.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5.5))
    corr_matrix = df[RAW_NUMERIC_FEATURES + ["fraud_label"]].corr()
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        square=True,
        ax=ax,
    )
    ax.set_title("Feature Correlation Matrix (Pre-class, n=60)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "02_correlation_heatmap.png", dpi=160)
    plt.close(fig)


def build_models() -> dict[str, object]:
    """Instantiate Dummy floor, Logistic Regression baseline, and non-linear candidates."""
    return {
        "Dummy (Prior Baseline)": DummyClassifier(strategy="prior"),
        "LogisticRegression (Baseline, balanced)": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        class_weight="balanced",
                        random_state=RANDOM_SEED,
                        max_iter=1000,
                    ),
                ),
            ]
        ),
        "RandomForest (Non-linear, balanced)": RandomForestClassifier(
            n_estimators=200,
            max_depth=4,
            class_weight="balanced",
            random_state=RANDOM_SEED,
        ),
        "LightGBM (Non-linear, balanced)": LGBMClassifier(
            n_estimators=50,
            max_depth=3,
            num_leaves=7,
            min_child_samples=5,
            class_weight="balanced",
            random_state=RANDOM_SEED,
            verbose=-1,
        ),
    }


def run_modeling_and_ablation(df: pd.DataFrame) -> pd.DataFrame:
    """Run 40/20 split, 3x20 Repeated Stratified CV, amount ablation, and bootstrap CIs."""
    y = df["fraud_label"].to_numpy()
    indices = np.arange(len(df))

    train_idx, val_idx = train_test_split(
        indices,
        test_size=20,
        stratify=y,
        random_state=RANDOM_SEED,
    )

    feature_sets = {
        "with_risk_score": LOG_FEATURES_WITH_RISK,
        "without_risk_score": LOG_FEATURES_NO_RISK,
    }

    rskf = RepeatedStratifiedKFold(n_splits=3, n_repeats=20, random_state=RANDOM_SEED)
    results = []
    pr_curve_data = {}

    for fs_name, cols in feature_sets.items():
        X_train = df.iloc[train_idx][cols].to_numpy()
        y_train = y[train_idx]
        X_val = df.iloc[val_idx][cols].to_numpy()
        y_val = y[val_idx]
        X_all = df[cols].to_numpy()

        for model_name, model in build_models().items():
            model.fit(X_train, y_train)
            val_scores = model.predict_proba(X_val)[:, 1]
            val_metrics = evaluate_predictions(y_val, val_scores, threshold=0.50, top_pct=0.10)
            val_cost = compute_expected_cost_vnd(val_metrics["fp"], val_metrics["fn"])

            # Repeated 3-fold x 20 = 60 folds
            fold_pr_aucs = []
            fold_recalls_10 = []
            for tr_i, te_i in rskf.split(X_all, y):
                fm = build_models()[model_name]
                fm.fit(X_all[tr_i], y[tr_i])
                fs = fm.predict_proba(X_all[te_i])[:, 1]
                fold_pr_aucs.append(average_precision_score(y[te_i], fs))
                fold_recalls_10.append(recall_at_budget(y[te_i], fs, top_pct=0.10))

            results.append(
                {
                    "feature_set": fs_name,
                    "model": model_name,
                    "val_pr_auc": val_metrics["pr_auc"],
                    "val_roc_auc": val_metrics["roc_auc"],
                    "val_recall_at_10pct": val_metrics["recall_at_top_10pct"],
                    "val_precision": val_metrics["precision"],
                    "val_recall": val_metrics["recall"],
                    "val_f1": val_metrics["f1"],
                    "val_tp": val_metrics["tp"],
                    "val_fp": val_metrics["fp"],
                    "val_fn": val_metrics["fn"],
                    "val_tn": val_metrics["tn"],
                    "val_alerts": val_metrics["alerts"],
                    "val_expected_cost_vnd": val_cost,
                    "cv60_pr_auc_mean": round(float(np.mean(fold_pr_aucs)), 4),
                    "cv60_pr_auc_std": round(float(np.std(fold_pr_aucs)), 4),
                    "cv60_recall10_mean": round(float(np.mean(fold_recalls_10)), 4),
                }
            )

            if fs_name == "without_risk_score":
                pr_curve_data[model_name] = (y_val, val_scores, val_metrics["pr_auc"])

    results_df = pd.DataFrame(results)
    results_df.to_csv(TABLES_DIR / "01_baseline_model_comparison.csv", index=False)

    # Amount ablation: raw amount_vnd vs log1p(amount_vnd) + 50M VND extrapolation test
    ablation_rows = []
    # Typical legitimate profile (night=0, new_payee=0, tx_count_1h=2, risk_score=35.0) at 50M VND
    for amt_col in ["amount_vnd", "log_amount"]:
        cols = [amt_col, "night_tx", "new_payee", "tx_count_1h", "risk_score"]
        X_ab = df[cols].to_numpy()
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(class_weight="balanced", random_state=RANDOM_SEED, max_iter=1000)),
            ]
        )
        fold_ll, fold_pr = [], []
        for tr_i, te_i in rskf.split(X_ab, y):
            pipe.fit(X_ab[tr_i], y[tr_i])
            p_te = pipe.predict_proba(X_ab[te_i])[:, 1]
            fold_pr.append(average_precision_score(y[te_i], p_te))
            fold_ll.append(log_loss(y[te_i], p_te, labels=[0, 1]))
        pipe.fit(X_ab, y)
        amt_50m = 50_000_000.0 if amt_col == "amount_vnd" else float(np.log1p(50_000_000.0))
        prob_50m = float(pipe.predict_proba(np.array([[amt_50m, 0, 0, 2, 35.0]]))[:, 1][0])
        ablation_rows.append(
            {
                "amount_representation": amt_col,
                "cv60_pr_auc_mean": round(float(np.mean(fold_pr)), 4),
                "cv60_log_loss_mean": round(float(np.mean(fold_ll)), 4),
                "cv60_log_loss_std": round(float(np.std(fold_ll)), 4),
                "prob_legit_profile_at_50m_vnd": round(prob_50m, 4),
            }
        )
    pd.DataFrame(ablation_rows).to_csv(TABLES_DIR / "01_amount_ablation.csv", index=False)

    # Bootstrap 95% CI for LogisticRegression coefficients (with and without risk_score)
    boot_coefs_with = []
    boot_coefs_no = []
    X_w = df[LOG_FEATURES_WITH_RISK].to_numpy()
    X_n = df[LOG_FEATURES_NO_RISK].to_numpy()
    for i in range(500):
        Xb, yb = resample(X_w, y, stratify=y, random_state=RANDOM_SEED + i)
        p_w = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(class_weight="balanced", random_state=RANDOM_SEED, max_iter=1000)),
            ]
        ).fit(Xb, yb)
        boot_coefs_with.append(p_w.named_steps["clf"].coef_[0])

        Xb_n, yb_n = resample(X_n, y, stratify=y, random_state=RANDOM_SEED + i)
        p_n = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(class_weight="balanced", random_state=RANDOM_SEED, max_iter=1000)),
            ]
        ).fit(Xb_n, yb_n)
        boot_coefs_no.append(p_n.named_steps["clf"].coef_[0])

    # Full-fit coefficients + bootstrap CIs
    full_w = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(class_weight="balanced", random_state=RANDOM_SEED, max_iter=1000)),
        ]
    ).fit(X_w, y)
    full_n = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(class_weight="balanced", random_state=RANDOM_SEED, max_iter=1000)),
        ]
    ).fit(X_n, y)

    boot_arr_w = np.array(boot_coefs_with)
    ci_rows = []
    for idx, feat in enumerate(LOG_FEATURES_WITH_RISK):
        coef = float(full_w.named_steps["clf"].coef_[0][idx])
        lo, hi = np.percentile(boot_arr_w[:, idx], [2.5, 97.5])
        coef_no = (
            round(float(full_n.named_steps["clf"].coef_[0][idx]), 4)
            if feat in LOG_FEATURES_NO_RISK
            else None
        )
        ci_rows.append(
            {
                "feature": feat,
                "coef_with_risk": round(coef, 4),
                "odds_ratio_per_1sd": round(float(np.exp(coef)), 2),
                "ci95_low": round(float(lo), 4),
                "ci95_high": round(float(hi), 4),
                "coef_without_risk": coef_no,
            }
        )
    pd.DataFrame(ci_rows).to_csv(TABLES_DIR / "01_logistic_bootstrap_ci.csv", index=False)

    # Plot PR curve with explicit annotation explaining right-angle overlap
    fig, ax = plt.subplots(figsize=(8.0, 5.6))
    styles = {
        "Dummy (Prior Baseline)": {"color": "#6b7280", "linestyle": "--", "linewidth": 1.8},
        "LogisticRegression (Baseline, balanced)": {"color": "#1d4ed8", "linestyle": "-", "linewidth": 3.0},
        "RandomForest (Non-linear, balanced)": {"color": "#d97706", "linestyle": "-.", "linewidth": 2.4},
        "LightGBM (Non-linear, balanced)": {"color": "#16a34a", "linestyle": ":", "linewidth": 2.4},
    }
    for model_name, (yv, ys, pr_val) in pr_curve_data.items():
        prec, rec, _ = precision_recall_curve(yv, ys)
        st = styles[model_name]
        ax.plot(
            rec,
            prec,
            marker="o",
            markersize=4,
            label=f"{model_name} (PR-AUC={pr_val:.3f})",
            **st,
        )

    ax.annotate(
        "All 3 ML models rank both fraud cases\nabove all 18 legit cases (PR-AUC = 1.000),\n"
        "so curves overlap along top-right edges.",
        xy=(0.98, 0.99),
        xytext=(0.38, 0.72),
        arrowprops={"arrowstyle": "->", "color": "#374151", "lw": 1.2},
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#f9fafb", "edgecolor": "#d1d5db"},
    )
    ax.set_title("Validation Precision-Recall Curve (Excluding risk_score, n_val=20)")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(-0.03, 1.05)
    ax.set_ylim(0.0, 1.07)
    ax.legend(loc="lower left", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "03_baseline_pr_curve.png", dpi=160)
    plt.close(fig)

    save_json(
        {
            "train_size": int(len(train_idx)),
            "train_positives": int(y[train_idx].sum()),
            "train_fraud_rate": round(float(y[train_idx].mean()), 4),
            "val_size": int(len(val_idx)),
            "val_positives": int(y[val_idx].sum()),
            "val_fraud_rate": round(float(y[val_idx].mean()), 4),
            "cv_folds": 60,
            "bootstrap_iterations": 500,
            "environment": get_environment_versions(),
        },
        MODELS_DIR / "01_preclass_metadata.json",
    )

    return results_df


def main() -> None:
    set_global_seed(RANDOM_SEED)
    raw_df = pd.read_csv(DATA_PATH)
    df = add_log_amount(raw_df)
    eda_summary = run_eda_and_stats(df)
    save_json(eda_summary, TABLES_DIR / "01_eda_diagnostics.json")
    generate_eda_plots(df)
    results_df = run_modeling_and_ablation(df)
    print("=== Pre-class Model Comparison (60-fold Repeated CV + Val) ===")
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()
