# IT6018 – Global FinTech | Labwork Week 03 (Task B: Detecting Fraudulent Transactions)

**Group:** N08 | **Course:** IT6018 – Financial Technology and Global Economy (HUST)  
**Task:** B – *Ranking and Detecting Fraudulent Transactions in a Rare-Label Environment*

---

## 1. Overview: Source Code, Datasets & Interaction

This repository implements an end-to-end, leakage-free machine learning pipeline for fraudulent transaction detection across three progressive stages (**Pre-class**, **In-class**, and **Post-class**):

```text
  B_transactions_Pre_class.csv (60 rows, 6 frauds)
        │
        ▼  [src/01_preclass_eda.py]  ──► EDA, VIF/Leakage Audit, Baseline CV
        │
  B_transactions_In_class.csv (60 rows, 7 frauds)
        │
        ▼  [src/02_inclass_modeling.py] ──► Combine (120 rows) → 80/40 Stratified Split
        │                                   → Row & Training-Only Graph Features
        │                                   → Ablation & Lock Model + tau* (0.4066)
        ▼
  outputs/models/fraud_model_v1.joblib + model_config.json (LOCKED)
        │
        ├──► [src/03_postclass_eval.py] ──► Score B_transactions_Post_class.csv (30 rows)
        │                                   (No refit / No threshold re-tuning)
        │                                   → Segment Analysis, PSI/KS Drift, Appeals SOP
        │
        └──► [src/demo_score.py]        ──► Manual Single-Transaction Scoring Demo
```

### Datasets (9 columns, 0 missing values)
All three CSV files share the same schema (`tx_id`, `src_account`, `dst_account`, `amount_vnd`, `night_tx`, `new_payee`, `tx_count_1h`, `risk_score`, `fraud_label`) and **must be preserved untouched**:

| Dataset | Rows | Frauds | Fraud Rate | Role in Labwork |
| :--- | :---: | :---: | :---: | :--- |
| `B_transactions_Pre_class.csv` | 60 | 6 | 10.00% | **Pre-class:** EDA, statistical tests, `risk_score` leakage/VIF audit, `log1p(amount_vnd)` ablation, and baseline modeling. |
| `B_transactions_In_class.csv` | 60 | 7 | 11.67% | **In-class:** Combined with Pre-class (120 rows total, 13 frauds = 10.83%) and split 80/40 stratified for feature/network engineering, ablation, and locking the model & threshold $\tau^*$. |
| `B_transactions_Post_class.csv` | 30 | 3 | 10.00% | **Post-class:** Strict holdout set simulating unseen production traffic. Never accessed during In-class development; scored once with the locked model and $\tau^*$ to measure generalization, segment behavior, and drift. |

---

## 2. File & Folder Index

| Path | Purpose |
| :--- | :--- |
| `labwork-requirements.md` | Official assignment specification (General protocols, Pre-class, In-class, Post-class, report rubric). |
| `HANDOFF_IN_CLASS_POST_CLASS.md` | Technical handover document from Pre-class to In-class & Post-class. |
| `B_transactions_*.csv` | Original Pre-class, In-class, and Post-class datasets (read-only). |
| `src/utils.py` | Shared utilities: `RANDOM_SEED = 42`, `add_transaction_features()`, leakage-free `TrainingGraphFeatureTransformer`, `evaluate_predictions()`, `recall_at_budget()`, `compute_expected_cost_vnd()`, `compute_psi()`, `compute_ks_drift()`. |
| `src/01_preclass_eda.py` | **Phase 1:** EDA, Mann–Whitney U, Fisher's exact test, VIF multicollinearity audit, `log1p` ablation, 60-fold CV, and 500× bootstrap CIs. |
| `src/02_inclass_modeling.py` | **Phase 2:** 80/40 stratified split, 5×10 Repeated Stratified CV ablation (`Base` → `+TxFeatures` → `+Network` → `+RiskScore`), threshold calibration ($\tau^* = 0.4066$), operational SLAs, and model locking. |
| `src/03_postclass_eval.py` | **Phase 3:** Locked holdout evaluation on Post-class, non-causal segment analysis, PSI/KS temporal drift monitoring, and false-positive appeals SOP. |
| `src/demo_score.py` | **Manual Demo:** Interactive / CLI script to score a single transaction using the locked `fraud_model_v1.joblib` and `model_config.json`. |
| `tests/test_pipeline.py` | Automated `pytest` suite (7 tests) verifying dataset integrity, zero-leakage graph transformation, deterministic scoring, locked config consistency, and output artifacts. |
| `outputs/models/` | Saved Pre-class metadata (`01_preclass_metadata.json`), locked In-class pipeline (`fraud_model_v1.joblib`), and locked configuration (`model_config.json`). |
| `outputs/tables/` | Generated CSV and JSON diagnostics, ablation tables, threshold sensitivity, SLAs, segment metrics, drift PSI/KS results, and appeals SOP. |
| `outputs/figures/` | Generated PNG plots (`01_eda_distributions.png` through `08_drift_psi_ks.png`). |
| `report/` | Vietnamese academic HTML/PDF reports: `Pre_class_Report_VI.html`, `In_class_Report_VI.html`, `Post_class_Report_VI.html`, and combined `Labwork_Week03_Report_VI.html`. |

---

## 3. Environment Setup & Running the Manual Demo

### Prerequisites
- **Python:** `3.14.6` (verified environment)
- **Core Packages:** `pandas`, `numpy`, `scikit-learn`, `lightgbm`, `networkx`, `scipy`, `matplotlib`, `seaborn`, `joblib`, `pytest`

Install dependencies if needed:
```powershell
pip install pandas numpy scikit-learn lightgbm networkx scipy matplotlib seaborn joblib pytest
```

### Running the Full Pipeline & Tests
Run each stage sequentially from the project root (`week-3/`):
```powershell
# 1. Pre-class EDA & baseline
python src/01_preclass_eda.py

# 2. In-class modeling, ablation & lock model + tau*
python src/02_inclass_modeling.py

# 3. Post-class holdout evaluation & drift analysis
python src/03_postclass_eval.py

# 4. Run automated verification suite (7/7 tests)
python -m pytest -v tests/test_pipeline.py
```

### Running the Manual Scoring Demo
Ensure `outputs/models/fraud_model_v1.joblib` and `outputs/models/model_config.json` exist (generated by `02_inclass_modeling.py`).

**Option A — Interactive Mode** (prompts for each transaction field):
```powershell
python src/demo_score.py
```

**Option B — Single-Command CLI Mode** (useful for live presentation):
```powershell
# High-risk example (night transaction, new payee, high velocity, known fraud-linked destination AC27)
python src/demo_score.py --src AC01 --dst AC27 --amount 12500000 --night 1 --new-payee 1 --tx-1h 5

# Low-risk example (daytime, existing payee, low amount)
python src/demo_score.py --src AC02 --dst AC09 --amount 500000 --night 0 --new-payee 0 --tx-1h 1
```
The script outputs the extracted row-level and training-graph features, the predicted fraud probability, the decision tier (`ALLOW`, `STEP-UP OTP / SOFT CHALLENGE`, or `HOLD / INVESTIGATE` against $\tau^* = 0.4066$), and a structured audit log record.

---

## 4. Technical Details & Important Notes

1. **Strict Holdout & Anti-Leakage Protocol:**
   - `B_transactions_Post_class.csv` is never accessed during In-class training, feature selection, or threshold calibration.
   - `TrainingGraphFeatureTransformer` fits the directed payment graph (`src_account -> dst_account`) **strictly on the training fold** inside `sklearn.Pipeline`. Unseen accounts in validation/holdout receive degree `0` and the training-fold prior fraud rate via Laplace smoothing (`smoothing = 5.0`).
2. **Exclusion of `risk_score`:**
   - Pre-class diagnostics found `risk_score` has **VIF = 43.68 ($R^2 = 0.9771$)** and single-feature `PR-AUC = 1.0000`, indicating upstream score leakage. Therefore, `risk_score` is **excluded** from the locked production model (`fraud_model_v1`) and only shown as a reference tier in the ablation study.
3. **Locked Model & Threshold Summary:**
   - **Model:** `RandomForest (+Network)` (12 features, `class_weight="balanced"`, `RANDOM_SEED = 42`).
   - **Operating Threshold:** $\tau^* = 0.4066$ (calibrated at the 90th percentile of training 5×10 CV out-of-fold probabilities, matching a Top 10% daily alert capacity).
   - **Validation ($n=40$):** `PR-AUC = 1.0000`, `Precision = 1.0000`, `Recall = 1.0000` (`TP=4, FP=0, FN=0, TN=36`).
   - **Post-class Holdout ($n=30$):** `PR-AUC = 1.0000`, `Precision = 1.0000`, `Recall = 0.6667` (`TP=2, FP=0, FN=1, TN=27`, $\Delta\text{Recall} = -0.3333$ due to 1 low-value `<=5M VND` night/new-payee fraud scoring below $\tau^*$).
4. **Business & Graph Interpretation Caveats:**
   - **Cost Framing:** Assumed asymmetric costs of **15,000,000 VND (FN)** vs. **150,000 VND (FP)** (**100:1**).
   - **Network Centrality:** High degree or many counterparties does **not** imply illicit activity (e.g., training hubs `AC17` and `AC09` have 0 fraud flows).
   - **Non-Causal Segments & Drift:** Post-class segment breakdowns are observational only. Temporal drift monitoring flags `pred_score` (`PSI = 0.2473`) and `log_amount` (`PSI = 0.1835`) at `INVESTIGATE` (approaching the `PSI >= 0.25` retraining trigger).
