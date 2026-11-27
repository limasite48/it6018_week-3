"""Interactive / CLI manual demo for scoring a single transaction with the locked model.

Loads outputs/models/fraud_model_v1.joblib and outputs/models/model_config.json
without modifying any dataset or refitting the model.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from utils import add_transaction_features  # noqa: E402

MODEL_PATH = ROOT_DIR / "outputs" / "models" / "fraud_model_v1.joblib"
CONFIG_PATH = ROOT_DIR / "outputs" / "models" / "model_config.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Manual single-transaction fraud scoring demo (IT6018 Week 03 - Task B)."
    )
    parser.add_argument("--tx-id", default="TX_DEMO_001", help="Transaction ID (default: TX_DEMO_001)")
    parser.add_argument("--src", help="Source account ID (e.g., AC01)")
    parser.add_argument("--dst", help="Destination account ID (e.g., AC27)")
    parser.add_argument("--amount", type=float, help="Transaction amount in VND (e.g., 12500000)")
    parser.add_argument("--night", type=int, choices=[0, 1], help="Night transaction flag (0 or 1)")
    parser.add_argument("--new-payee", type=int, choices=[0, 1], help="New payee flag (0 or 1)")
    parser.add_argument("--tx-1h", type=int, help="Transactions in last 1 hour (e.g., 5)")
    return parser.parse_args()


def prompt_if_missing(args: argparse.Namespace) -> dict:
    """Collect any missing CLI arguments interactively."""
    src = args.src or input("Source account (e.g., AC01): ").strip() or "AC01"
    dst = args.dst or input("Destination account (e.g., AC27): ").strip() or "AC27"
    amount = (
        args.amount
        if args.amount is not None
        else float(input("Amount in VND (e.g., 12500000): ").strip() or "12500000")
    )
    night = (
        args.night
        if args.night is not None
        else int(input("Night transaction? (0=No, 1=Yes): ").strip() or "1")
    )
    new_payee = (
        args.new_payee
        if args.new_payee is not None
        else int(input("New payee? (0=No, 1=Yes): ").strip() or "1")
    )
    tx_1h = (
        args.tx_1h
        if args.tx_1h is not None
        else int(input("Tx count in last 1h (e.g., 5): ").strip() or "5")
    )
    return {
        "tx_id": args.tx_id,
        "src_account": src,
        "dst_account": dst,
        "amount_vnd": amount,
        "night_tx": night,
        "new_payee": new_payee,
        "tx_count_1h": tx_1h,
    }


def main() -> None:
    if not MODEL_PATH.exists() or not CONFIG_PATH.exists():
        raise FileNotFoundError(
            "Locked model/config not found. Run `python src/02_inclass_modeling.py` first."
        )

    args = parse_args()
    tx_row = prompt_if_missing(args)

    locked_pipe = joblib.load(MODEL_PATH)
    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        cfg = json.load(f)

    tau_star = float(cfg["locked_threshold_tau"])
    df_tx = add_transaction_features(pd.DataFrame([tx_row]))

    # Extract graph features + probability using the locked pipeline
    graph_step = locked_pipe.named_steps["graph"]
    graph_feats = graph_step.transform(df_tx)[0]
    feat_dict = {name: round(float(val), 4) for name, val in zip(cfg["features"], graph_feats)}

    prob = float(locked_pipe.predict_proba(df_tx)[:, 1][0])
    if prob >= tau_star:
        decision = "HOLD / INVESTIGATE (Tier-1 SLA <= 10 min)"
    elif prob >= tau_star * 0.5:
        decision = "STEP-UP OTP / SOFT CHALLENGE"
    else:
        decision = "ALLOW"

    audit_record = {
        "tx_id": tx_row["tx_id"],
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_version": cfg["model_version"],
        "locked_threshold_tau": tau_star,
        "risk_probability": round(prob, 4),
        "decision_tier": decision,
        "policy_id": "POL-FRAUD-APPEAL-v1.0",
    }

    print("\n=== Manual Fraud Scoring Demo ===")
    print(f"Input Transaction : {tx_row}")
    print(f"Extracted Features: {feat_dict}")
    print(f"Fraud Probability : {prob:.4f} (Locked tau* = {tau_star:.4f})")
    print(f"Decision          : {decision}")
    print(f"Audit Log Record  : {json.dumps(audit_record, indent=2)}")


if __name__ == "__main__":
    main()
