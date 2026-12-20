"""
Step 4 - Use the trained model to classify new traffic.

    python src/predict.py --input data/new_flows.csv

Prints a summary and writes the input with two extra columns:
`prediction` and `confidence`.
"""

import argparse

import joblib
import pandas as pd

from features import _normalise


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True)
    p.add_argument("--model", default="models/ddos_rf.joblib")
    p.add_argument("--out", default="predictions.csv")
    p.add_argument("--alert-threshold", type=float, default=0.5,
                   help="Raise an alert if this share of flows are attacks")
    args = p.parse_args()

    bundle = joblib.load(args.model)
    model, features = bundle["model"], bundle["features"]

    df = pd.read_csv(args.input, low_memory=False)
    df.columns = [_normalise(c) for c in df.columns]
    missing = set(features) - set(df.columns)
    if missing:
        raise SystemExit(f"Input is missing features the model needs: {sorted(missing)}")

    X = df[features].replace([float("inf"), float("-inf")], 0).fillna(0)
    proba = model.predict_proba(X)
    df["prediction"] = model.classes_[proba.argmax(axis=1)]
    df["confidence"] = proba.max(axis=1).round(4)
    df.to_csv(args.out, index=False)

    counts = df["prediction"].value_counts()
    attack_share = 1 - counts.get("BENIGN", 0) / len(df)
    print(counts.to_string())
    print(f"\nAttack traffic: {attack_share:.1%} of {len(df):,} flows")
    if attack_share >= args.alert_threshold:
        print("ALERT: possible DDoS in progress!")
    print(f"Predictions written to {args.out}")


if __name__ == "__main__":
    main()
