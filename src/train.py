"""
Step 3 - Train and evaluate DDoS detection models.

Two complementary approaches:

1. Random Forest (supervised)  - learns from labelled examples of each attack
   type. Very accurate on attacks it has seen before.
2. Isolation Forest (unsupervised anomaly detection) - trained ONLY on benign
   traffic; flags anything that looks unusual. Weaker overall, but can catch
   brand-new attack types that were never labelled.

Outputs:
    models/ddos_rf.joblib            trained Random Forest + metadata
    reports/metrics.json             all scores
    reports/confusion_matrix.png
    reports/feature_importance.png
"""

import argparse
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix, f1_score)
from sklearn.model_selection import train_test_split

from features import load_dataset, to_binary


def train_random_forest(X_train, y_train, seed):
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_leaf=2,
        class_weight="balanced",   # real data is usually very imbalanced
        n_jobs=-1,
        random_state=seed,
    )
    model.fit(X_train, y_train)
    return model


def train_isolation_forest(X_train, y_train, seed):
    benign = X_train[np.asarray(y_train) == "BENIGN"]
    model = IsolationForest(n_estimators=200, contamination=0.02, random_state=seed, n_jobs=-1)
    model.fit(np.log1p(benign.clip(lower=0)))
    return model


def save_plots(model, X_test, y_test, y_pred, out_dir: Path):
    labels = sorted(np.unique(y_test))
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay(cm, display_labels=labels).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Random Forest - confusion matrix (test set)")
    plt.xticks(rotation=30)
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=120)
    plt.close(fig)

    imp = pd.Series(model.feature_importances_, index=X_test.columns).sort_values()
    fig, ax = plt.subplots(figsize=(7, 6))
    imp.tail(15).plot.barh(ax=ax, color="#2b6cb0")
    ax.set_title("Most important features")
    ax.set_xlabel("Importance (mean decrease in impurity)")
    fig.tight_layout()
    fig.savefig(out_dir / "feature_importance.png", dpi=120)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data/flows.csv")
    p.add_argument("--label-col", default="label")
    p.add_argument("--binary", action="store_true", help="BENIGN vs ATTACK only")
    p.add_argument("--test-size", type=float, default=0.25)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    models_dir, reports_dir = Path("models"), Path("reports")
    models_dir.mkdir(exist_ok=True)
    reports_dir.mkdir(exist_ok=True)

    print(f"Loading {args.data} ...")
    X, y = load_dataset(args.data, args.label_col)
    if args.binary:
        y = pd.Series(to_binary(y))
    print(f"{len(X):,} flows, {X.shape[1]} features, classes: {sorted(y.unique())}")

    # Stratify so every class appears in train and test in the same proportion.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, stratify=y, random_state=args.seed)

    # --- 1. Supervised Random Forest -------------------------------------
    print("\nTraining Random Forest ...")
    rf = train_random_forest(X_train, y_train, args.seed)
    y_pred = rf.predict(X_test)
    report = classification_report(y_test, y_pred, digits=4, output_dict=True)
    print(classification_report(y_test, y_pred, digits=4))

    # Detection view: did we flag attacks as attacks at all (whatever the type)?
    yt_bin, yp_bin = to_binary(np.asarray(y_test)), to_binary(y_pred)
    detection = {
        "accuracy": accuracy_score(yt_bin, yp_bin),
        "attack_f1": f1_score(yt_bin, yp_bin, pos_label="ATTACK"),
        "false_positive_rate": float(((yp_bin == "ATTACK") & (yt_bin == "BENIGN")).sum()
                                     / (yt_bin == "BENIGN").sum()),
        "missed_attack_rate": float(((yp_bin == "BENIGN") & (yt_bin == "ATTACK")).sum()
                                    / (yt_bin == "ATTACK").sum()),
    }
    print("Attack detection (any type):", {k: round(v, 4) for k, v in detection.items()})

    save_plots(rf, X_test, y_test, y_pred, reports_dir)
    joblib.dump({"model": rf, "features": list(X.columns), "binary": args.binary},
                models_dir / "ddos_rf.joblib")

    # --- 2. Unsupervised Isolation Forest --------------------------------
    print("\nTraining Isolation Forest on benign traffic only ...")
    iso = train_isolation_forest(X_train, y_train, args.seed)
    iso_pred = np.where(iso.predict(np.log1p(X_test.clip(lower=0))) == -1, "ATTACK", "BENIGN")
    iso_scores = {
        "accuracy": accuracy_score(yt_bin, iso_pred),
        "attack_f1": f1_score(yt_bin, iso_pred, pos_label="ATTACK"),
    }
    print("Isolation Forest:", {k: round(v, 4) for k, v in iso_scores.items()})

    metrics = {
        "dataset": args.data,
        "n_flows": len(X),
        "n_features": X.shape[1],
        "random_forest": {"per_class": report, "detection": detection},
        "isolation_forest": iso_scores,
    }
    (reports_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"\nSaved model to {models_dir/'ddos_rf.joblib'} and reports to {reports_dir}/")


if __name__ == "__main__":
    main()
