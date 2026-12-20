"""
Step 2 - Load and clean flow data so it is ready for a model.

Works with the synthetic data from generate_data.py *and* with real
CICFlowMeter-style CSVs (CIC-IDS2017, CIC-DDoS2019), which have messy column
names, infinite values and identifier columns that must be removed.
"""

import numpy as np
import pandas as pd

# Columns that identify a specific flow/host rather than describe its behaviour.
# Keeping them would let the model "memorise" attacker IPs instead of learning
# what an attack looks like, so they are dropped.
ID_COLUMNS = {
    "flow_id", "source_ip", "src_ip", "destination_ip", "dst_ip",
    "source_port", "src_port", "timestamp", "unnamed:_0", "similarhttp",
}


def _normalise(name: str) -> str:
    return name.strip().lower().replace(" ", "_").replace("/", "_per_")


def load_dataset(path: str, label_col: str = "label"):
    """Return (X, y) from a CSV of flows."""
    df = pd.read_csv(path, low_memory=False)
    df.columns = [_normalise(c) for c in df.columns]
    label_col = _normalise(label_col)
    if label_col not in df.columns:
        raise ValueError(f"Label column '{label_col}' not found. Columns: {list(df.columns)[:15]}...")

    y = df.pop(label_col).astype(str).str.strip().str.upper()
    df = df.drop(columns=[c for c in df.columns if c in ID_COLUMNS])

    X = df.select_dtypes(include=[np.number])
    X = X.replace([np.inf, -np.inf], np.nan)
    keep = X.notna().all(axis=1)
    return X[keep].reset_index(drop=True), y[keep].reset_index(drop=True)


def to_binary(y: pd.Series) -> pd.Series:
    """Collapse attack types into a single ATTACK class."""
    return np.where(y == "BENIGN", "BENIGN", "ATTACK")
