"""
Step 1 - Generate a synthetic network-flow dataset.

Each row is one network *flow* (a conversation between a source and a
destination), described by statistics that real flow exporters such as
CICFlowMeter produce. We simulate four kinds of traffic:

    BENIGN      normal web browsing, API calls, downloads
    SYN_FLOOD   many tiny TCP packets with the SYN flag, no handshake completed
    UDP_FLOOD   huge volume of UDP packets to random ports
    HTTP_FLOOD  application-layer flood: valid-looking HTTP requests, very fast

The distributions deliberately overlap a little (stealthy attacks, bursty
benign traffic, measurement noise) so the model has something real to learn
instead of a trivially separable toy problem.

You can swap this file out for a real dataset such as CIC-DDoS2019
(see README) - train.py works on either.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

TCP, UDP = 6, 17


def _benign(n, rng):
    duration = rng.lognormal(mean=12.0, sigma=1.5, size=n)          # microseconds
    fwd_pkts = rng.poisson(12, n) + 1
    bwd_pkts = (fwd_pkts * rng.uniform(0.6, 1.6, n)).astype(int) + 1
    fwd_size = rng.normal(350, 150, n).clip(40, 1500)
    bwd_size = rng.normal(800, 350, n).clip(40, 1500)
    return dict(
        protocol=rng.choice([TCP, UDP], n, p=[0.85, 0.15]),
        dst_port=rng.choice([80, 443, 53, 22, 8080, 3306], n, p=[.2, .55, .1, .05, .05, .05]),
        flow_duration=duration,
        total_fwd_packets=fwd_pkts,
        total_bwd_packets=bwd_pkts,
        fwd_packet_len_mean=fwd_size,
        bwd_packet_len_mean=bwd_size,
        syn_flag_count=rng.binomial(1, 0.95, n),
        ack_flag_count=fwd_pkts - rng.binomial(1, 0.3, n),
        flow_iat_mean=duration / (fwd_pkts + bwd_pkts),
        init_win_bytes_fwd=rng.choice([8192, 29200, 64240, 65535], n),
    )


def _syn_flood(n, rng):
    duration = rng.lognormal(mean=6.0, sigma=1.5, size=n)
    fwd_pkts = rng.poisson(3, n) + 1
    return dict(
        protocol=np.full(n, TCP),
        dst_port=rng.choice([80, 443, 8080], n),
        flow_duration=duration,
        total_fwd_packets=fwd_pkts,
        total_bwd_packets=rng.binomial(1, 0.4, n),                    # server SYN-ACK, often nothing
        fwd_packet_len_mean=rng.normal(60, 15, n).clip(40, 200),
        bwd_packet_len_mean=rng.normal(30, 20, n).clip(0, 200),
        syn_flag_count=fwd_pkts,
        ack_flag_count=rng.binomial(1, 0.15, n),                      # handshake rarely completes
        flow_iat_mean=duration / fwd_pkts,
        init_win_bytes_fwd=rng.choice([512, 1024, 8192, 65535], n),
    )


def _udp_flood(n, rng):
    duration = rng.lognormal(mean=8.0, sigma=2.0, size=n)
    fwd_pkts = rng.poisson(40, n) + 1
    return dict(
        protocol=np.full(n, UDP),
        dst_port=rng.integers(1, 65535, n),                           # random ports
        flow_duration=duration,
        total_fwd_packets=fwd_pkts,
        total_bwd_packets=rng.binomial(2, 0.1, n),
        fwd_packet_len_mean=rng.normal(900, 400, n).clip(40, 1500),
        bwd_packet_len_mean=rng.normal(50, 40, n).clip(0, 600),
        syn_flag_count=np.zeros(n, dtype=int),
        ack_flag_count=np.zeros(n, dtype=int),
        flow_iat_mean=duration / fwd_pkts,
        init_win_bytes_fwd=np.full(n, -1),                            # no TCP window for UDP
    )


def _http_flood(n, rng):
    duration = rng.lognormal(mean=10.0, sigma=1.2, size=n)
    fwd_pkts = rng.poisson(8, n) + 2
    bwd_pkts = (fwd_pkts * rng.uniform(0.5, 1.2, n)).astype(int) + 1
    return dict(
        protocol=np.full(n, TCP),
        dst_port=rng.choice([80, 443], n, p=[0.6, 0.4]),
        flow_duration=duration,
        total_fwd_packets=fwd_pkts,
        total_bwd_packets=bwd_pkts,
        fwd_packet_len_mean=rng.normal(420, 120, n).clip(40, 1500),   # looks like real requests
        bwd_packet_len_mean=rng.normal(600, 300, n).clip(40, 1500),
        syn_flag_count=np.ones(n, dtype=int),
        ack_flag_count=fwd_pkts - 1,
        flow_iat_mean=duration / (fwd_pkts + bwd_pkts) * rng.uniform(0.2, 0.6, n),
        init_win_bytes_fwd=rng.choice([8192, 29200, 64240], n),
    )


GENERATORS = {
    "BENIGN": _benign,
    "SYN_FLOOD": _syn_flood,
    "UDP_FLOOD": _udp_flood,
    "HTTP_FLOOD": _http_flood,
}


def generate(n_rows: int, attack_ratio: float = 0.5, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_benign = int(n_rows * (1 - attack_ratio))
    n_each_attack = (n_rows - n_benign) // 3
    counts = {"BENIGN": n_benign, "SYN_FLOOD": n_each_attack,
              "UDP_FLOOD": n_each_attack, "HTTP_FLOOD": n_each_attack}

    frames = []
    for label, n in counts.items():
        df = pd.DataFrame(GENERATORS[label](n, rng))
        df["label"] = label
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)

    # Derived "rate" features - the strongest DDoS signals in practice.
    dur_s = df["flow_duration"] / 1e6
    total_pkts = df["total_fwd_packets"] + df["total_bwd_packets"]
    total_bytes = (df["total_fwd_packets"] * df["fwd_packet_len_mean"]
                   + df["total_bwd_packets"] * df["bwd_packet_len_mean"])
    df["flow_packets_per_s"] = total_pkts / dur_s
    df["flow_bytes_per_s"] = total_bytes / dur_s
    df["fwd_bwd_packet_ratio"] = df["total_fwd_packets"] / (df["total_bwd_packets"] + 1)

    # Measurement noise so classes are not perfectly separable.
    for col in ["flow_packets_per_s", "flow_bytes_per_s", "flow_iat_mean"]:
        df[col] *= rng.lognormal(0, 0.3, len(df))

    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rows", type=int, default=100_000)
    p.add_argument("--attack-ratio", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="data/flows.csv")
    args = p.parse_args()

    df = generate(args.rows, args.attack_ratio, args.seed)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df):,} flows to {args.out}")
    print(df["label"].value_counts().to_string())


if __name__ == "__main__":
    main()
