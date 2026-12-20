# DDoS Attack Detection with Machine Learning

Detect Distributed Denial-of-Service (DDoS) attacks in network traffic using
machine learning. The project classifies network **flows** as normal traffic or
one of three common DDoS attack types, and also includes an anomaly detector
that can flag attacks it has never seen before.

| Class | What it is |
|---|---|
| `BENIGN` | Normal traffic: browsing, APIs, DNS, downloads |
| `SYN_FLOOD` | Floods a server with TCP SYN packets and never completes the handshake, exhausting its connection table |
| `UDP_FLOOD` | Sends a huge volume of UDP packets to random ports, saturating bandwidth |
| `HTTP_FLOOD` | Application-layer (layer 7) attack: valid-looking HTTP requests sent very fast. The hardest to spot |

## Results

Trained on 100,000 synthetic flows, evaluated on a held-out 25% test set.

**Random Forest (supervised)**

| Class | Precision | Recall | F1 |
|---|---|---|---|
| BENIGN | 0.991 | 0.979 | 0.985 |
| HTTP_FLOOD | 0.940 | 0.972 | 0.956 |
| SYN_FLOOD | 1.000 | 1.000 | 1.000 |
| UDP_FLOOD | 1.000 | 1.000 | 1.000 |

- Overall accuracy: **98.5%**
- Attacks missed: **0.9%**
- False alarms on normal traffic: **2.1%**

**Isolation Forest (unsupervised, trained on normal traffic only):** 83.7%
accuracy. Lower, but it needs no attack labels, so it can catch new types of attack.

<p float="left">
  <img src="reports/confusion_matrix.png" width="48%" />
  <img src="reports/feature_importance.png" width="48%" />
</p>

As in real networks, volumetric floods (SYN, UDP) are easy to detect, while
HTTP floods are harder because each request looks legitimate.

## How it works

```
 raw traffic ──► flow features ──► ML model ──► BENIGN / SYN_FLOOD / UDP_FLOOD / HTTP_FLOOD
               (packets, bytes,    (Random                 │
                flags, timing)      Forest)                └─► alert if attack share is high
```

1. **Data** (`src/generate_data.py`): creates a labelled dataset of network
   flows. Each flow is described by 14 features of the kind that
   [CICFlowMeter](https://github.com/ahlashkari/CICFlowMeter) extracts from real
   packet captures: packet counts, sizes, TCP flags, timing and rates.
2. **Cleaning** (`src/features.py`): normalises column names, removes
   infinite or missing values, and drops identifier columns such as IP addresses
   so the model learns what an attack *looks like* instead of memorising
   attacker IPs.
3. **Training** (`src/train.py`):
   - **Random Forest**: an ensemble of 200 decision trees that vote. It is
     accurate, fast, handles unscaled features and shows which features matter.
     `class_weight="balanced"` stops it from ignoring rare classes.
   - **Isolation Forest**: learns only what normal traffic looks like and flags
     outliers.
   - The data is split 75/25 with stratification, so each class keeps the same
     proportion in the train and test sets.
4. **Evaluation**: precision, recall and F1 for each class, plus the two
   numbers that matter most in operations: the **missed-attack rate** and the
   **false-alarm rate**.
5. **Prediction** (`src/predict.py`): loads the saved model, labels a new CSV
   of flows and raises an alert when attack traffic passes a threshold.

## Quick start

```bash
git clone https://github.com/christian-wandji/ddos-detection-ai.git
cd ddos-detection-ai
pip install -r requirements.txt

python src/generate_data.py            # 1. create data/flows.csv
python src/train.py                    # 2. train and evaluate; writes models/ and reports/
python src/generate_data.py --rows 2000 --attack-ratio 0.8 --seed 7 --out data/new_flows.csv
python src/predict.py --input data/new_flows.csv   # 3. detect attacks in new traffic
```

Add `--binary` to `train.py` to train a simpler BENIGN-vs-ATTACK model.

## Using a real dataset (CIC-DDoS2019)

The synthetic data is useful for learning and testing. For research-grade
results, use the public **CIC-DDoS2019** dataset from the Canadian Institute
for Cybersecurity:

1. Download it from <https://www.unb.ca/cic/datasets/ddos-2019.html>.
2. Put one of the CSV files (for example `Syn.csv`) in `data/`.
3. Train on it:

   ```bash
   python src/train.py --data data/Syn.csv --label-col " Label"
   ```

`features.py` handles the dataset's messy column names, infinite values and ID
columns automatically.

## Project structure

```
ddos-detection-ai/
├── src/
│   ├── generate_data.py   # synthetic labelled flow data
│   ├── features.py        # loading and cleaning
│   ├── train.py           # Random Forest + Isolation Forest, metrics, plots
│   └── predict.py         # classify new traffic and raise alerts
├── reports/               # metrics.json and charts (committed)
├── data/                  # datasets (git-ignored)
├── models/                # trained models (git-ignored)
└── requirements.txt
```

## Limitations and next steps

- Synthetic data is cleaner than real traffic, so expect lower scores on
  CIC-DDoS2019 and much lower on your own network until you retrain on it.
- Flow-level detection only sees one flow at a time. Real DDoS detection also
  aggregates over time windows, for example the number of unique source IPs
  hitting one destination each second.
- Ideas: real-time capture with CICFlowMeter or `scapy`, gradient boosting
  (XGBoost or LightGBM), a REST API with FastAPI, or a live dashboard.

## License

MIT
