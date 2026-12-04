# Model card: autoencoder

**Artifact:** `models/autoencoder/` (`model.pt`, `scaler.pkl`) · **Notebook:** 06

## What it does

Reconstructs a milling reading from a 6-dimensional bottleneck; the reconstruction
error is the anomaly score, and its per-feature breakdown names the signals that look
wrong ("main abnormal signals" on the dashboard and in alert actions).

| | |
|---|---|
| Model | Dense symmetric autoencoder, 9 -> 16 -> 6 -> 16 -> 9 (PyTorch) |
| Training | Semi-supervised: 5,797 known-normal training rows; StandardScaler fitted on the same rows (required at inference) |
| Threshold | 0.00117: 95th percentile of validation reconstruction error |

## Test performance

| ROC-AUC | PR-AUC | Recall | Precision |
|---|---|---|---|
| 0.709 | 0.322 | 0.441 | 0.333 |

Seed sensitivity is large: validation PR-AUC 0.371 ± 0.074 over 5 seeds. A single run
cannot settle whether it beats the Isolation Forest.

## Intended use

Explaining anomalies (which features), and a second detector whose alerts are reported
with their own score. Not the primary anomaly score.

## Known limits

Same blind spots as the Isolation Forest; results vary with the training seed.
