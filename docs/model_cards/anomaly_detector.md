# Model card: anomaly detector (Isolation Forest)

**Artifact:** `models/anomaly_detector/isolation_forest.pkl` · **Notebook:** 05

## What it does

Scores how unlike normal operation a milling reading is, without failure labels.
Higher = more anomalous (negated `score_samples`).

| | |
|---|---|
| Model | scikit-learn IsolationForest (pinned scikit-learn 1.6.1 for the pickle) |
| Training | Semi-supervised: 5,797 known-normal training rows only |
| Features | the 9 milling features the classifier uses |
| Threshold | 0.569: 95th percentile of validation scores, an alert budget rather than an AUC optimum |

## Test performance (failure as the positive class)

| ROC-AUC | PR-AUC | Recall | Precision |
|---|---|---|---|
| 0.866 | 0.290 | 0.427 | 0.309 |

## Intended use

Novel-fault detection alongside the supervised classifier: it flags readings unlike
anything in normal training data, including failure types the classifier never saw.
An anomaly alert is a WARNING ("inspect"), never a failure prediction.

## Known limits

Weak on failures defined by a conjunction of normal-looking values (heat dissipation)
and on tool-wear failures, which have no sensor signature. Strong on extreme-value modes
(power, overstrain).
