# Model card: failure classifier

**Artifact:** `models/failure_classifier/` (`model.json`, `feature_config.json`,
`explainability.json`, `calibration.json`) · **Notebooks:** 03, 04, 09, 10

## What it does

Predicts whether a milling machine reading belongs to a failure (any mode) from five
sensors and four engineered features. Served with SHAP attributions grouped by physical
cause (thermal, power, wear, quality).

| | |
|---|---|
| Model | XGBoost classifier (2.1.4), 250 trees, depth 3, Optuna-tuned (40 trials, 5-fold CV PR-AUC) |
| Data | AI4I 2020, frozen stratified split: 6,000 train / 2,000 validation / 2,000 test (3.4% failures) |
| Features | air and process temperature, rotational speed, torque, tool wear, temperature difference, power, wear x torque, quality tier |
| Decision threshold | 0.0543, chosen on validation by expected cost (missed failure 500, false alarm 10) |

## Test performance (2,000 rows, 68 failures)

| PR-AUC | ROC-AUC | Recall | Precision | False alarms | Missed | Expected cost |
|---|---|---|---|---|---|---|
| 0.898 | 0.971 | 0.941 | 0.358 | 115 | 4 | 3,150 |

## Calibration

Raw probabilities rank well but are compressed toward the middle (test: 2-5% raw ->
0.7% observed; 50-80% raw -> 98% observed). Isotonic calibration fitted on validation
improves the test Brier score from 0.0091 to 0.0072 and log loss from 0.045 to 0.033.
The maintenance planner uses calibrated risk; alerts use the raw score and its tuned
threshold, which give the same decision cost (3,150).

## Intended use

Ranking and alerting on milling machines whose readings resemble AI4I. Not a
time-to-failure estimate: AI4I rows are independent snapshots.

## Known limits

- Recall ceiling: 84.7% of failures are deterministic in AI4I; tool-wear failures (TWF)
  happen at a random point in the 200-240 min window, and 9 failures carry no mode.
  The model is confident on physics-driven modes and near zero on stochastic ones.
- AI4I is synthetic. Readings outside its range (see `/monitoring/drift`) are
  extrapolation; the what-if panel warns when inputs leave the training range.
