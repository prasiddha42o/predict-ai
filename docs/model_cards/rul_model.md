# Model card: remaining useful life (RUL) hybrid

**Artifact:** `models/rul_model/` (`model.pt`, `ridge_baseline.pkl`, `scaler.pkl`,
`hybrid_config.json`) · **Notebook:** 07 · **Scripts:** `evaluate_rul.py`,
`fit_rul_hybrid.py`

## What it does

Estimates how many operating cycles a turbofan engine has left, from its last 30
cycles, with an 80% range.

| | |
|---|---|
| Models | 2-layer LSTM (PyTorch) and Ridge regression on the flattened 30-cycle window |
| Hybrid rule | Use the LSTM when it predicts < 65 cycles left, otherwise Ridge |
| Data | NASA C-MAPSS FD001: 100 training engines split by engine (80 train / 20 validation), 100 test engines |
| Features | 15 informative sensors + 2 operating settings (7 constant columns dropped) |
| Target | Cycles to failure, capped at 125 (early life is "no degradation detected") |
| Fitted on validation engines | gate (min NASA score), critical margin +1.3 cycles (median late bias near failure), 80% ranges per predicted-RUL band |

## Test performance (100 engines, last window each)

| | RMSE | MAE | NASA score |
|---|---|---|---|
| **Hybrid (served)** | **14.11** | **10.13** | **334** |
| LSTM alone | 17.35 | 12.50 | 746 |
| Ridge alone | 14.85 | 12.08 | 367 |

By true RUL, the LSTM's MAE is 2.7 cycles below 20 (Ridge: 11.0) and 4.4 at 20-50
(Ridge: 10.0); Ridge is better at 50-100. The 80% ranges cover 81% of test engines.

## Status and alerts

Critical below 20 + 1.3 cycles, warning below 50, "no degradation detected" at the cap.
The planner converts the estimate and its range into P(failure within the horizon):
at 30 cycles it predicts 16.2% vs 16.7% observed on validation windows and 21.9% vs
25.0% on test.

## Known limits

- Near failure the models run late: all 13 test engines within 20 cycles were
  predicted late, by 2.7 cycles on average. The critical margin absorbs this; the
  planner's probabilities are slightly optimistic there.
- Validation engines also drove the LSTM's early stopping, so validation is mildly
  optimistic for it. Test numbers were computed once, after fitting.
- FD001 only: one operating condition and one fault mode. Other conditions (FD002-4)
  are out of distribution.
- Needs 30 cycles of the current run; before that the status is `unknown`.
