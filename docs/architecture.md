# Architecture

PredictAI scores two kinds of machine with models trained in the notebooks, raises
alerts when they cross a threshold, and turns risk into a maintenance decision.

```mermaid
flowchart LR
    subgraph sources[Readings]
        SIM[Simulator<br/>replays AI4I rows and<br/>C-MAPSS run-to-failure engines]
        EXT[External sensors<br/>POST /machines/id/score]
    end
    subgraph backend[FastAPI backend]
        SCORE[scoring.score_and_store]
        REG[Model registry<br/>XGBoost + SHAP · Isolation Forest<br/>autoencoder · LSTM/Ridge hybrid]
        ALERTS[alerts.evaluate_alerts<br/>raise · escalate · auto-resolve]
        PLAN[planner<br/>calibrated risk x cost]
        WS[/ws/live/]
    end
    DB[(PostgreSQL<br/>readings · predictions<br/>alerts · maintenance)]
    UI[Next.js dashboard]

    SIM --> SCORE
    EXT --> SCORE
    SCORE --> REG
    SCORE --> ALERTS
    SCORE --> DB
    ALERTS --> DB
    SCORE -- tick + alert events --> WS
    WS --> UI
    DB --> PLAN
    PLAN --> UI
    DB -- REST --> UI
```

## Two machine types, two questions

| | Milling machine | Turbofan engine |
|---|---|---|
| Data | AI4I 2020: independent snapshots, no machine id or time | NASA C-MAPSS FD001: per-engine run-to-failure trajectories |
| Question | Is it failing now? | How long until it fails? |
| Models | XGBoost failure classifier (+ SHAP), Isolation Forest, autoencoder | LSTM near failure, Ridge on a 30-cycle window elsewhere |
| Input | One reading | The last 30 cycles of the current run |
| Planner risk | Calibrated failure probability, mean of last 10 readings | P(failure within the horizon) from the RUL range |

AI4I has no trajectories, so it is not forced into a time-series model; that is what
C-MAPSS is for (see the root README's scope-change note).

## A reading's path

1. **Arrives** from the simulator (every 3 s per machine) or `POST /machines/{id}/score`
   (validated: physical bounds, all 21 C-MAPSS sensors, no NaN).
2. **Scored** by `scoring.score_and_store`, the only scoring path. Milling readings go
   through `ml.preprocessing.tabular.to_model_matrix`, the function the models were
   trained with. Engines are scored on their current run: the window restarts when the
   cycle counter resets (engine replaced).
3. **Alerts** (`alerts.py`): one alert per machine and kind while the condition lasts.
   A warning escalates to critical in place; an alert resolves itself after 5
   consecutive clear readings. Anomaly alerts need a detector to have actually fired.
4. **Committed** in one transaction with the reading and prediction.
5. **Pushed** over `/ws/live`: a `tick` message for every reading and an `alert`
   message for every alert raised, escalated, resolved or acknowledged.

## Decisions on top of predictions

- **Planner** (`GET /planner`): expected cost of leaving a machine running =
  P(failure) x cost of an unplanned failure; service when that exceeds a planned visit.
  Milling probabilities are calibrated first (isotonic, fitted on validation): raw
  scores of 2-5% correspond to 0.8% observed failures, below the 2% break-even.
- **What-if** (`POST /machines/{id}/what-if`): the same models and decision rule on a
  hypothetical reading, or an engine's window with chosen sensors shifted; stores nothing.
- **Analytics** (`GET /analytics`): alert outcomes (time to acknowledge and to clear,
  alerts that cleared unseen) and maintenance cost, including how much maintenance
  followed an alert.
- **Monitoring** (`GET /monitoring/drift`): PSI, KS and out-of-range share per feature
  against each model's training profile, plus prediction drift.

## Operational choices

- **Model loading:** once per process (`app/ml/registry.py`). xgboost is imported before
  torch: on macOS both bundle libomp, and the other order segfaults.
- **Event loop:** a fleet tick (database + inference) runs in a worker thread; the event
  loop only fans messages out. One failing machine is logged and skipped, and the
  simulator task survives any exception.
- **Retention:** readings and predictions older than 24 h are pruned; alerts and
  maintenance records are the long-term record.
- **Schema:** Alembic only, run on startup. CI checks upgrade, model diff, downgrade and
  upgrade again on PostgreSQL.
- **Time:** every timestamp is stored as UTC and returned timezone-aware.
- **Scale-out:** the WebSocket fan-out is in-process. More than one backend process
  would need a shared channel (e.g. Redis pub/sub) and a single simulator owner.
