# docs

- [`architecture.md`](architecture.md): how a sensor reading becomes a prediction, an
  alert and a maintenance decision; components, data flow and the main design choices.
- [`model_cards/`](model_cards): one card per production model (data, metrics, intended
  use, known limits), sourced from each model's `model_metadata.json`.
  - [Failure classifier](model_cards/failure_classifier.md) (XGBoost, AI4I)
  - [Anomaly detector](model_cards/anomaly_detector.md) (Isolation Forest, AI4I)
  - [Autoencoder](model_cards/autoencoder.md) (PyTorch, AI4I)
  - [RUL model](model_cards/rul_model.md) (LSTM + Ridge hybrid, C-MAPSS FD001)
- API reference: served by the backend at `/docs` (OpenAPI); summary in
  [`backend/README.md`](../backend/README.md#api).
