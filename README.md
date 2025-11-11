# CTR Prediction Microservice

Production-ready CTR microservice with offline training, online serving, SQLite feature store, sticky A/B routing, and full observability.

## Quick Start

- Python 3.11 is required.
- Commands below assume macOS/Linux.

```bash
make setup
make train
make run
```

In another shell:

```bash
curl -s localhost:8001/health
curl -s -X POST localhost:8001/predict \
  -H 'Content-Type: application/json' \
  -d '{"user_id":"u123","context":{"hour_of_day":13,"device":"mobile","referrer":"search"}}'
```

## Project Structure

```
.
├── artifacts/                      # models, metadata, store.db, logs
├── config/
│   └── settings.yaml
├── docker/
│   └── Dockerfile
├── src/ctr_service/
│   ├── __init__.py
│   ├── api.py                      # FastAPI app (predict/health/metrics)
│   ├── train.py                    # training + store bootstrap
│   ├── features.py                 # shared feature definitions & transforms
│   ├── store.py                    # SQLite I/O and migrations
│   ├── ab_router.py                # sticky bucketing & fallback
│   ├── monitoring.py               # Prometheus helpers
│   └── settings.py                 # dataclasses + YAML loader
├── tests/
│   ├── test_parity.py              # offline vs online feature parity
│   └── test_api_smoke.py           # /predict, /health, /metrics
├── .github/workflows/ci.yml
├── .gitignore
├── README.md
├── requirements.txt
├── docker-compose.yml
├── Makefile
└── pyproject.toml
```

## Configuration

- Main config at `config/settings.yaml`. Override via `CTR_SETTINGS` env var.
- Key settings: app host/port/env, artifact paths, A/B percent and salt, training, monitoring.

## Tooling

- Formatting: Black (line length 100)
- Linting: Ruff
- Testing: PyTest

## Docker

```bash
make docker-build
make docker-run
```

## Notes

- Strict offline/online feature parity ensured via `src/ctr_service/features.py` used by both training and serving.
- If `model_B.joblib` is missing, router sends 100% traffic to model A and `/health` reports a warning.
- Prometheus metrics exposed at `/metrics`.
- Prediction logs appended to `artifacts/predictions.log.csv`.