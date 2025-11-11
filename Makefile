PYTHON := python3
PIP := pip3

.PHONY: setup fmt lint test train run docker-build docker-run

setup:
	$(PIP) install -r requirements.txt

fmt:
	black .

lint:
	ruff check .

test:
	pytest

train:
	$(PYTHON) -m src.ctr_service.train

run:
	uvicorn src.ctr_service.api:app --host 0.0.0.0 --port 8001

docker-build:
	docker build -t ctr-service -f docker/Dockerfile .

docker-run:
	docker compose up --build -d