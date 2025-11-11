FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY . /app/

# Pre-train models and bootstrap store
RUN python -m src.ctr_service.train

EXPOSE 8001

CMD ["uvicorn", "src.ctr_service.api:app", "--host", "0.0.0.0", "--port", "8001"]