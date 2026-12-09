# Image for the prediction API (also used for the MLflow UI in docker-compose).
FROM python:3.12-slim

# LightGBM needs the OpenMP runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY config.yaml .
COPY src ./src

RUN useradd --create-home app && mkdir -p logs && chown app logs
USER app

ENV MLFLOW_TRACKING_URI=sqlite:////app/mlflow.db \
    MLFLOW_DISABLE_TELEMETRY=true
EXPOSE 8000
HEALTHCHECK CMD curl -sf http://localhost:8000/health || exit 1
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
