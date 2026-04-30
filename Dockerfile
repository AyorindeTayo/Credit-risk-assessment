FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY configs/ ./configs/

ENV MLFLOW_TRACKING_URI=http://mlflow:5000
ENV MODEL_REGISTRY_NAME=CreditRiskModel
ENV APPROVAL_THRESHOLD=0.35
ENV PORT=8080

EXPOSE 8080

CMD ["gunicorn", "--workers", "4", "--bind", "0.0.0.0:8080", "--timeout", "60", "src.serve:app"]
