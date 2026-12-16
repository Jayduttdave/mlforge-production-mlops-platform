# syntax=docker/dockerfile:1

FROM python:3.12-slim

RUN pip install --no-cache-dir \
    "mlflow==2.22.5" \
    "sqlalchemy>=2.0.0,<2.1.0" \
    "psycopg2-binary>=2.9.10,<3.0.0"

RUN mkdir -p /mlflow/artifacts

EXPOSE 5000

HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:5000/health', timeout=3)"]
