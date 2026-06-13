FROM python:3.12-slim

WORKDIR /app

COPY src/ src/
COPY tests/ tests/

RUN pip install --no-cache-dir pytest

ENV PYTHONPATH=/app

ENTRYPOINT ["python", "-m", "src.main"]
