# syntax=docker/dockerfile:1.7
# Multi-stage production Dockerfile for eu-energy-copilot (FastAPI + LangGraph + DuckDB + Qdrant client)

FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build

COPY pyproject.toml README.md ./
COPY src ./src

RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --upgrade pip \
    && /opt/venv/bin/pip install .

FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    APP_ENV=production \
    API_HOST=0.0.0.0 \
    API_PORT=8000

RUN groupadd --gid 10001 appuser \
    && useradd --uid 10001 --gid appuser --shell /usr/sbin/nologin --create-home appuser

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY src ./src
COPY scripts ./scripts
COPY data/corpus ./data/corpus
COPY eval ./eval

RUN mkdir -p data/warehouse data/qdrant_local data/checkpoints logs \
    && python scripts/seed_duckdb.py --output data/warehouse/eu_energy.duckdb \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

CMD ["uvicorn", "eu_energy_copilot.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
