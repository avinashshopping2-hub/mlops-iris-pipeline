FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev

COPY config.yaml main.py ./
COPY data/ ./data/
COPY src/ ./src/

RUN uv run python main.py --mode train

# Security best practice: run as a non-root user instead of root
RUN mkdir -p models logs && \
    MLFLOW_TRACKING_URI=sqlite:///tmp/mlflow.db uv run python main.py --mode train && \
    id -u appuser >/dev/null 2>&1 || useradd -m -u 1000 appuser && \
    chown -R appuser:appuser /app && \
    chmod -R 777 /app/logs


USER appuser

EXPOSE 8000

# Automatic container health monitoring
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uv", "run", "uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
