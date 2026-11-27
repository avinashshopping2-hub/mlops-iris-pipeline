FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev

COPY config.yaml main.py ./
COPY src/ ./src/

RUN uv run python main.py --mode train

# Security best practice: run as a non-root user instead of root
RUN useradd -m mluser && chown -R mluser:mluser /app
USER mluser

EXPOSE 8000

# Automatic container health monitoring
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uv", "run", "uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
