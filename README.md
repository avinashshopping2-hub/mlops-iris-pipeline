# End-to-End Iris ML Inference Pipeline

A production-ready Machine Learning pipeline and REST API built with **Python**, **FastAPI**, **uv**, **Pytest**, and **Docker Compose**.

## Key MLOps Features
- **Modular Architecture:** Separated data loading, preprocessing, training, and inference modules configured via `config.yaml`.
- **Automated Quality Gates:** Linting with `ruff`, unit & API testing with `pytest` (`8 passed`), and fail-fast Bash automation (`run_pipeline.sh`).
- **Production REST API:** Built with **FastAPI** and **Pydantic** validation, featuring `/health`, `/model-info`, `/predict`, and `/predict-batch` endpoints plus request latency middleware.
- **Containerized Deployment:** Hardened non-root `Dockerfile` with built-in health checks and `docker-compose.yml` orchestration.

## Quickstart (Run with Docker Compose)

1. **Start the ML service:**
   ```bash
   docker-compose up -d --build
   ```

2. **Check service health:**
   ```bash
   curl http://localhost:8000/health
   ```

3. **Run a live prediction:**
   ```bash
   curl -X POST "http://localhost:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}'
   ```

4. **Explore interactive API docs:** Open `http://localhost:8000/docs` in your browser.
