#!/bin/bash

# Exit immediately if any command fails (crucial safety rule in MLOps!)
set -e

echo "=========================================="
echo "Starting Automated MLOps Pipeline..."
echo "=========================================="

# Step 1: Check code formatting & linting
echo "[1/4] Running Ruff linter..."
uv run ruff check .

# Step 2: Run automated unit tests
echo "[2/4] Running Pytest suite..."
uv run pytest -v

# Step 3: Train the ML model
echo "[3/4] Training model..."
uv run python main.py --mode train

# Step 4: Run a sample prediction to verify inference works
echo "[4/4] Verifying model prediction..."
uv run python main.py --mode predict --features 5.1 3.5 1.4 0.2

echo "=========================================="
echo "Pipeline Completed Successfully!"
echo "=========================================="
