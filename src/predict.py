import os
import joblib
import mlflow.sklearn
import numpy as np
from src.logger import get_logger

logger = get_logger("Predict-Module")

def make_prediction(features: list, model_path: str = "models/rf_model.joblib") -> int:
    mlflow_uri = os.getenv("MLFLOW_MODEL_URI", "")

    # 1. Production Mode: Load directly from MLflow Model Registry if configured
    if mlflow_uri:
        logger.info(f"Loading model from MLflow Registry: {mlflow_uri}")
        model = mlflow.sklearn.load_model(mlflow_uri)
        # Load local scaler if available to normalize raw inputs consistently
        if os.path.exists(model_path):
            scaler = joblib.load(model_path)["scaler"]
            input_data = scaler.transform([features])
        else:
            input_data = np.array([features])
        prediction = model.predict(input_data)
        return int(prediction[0])

    # 2. Local / Fallback Mode: Load bundle from disk
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model artifact not found at {model_path}")

    artifact = joblib.load(model_path)
    model = artifact["model"]
    scaler = artifact["scaler"]

    input_data = scaler.transform([features])
    prediction = model.predict(input_data)
    return int(prediction[0])
