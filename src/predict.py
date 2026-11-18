import joblib
import numpy as np

from src.logger import get_logger

logger = get_logger("Predictor")


def make_prediction(sample_features: list, model_path: str) -> int:
    logger.info(f"Loading model artifact from {model_path}...")
    artifact = joblib.load(model_path)
    model = artifact["model"]
    scaler = artifact["scaler"]

    features_array = np.array(sample_features).reshape(1, -1)
    scaled_features = scaler.transform(features_array)
    prediction = model.predict(scaled_features)[0]

    logger.info(f"Input: {sample_features} -> Predicted Class: {prediction}")
    return int(prediction)
