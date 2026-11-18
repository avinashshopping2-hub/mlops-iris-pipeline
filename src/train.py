import os

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

from src.logger import get_logger

logger = get_logger("Trainer")


def train_and_evaluate(X_train, X_test, y_train, y_test, scaler, model_cfg: dict):
    logger.info("Initializing RandomForestClassifier...")
    model = RandomForestClassifier(
        n_estimators=model_cfg["n_estimators"],
        max_depth=model_cfg["max_depth"],
        random_state=model_cfg["random_state"],
    )

    logger.info("Training model...")
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    logger.info(f"Model evaluation complete. Test Accuracy: {acc:.4f}")

    # Save both model and scaler together as an artifact
    save_path = model_cfg["save_path"]
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    joblib.dump({"model": model, "scaler": scaler}, save_path)
    logger.info(f"Model artifact saved to {save_path}")
