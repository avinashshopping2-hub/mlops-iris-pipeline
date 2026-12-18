import os

import joblib
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

from src.logger import get_logger

logger = get_logger("Train-Module")


def train_and_evaluate(
    X_train, X_test, y_train, y_test, scaler=None, model_cfg: dict = None, **kwargs
):
    mlflow.set_experiment("Iris-Classification-Pipeline")

    model_cfg: dict | None = None

    with mlflow.start_run():
        n_estimators = model_cfg.get("n_estimators", 100)
        max_depth = model_cfg.get("max_depth", 5)
        random_state = model_cfg.get("random_state", 42)

        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)
        mlflow.log_param("random_state", random_state)

        logger.info(
            f"Training RandomForest (n_estimators={n_estimators}, max_depth={max_depth})..."
        )
        clf = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
        )
        clf.fit(X_train, y_train)

        preds = clf.predict(X_test)
        acc = accuracy_score(y_test, preds)
        mlflow.log_metric("accuracy", acc)
        logger.info(f"Model Accuracy: {acc:.4f}")

        mlflow.sklearn.log_model(
            clf,
            name="random_forest_model",
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )

        # Save as dictionary {"model": clf, "scaler": scaler} to match predict.py
        save_path = model_cfg.get("save_path", "models/rf_model.joblib")
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        joblib.dump({"model": clf, "scaler": scaler}, save_path)
        logger.info(f"Model and scaler saved locally to {save_path}")

    return clf, acc
